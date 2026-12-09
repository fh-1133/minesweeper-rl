"""Compare the old and optimized learner on the same saved training state."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import json
import logging
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, process_time
from unittest.mock import patch

from research_runtime import ROOT, limit_native_threads, set_process_priority, training_lock


def legacy_storage_bytes(root):
    total = 0
    for path in root.rglob('*'):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            continue
    return total


def legacy_dihedral(ensemble, board, mine_count):
    import torch
    from model import spatial_view

    groups = (range(8),) if board.shape[-2] == board.shape[-1] else (range(4), range(4, 8))
    scores = []
    for directions in groups:
        inputs = torch.cat([spatial_view(board, direction) for direction in directions])
        for member in ensemble.members:
            maps = member.q_map(inputs, mine_count).chunk(len(directions))
            scores.extend(spatial_view(q, direction, inverse=True)
                          for q, direction in zip(maps, directions, strict=True))
    return torch.stack(scores).mean(0).flatten(1)


def checkpoint_digest(snapshot, tensor_type):
    digest = sha256()

    def visit(value):
        if isinstance(value, tensor_type):
            digest.update(repr((str(value.dtype), tuple(value.shape))).encode())
            digest.update(value.detach().contiguous().numpy().tobytes())
        elif isinstance(value, dict):
            for key, item in value.items():
                visit(key)
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        else:
            digest.update(repr(value).encode() + b'\0')

    visit(snapshot)
    return digest.hexdigest()


def compare(run, output_name, token, steps):
    import torch
    from auto_research import Research
    from env import STAGES
    from model import QEnsemble, QNet
    from research_files import Files, RunLimit, read_json, scandir_bytes, timestamp
    from research_learning import Trainer, compare as paired, evaluate

    config = read_json(ROOT / 'research_round3_config.json')
    limits = config['limits']
    status = read_json(run / 'status.json')
    if status['run_token'] != token or status['status'] != '종료' or not status['saved']['complete']:
        raise ValueError('A complete checkpoint from the safely stopped run is required.')
    limits['hours'] = status['max_hours']
    limits['cpu_threads'] = 2
    limits['priority'] = status['priority']
    set_process_priority(limits['priority'])
    window_end = datetime.fromisoformat(status['budget_end']) if status['budget_end'] else None
    if window_end and (window_end - datetime.now(timezone.utc)).total_seconds() < 900:
        raise ValueError('There is insufficient time left in the original research window.')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    live = read_json(run / 'research_state.json')
    stage = live['stage']
    current = live['stages'][str(stage)]
    active = live['active']
    if active:
        settings = active['settings']
        block = active['block']
        first_game = active['training']['games']
    else:
        settings = next(row['settings'] for row in live['results'] if row['id'] == current['primary'])
        block = current['pair_number'] + 1
        first_game = 0
    if not settings.get('dihedral_policy') or steps % settings['train_every']:
        raise ValueError('Use an eight-view training checkpoint and a full number of update intervals.')
    original = (run / status['saved']['checkpoint']).resolve()
    if run not in original.parents:
        raise ValueError('The live checkpoint must be inside the run directory.')
    notes = Files(run, limits)
    notes.space(original.stat().st_size + 50_000_000)
    output = run / 'throughput_compare' / output_name
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source.pt'
    with original.open('rb') as saved, source.open('xb') as archive:
        shutil.copyfileobj(saved, archive)
    snapshot = notes.load(source)
    if snapshot['replay']['size'] < max(settings['batch'], settings['warmup']):
        raise ValueError('A replay buffer past warmup is required for matched updates.')

    net = QNet(settings['contextual']).eval()
    net.restore(snapshot['online'])
    policy = QEnsemble([net], dihedral=True)
    with torch.inference_mode():
        for stage_id, (height, width, mines) in STAGES.items():
            boards = (snapshot['replay']['arrays'][0][:17] if stage_id == stage else torch.randint(
                -1, 9, (17, height, width), generator=torch.Generator().manual_seed(100 + stage_id), dtype=torch.int8))
            for group in (boards[:1], boards):
                if not torch.equal(legacy_dihedral(policy, group, mines), policy.dihedral_scores(group, mines)):
                    raise ValueError(f'Eight-view scores changed for stage {stage_id}.')
    before, after = legacy_storage_bytes(run), scandir_bytes(run)
    if before != after:
        raise ValueError(f'Storage inventory differs while the production run is stopped: {before} vs {after}.')

    class TrialFiles(Files):
        def __init__(self, path, scanner):
            super().__init__(path, limits)
            self.storage = Files(run, limits)
            self.storage.storage_bytes = partial(scanner, run)
            self.check_seconds = 0.
            self.check_calls = 0

        def space(self, incoming):
            start = perf_counter()
            self.storage.space(incoming)
            self.check_calls += 1
            self.check_seconds += perf_counter() - start

    print(f'Source: {original.name}; production history {live["games"]} games, {live["steps"]} steps; {before} bytes.', flush=True)
    report = dict(source=original.relative_to(run).as_posix(), stage=stage, steps_per_leg=steps,
                  expected_updates=steps // settings['train_every'], priority=limits['priority'],
                  cpu_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                  starting_games=live['games'], starting_steps=live['steps'], storage_bytes=before, trials=[])
    report_name = f'throughput_compare/{output_name}/comparison.json'
    for index, name in enumerate(('baseline', 'optimized', 'optimized', 'baseline'), 1):
        scanner, action = (scandir_bytes, QEnsemble.dihedral_scores) if name == 'optimized' else (
            legacy_storage_bytes, legacy_dihedral)
        print(f'Leg {index}/4 ({name}), {steps} environment steps.', flush=True)
        with TemporaryDirectory(dir=output) as directory:
            scratch = Path(directory).resolve()
            if scratch.parent != output:
                raise ValueError('Unexpected temporary output directory.')
            files = TrialFiles(scratch, scanner)
            runner = Research(files, config, monotonic(), datetime.fromisoformat(status['budget_start']), window_end,
                              torch, Trainer, QNet, evaluate, paired, RunLimit, read_json, lambda *_: None, timestamp)
            runner.state = deepcopy(live)
            runner.state['active'] = None
            runner.by_id = {row['id']: row for row in live['results']}
            runner.plan('continue', identifier='throughput', settings=settings, source=str(source), length=1,
                        step_budget=steps, block=block, purpose=f'속도 비교 {index}/4')
            job = runner.state['active']
            job['training']['games'] = first_game
            files.check_seconds = 0.
            files.check_calls = 0
            runner.last_space_check = runner.checkpoint_time = monotonic()
            with patch.object(QEnsemble, 'forward', action):
                wall, cpu = perf_counter(), process_time()
                runner.train(job)
                elapsed, cpu_used = perf_counter() - wall, process_time() - cpu
            data = job['training']
            payload = files.load(job['checkpoint'])
            result = dict(leg=index, method=name, steps=data['steps'], updates=data['updates'],
                          games=data['games'] - first_game, wall_seconds=elapsed, cpu_seconds=cpu_used,
                          steps_per_second=data['steps'] / elapsed, storage_checks=files.check_calls,
                          storage_seconds=files.check_seconds, checkpoint_sha256=checkpoint_digest(payload, torch.Tensor))
            report['trials'].append(result)
            print(json.dumps(result), flush=True)
        notes.json(report_name, report)

    trials = report['trials']
    matched = all(t['steps'] == steps and t['updates'] == report['expected_updates'] for t in trials)
    same_state = len({t['checkpoint_sha256'] for t in trials}) == 1
    old = [t for t in trials if t['method'] == 'baseline']
    new = [t for t in trials if t['method'] == 'optimized']
    elapsed_old, elapsed_new = [sum(t['wall_seconds'] for t in group) for group in (old, new)]
    gain = elapsed_old / elapsed_new - 1.
    pairs = [(trials[0], trials[1]), (trials[3], trials[2])]
    report.update(matched_steps_and_updates=matched, identical_final_checkpoints=same_state,
                  baseline_wall_seconds=elapsed_old, optimized_wall_seconds=elapsed_new, throughput_gain=gain,
                  apply=matched and same_state and gain >= .03 and all(b['wall_seconds'] < a['wall_seconds'] for a, b in pairs))
    notes.json(report_name, report)
    print(f'Apply: {report["apply"]}, wall throughput gain: {gain:+.2%}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'research_round3')
    parser.add_argument('--output-name', required=True)
    parser.add_argument('--stopped-token', required=True)
    parser.add_argument('--steps', type=int, default=1000)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if ROOT not in run.parents or not args.output_name.replace('-', '').isalnum() or args.steps <= 0:
        parser.error('Use a workspace run directory, a simple output name, and positive steps.')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    limit_native_threads(2)
    with training_lock():
        compare(run, args.output_name, args.stopped_token, args.steps)


if __name__ == '__main__':
    main()
