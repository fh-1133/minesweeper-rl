"""Run the separately stored generalization study without changing existing training."""

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from time import monotonic, process_time

from research_files import Files, RunLimit, read_json, timestamp
from research_runtime import ROOT, limit_native_threads, set_process_priority, training_lock


RUN = ROOT / 'research_round3'
STUDIES = RUN / 'generalization_study'
SOURCE = RUN / 'models/preserved/beginner-r38-88.04.pt'
CONFIG = ROOT / 'generalization_config.json'


def model_audit(policy, config, source):
    from env import HIDDEN, MinesweeperEnv
    from model import dihedral_indices
    import torch

    def counts(module):
        return sum(p.numel() for p in module.parameters()) if module is not None else 0

    member = policy.members[0]
    parts = {key: counts(getattr(member, key)) for key in ('value_net', 'feature_net', 'safety_head',
                                                           'risk_residual', 'public_risk')}
    checks = []
    with torch.inference_mode():
        for label, (height, width, mines) in config['boards'].items():
            env = MinesweeperEnv(height=height, width=width, mines=mines)
            first = width * (height // 2) + width // 2
            env.reset(seed=701000000)
            board, _, _, _ = env.step(first)
            assert env.mines.sum() == mines and not env.mines.flat[first]
            assert not any(env.mines.flat[i] for i in env.adjacent[first])
            assert (env.action_mask() == ((board.ravel() == HIDDEN) & (not env.done))).all()
            idx, inverse = dihedral_indices(height, width, torch.device('cpu'))
            assert torch.equal(idx.gather(1, inverse), torch.arange(height * width).expand(8, -1))
            observed = torch.from_numpy(board).unsqueeze(0)
            q = policy(observed, mines)
            assert q.shape == (1, height * width) and torch.isfinite(q).all()
            legal = observed.flatten(1) == HIDDEN
            selected = int(q.masked_fill(~legal, -torch.inf).argmax())
            assert env.done or legal[0, selected]
            checks.append(dict(environment=label, shape=[height, width], mines=mines, actions=env.n_actions,
                               central_first=first, safe_cells=env.safe_cells, output_shape=list(q.shape),
                               max_clicks=env.safe_cells, win_reward_max=env.safe_cells + 100,
                               loss_prefix_reward_max=env.safe_cells - 1 - 20))
    return dict(parameters=parts, total=sum(parts.values()), risk_scale=member.scale,
                local_receptive_field={'q_backbone': 11, 'risk_feature_backbone': 11, 'public_risk_map': 11},
                global_context='Q global average pooled 32 features, mine density and area reveal fraction',
                input='11 one-hot codes -1,0,...,8,9; public-risk 8-dimensional learned embedding plus area reveal fraction',
                context_absolute_size=False, mine_count_input='density; exact remaining count/flags absent',
                reward={'open_per_safe_cell': 1, 'hit': -20, 'win_bonus': 100},
                action_mask='hidden only; exact mine positions kept inside environment',
                augmentation='eight-view averaging in the deployed policy; training augmentation not active in saved accepted configuration',
                evaluation='central safety start and greedy masked eight-view policy; no epsilon',
                training='central safety start; epsilon explores within top four in the continued risk calibration',
                source_sha256=sha256(source.read_bytes()).hexdigest(), environment_checks=checks)


def fit_baselines(run, config, files, prefix, policy, check):
    from generalization_eval import policy_boards, solver_boards, stats

    evaluations = {}
    environments = list(config['boards'].items())
    for label, spec in environments:
        start = monotonic()
        totals = [[], [], []]
        seed = config['seeds']['baseline']
        target = config['baseline_games']
        offset = 0
        later = config['expanded_baselines'].get(label, target)
        if (run / f'baseline_{label}.json').is_file():
            evaluations[label] = read_json(run / f'baseline_{label}.json')
            continue
        if (run / f'pilot_{label}.json').is_file() and (run / f'baseline_{label}_boards.csv').is_file():
            evaluations[label] = dict(environment=label, board=spec, pilot=read_json(run / f'pilot_{label}.json'))
            if later == target:
                evaluations[label]['metrics'] = evaluations[label]['pilot']
                files.json(f'{prefix}/baseline_{label}.json', evaluations[label])
            continue

        def extend(until):
            nonlocal offset
            stride = config['batch'] * 5
            while offset < until:
                check()
                piece = policy_boards(spec, policy, min(stride, until - offset), config['batch'], seed + offset,
                                      check, node_budget=config['solver_nodes'])
                for full, new in zip(totals, piece, strict=True):
                    full.extend(new)
                offset = len(totals[0])

        extend(target)
        pilot = stats(spec, *totals, monotonic() - start)
        files.json(f'{prefix}/pilot_{label}.json', pilot)
        print(f'Pilot {label} {tuple(spec)}: {pilot["wins"]}/{pilot["games"]}', flush=True)
        for tag, values in zip(('boards', 'failures', 'clicks'), totals, strict=True):
            files.csv(f'{prefix}/baseline_{label}_{tag}.csv', values)
        evaluations[label] = dict(environment=label, board=spec, pilot=pilot)
        if later == target:
            evaluations[label]['metrics'] = pilot
            files.json(f'{prefix}/baseline_{label}.json', evaluations[label])

    files.json(f'{prefix}/pilot_summary.json', evaluations)
    # Complete the balanced size/density pilot first, then expand selected environments.
    for label, spec in environments:
        if label not in config['expanded_baselines'] or (run / f'baseline_{label}.json').is_file():
            continue
        seed = config['seeds']['baseline']
        start = monotonic()
        # Preserve the exact first block used in the pilot by loading its saved observations.
        totals = [csv_rows(run / f'baseline_{label}_{tag}.csv') for tag in ('boards', 'failures', 'clicks')]
        offset = len(totals[0])
        later = config['expanded_baselines'][label]
        while offset < later:
            check()
            piece = policy_boards(spec, policy, min(config['batch'] * 5, later - offset), config['batch'], seed + offset,
                                  check, node_budget=config['solver_nodes'])
            for full, new in zip(totals, piece, strict=True):
                full.extend(new)
            offset = len(totals[0])
            print(f'Expand {label}: {offset}/{later}', flush=True)
        for tag, values in zip(('boards', 'failures', 'clicks'), totals, strict=True):
            files.csv(f'{prefix}/baseline_{label}_{tag}.csv', values)
        evaluations[label]['metrics'] = stats(spec, *totals, evaluations[label]['pilot']['seconds'] + monotonic() - start)
        files.json(f'{prefix}/baseline_{label}.json', evaluations[label])

    files.json(f'{prefix}/baseline_summary.json', evaluations)
    files.csv(f'{prefix}/baseline_comparison.csv', [compact(item['environment'], '', item['metrics']) for item in evaluations.values()])
    for label, spec in environments:
        check()
        if (run / f'solver_{label}.json').is_file():
            continue
        start = monotonic()
        rows = solver_boards(spec, config['solver_games'], config['seeds']['baseline'], check, config['solver_nodes'])
        metrics = stats(spec, rows, [], [], monotonic() - start)
        files.csv(f'{prefix}/solver_{label}_boards.csv', rows)
        files.json(f'{prefix}/solver_{label}.json', metrics)
        print(f'Solver {label}: {metrics["wins"]}/{metrics["games"]}', flush=True)


def csv_rows(file):
    import csv
    ints = {'seed', 'first_click', 'first_opened', 'won', 'opened', 'actions', 'extra_opened', 'step', 'action', 'hit',
            'sure_safe_available', 'solver_exact', 'largest_component'}
    floats = {'reward', 'opened_ratio', 'extra_ratio', 'q', 'solver_selected_risk'}
    if not file.is_file():
        return []
    with file.open(encoding='utf-8-sig', newline='') as source:
        records = list(csv.DictReader(source))
    return [{key: int(value) if key in ints else float(value) if key in floats and value else value
             for key, value in row.items()} for row in records]


def compact(board, arm, metrics):
    return dict(environment=board, arm=arm, wins=metrics['wins'], games=metrics['games'], win_rate=metrics['win_rate'],
                ci_low=metrics['win_ci'][0], ci_high=metrics['win_ci'][1], opened_ratio=metrics['opened_ratio'],
                extra_ratio=metrics['extra_ratio'], mean_safe_actions=metrics['mean_safe_actions'],
                mine_rate=metrics['mine_rate'], mine_rate_after_first=metrics['mine_rate_after_first'],
                loss_opened_ratio=metrics['loss_opened_ratio'], certainly_safe_missed=metrics['certainly_safe_missed'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('baseline', 'transfer'), required=True)
    parser.add_argument('--study', type=Path)
    args = parser.parse_args()
    study = (args.study or STUDIES / datetime.fromisoformat(timestamp()).strftime('%Y%m%d-%H%M%S')).resolve()
    if study.parent != STUDIES.resolve():
        parser.error('Use a run under research_round3/generalization_study.')
    if args.phase == 'transfer' and (not args.study or not (study / 'baseline_summary.json').is_file()):
        parser.error('Use a study with its finished frozen assessment.')
    limit_native_threads(2)
    import torch
    from model import load_model

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    set_process_priority('below_normal')
    limits = read_json(ROOT / 'research_round3_config.json')['limits']
    files = Files(RUN, limits)
    archive = read_json(SOURCE.with_suffix('.json'))
    expected = archive['sha256']
    if sha256(SOURCE.read_bytes()).hexdigest() != expected:
        raise ValueError('The preserved reference model has changed.')
    prefix = study.relative_to(RUN).as_posix()
    with training_lock():
        if (study / 'config.json').is_file():
            config = read_json(study / 'config.json')
        else:
            study.mkdir(parents=True)
            config = read_json(CONFIG)
            files.json(f'{prefix}/config.json', config)
            files.write(f'{prefix}/origin.pt', SOURCE.read_bytes())
        if sha256((study / 'origin.pt').read_bytes()).hexdigest() != expected:
            raise ValueError('The study origin is not the preserved source.')
        cfg_path = f'{prefix}/{args.phase}_status.json'
        files.json(cfg_path, {'state': 'running', 'updated_at': timestamp()})
        kst = timezone(timedelta(hours=9))
        started = datetime.strptime(study.name, '%Y%m%d-%H%M%S').replace(tzinfo=kst)
        ends = started + timedelta(hours=config['hours'])
        deadline = monotonic() + (ends - datetime.now(kst)).total_seconds()
        last_disk_check = 0.

        def check():
            nonlocal last_disk_check
            now = monotonic()
            if (study / 'stop.request').is_file() or now >= deadline:
                raise RunLimit('안전 중단 또는 연구 시간 한도')
            if now - last_disk_check >= 60:
                files.space(1_000_000)
                last_disk_check = now

        print(f'Study: {study}', flush=True)
        policy = load_model(study / 'origin.pt').requires_grad_(False)
        try:
            if args.phase == 'baseline':
                files.json(f'{prefix}/audit.json', model_audit(policy, config, SOURCE))
                fit_baselines(study, config, files, prefix, policy, check)
            else:
                from generalization_training import fit_arms
                fit_arms(study, config, files, prefix, check)
            files.json(cfg_path, {'state': 'complete', 'updated_at': timestamp()})
        except RunLimit as error:
            files.json(cfg_path, {'state': 'stopped', 'updated_at': timestamp(), 'reason': str(error)})
            print(error, flush=True)
        except Exception as error:
            files.json(cfg_path, {'state': 'error', 'updated_at': timestamp(), 'reason': str(error)})
            raise
    if sha256(SOURCE.read_bytes()).hexdigest() != expected:
        raise ValueError('The reference checkpoint changed during the study.')


if __name__ == '__main__':
    main()
