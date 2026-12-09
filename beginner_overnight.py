"""Run matched beginner comparisons to a verified goal or a specified local deadline."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path

from beginner_safety_comparison import collect, evaluate_arm, train_control, train_risk
from env import MINES, SIZE
from symmetry_experiment import RUN
import torch

from model import load_model
from research_files import Files, RunLimit, read_json, timestamp
from research_learning import compare
from research_runtime import ROOT, set_process_priority, training_lock


REFERENCE = RUN / 'beginner_90_matched/20261202-232301'
KST = timezone(timedelta(hours=9))
VARIANTS = (
    ('기존 위험 점수 보정 이어 학습', {}),
    ('자기 플레이 탐험 4%', {'exploration': .04}),
    ('자기 플레이 탐험 12%', {'exploration': .12}),
    ('기존 위험 점수 보존 비중 확대', {'risk_anchor': .25}),
    ('기존 위험 점수 보존 비중 축소', {'risk_anchor': .03}),
    ('실제 지뢰 클릭 비중 확대', {'risk_positive_weight': 6.}),
    ('실제 지뢰 클릭 비중 축소', {'risk_positive_weight': 3.}),
    ('자기 플레이 탐험 16%', {'exploration': .16}),
)
PLATEAU_VARIANTS = (
    ('8방향 평균 위험 보정', {'risk_dihedral_loss': True}),
    ('클릭 결과 위험 순위 학습', {'risk_rank_weight': .25}),
    ('어려운 클릭 예측에 집중', {'risk_focal_gamma': 1.5}),
    ('후반 클릭 결과 비중 확대', {'risk_late_weight': 2.}),
    ('자기 플레이 상위 8칸 탐험', {'exploration_top_k': 8}),
    ('위험 보정 학습률 절반', {'risk_lr_factor': .5}),
    VARIANTS[0],
)
PLATEAU_RESULT_COUNT = 3
SUBSTANTIAL_GAIN = .01
CONTINUE_ACCEPTED = ('채택한 학습 설정으로 이어 학습', {})
PROBE_VARIANT = (
    '같은 공개판 두 클릭 비교',
    {'probe_rate': .30, 'probe_top_k': 8, 'probe_pairs_per_batch': 8, 'probe_rank': .35},
)
RESIDUAL_VARIANT = ('비선형 위험 보정층', {'risk_residual_width': 16})
PUBLIC_VARIANT = ('공개 숫자와 진행률을 보는 공간 보정층', {'risk_public_width': 12, 'risk_history_replays': 2})
PUBLIC_REPLICATION = ('공간 보정층 독립 재학습', PUBLIC_VARIANT[1])
PUBLIC_AUXILIARY = ('클릭한 칸의 공개 숫자를 함께 예측', dict(PUBLIC_VARIANT[1], risk_clue_aux=.20))
LATE_WIN_VARIANT = ('후반 선택의 최종 승리 확률 학습',
                    {'risk_win_weight': 10., 'risk_win_late_start': .65, 'risk_win_rerank': None})
LATE_RERANK_VARIANT = ('마지막 상위 4칸을 완승 확률로 재정렬',
                       dict(LATE_WIN_VARIANT[1], risk_win_rerank=dict(candidates=4, start=.90, q_prior=.05)))
LATE_FORK_WIN_VARIANT = (
    '같은 후반 판에서 갈라진 두 플레이의 최종 승패 비교',
    dict(LATE_RERANK_VARIANT[1], late_fork_rate=.55, late_fork_start=.90,
         risk_win_pairs_per_batch=8, risk_win_pair_weight=.35,
         risk_win_rerank=dict(candidates=4, start=.90, q_prior=.12, change_margin=.07)),
)
LATE_CLICK_VARIANT = (
    '후반 같은 판의 클릭 위험 순위 학습',
    {'probe_rate': .50, 'probe_top_k': 4, 'probe_start': .90, 'probe_pairs_per_batch': 8, 'probe_rank': .25},
)
LATE_SYMMETRY_VARIANT = ('후반 8방향 점수 불일치 보정', {'risk_symmetry_weight': .40, 'risk_symmetry_late_start': .80})
HISTORY_VARIANT = ('최근 자기 플레이 리플레이 함께 사용', {'risk_history_replays': 2})
ARCHITECTURE_VARIANTS = (PUBLIC_VARIANT, RESIDUAL_VARIANT)
METHOD_OPTIONS = {key for _, options in (*VARIANTS, *PLATEAU_VARIANTS, PROBE_VARIANT,
                                        *ARCHITECTURE_VARIANTS, HISTORY_VARIANT, PUBLIC_AUXILIARY, LATE_WIN_VARIANT, LATE_RERANK_VARIANT,
                                        LATE_SYMMETRY_VARIANT, LATE_FORK_WIN_VARIANT, LATE_CLICK_VARIANT)
                  for key in options}


class Stopped(Exception):
    pass


def row(arm, metrics):
    keys = ('wins', 'games', 'win_rate', 'win_ci', 'opened_ratio', 'extra_ratio', 'missed_safe_losses')
    result = dict(arm=arm, **{key: metrics[key] for key in keys})
    if 'safe_rank_audit' in metrics:
        result['safe_rank_audit'] = metrics['safe_rank_audit']
    return result


def promising(delta, cfg):
    return delta['win_delta'] > 0 and delta['win_p'] < cfg['paired_alpha']


def passes_target(metrics, cfg):
    return metrics['games'] == cfg['eval_games'] and metrics['win_ci'][0] > cfg['win_target']


def promising_public_trial(results):
    trial = next((entry for entry in results if entry['variant'] == PUBLIC_VARIANT[0]), None)
    if trial and not trial['accepted'] and trial['confirmation']:
        confirmation = trial['confirmation']
        if all(confirmation.get(key, {}).get('win_delta', 0.) > 0. for key in ('paired', 'paired_control')):
            return trial
    return None


def select_variant(results):
    if results and results[-1]['accepted']:
        return 'continue', CONTINUE_ACCEPTED
    unchanged = 0
    for entry in reversed(results):
        if (entry['accepted'] and entry['paired']['origin']['win_delta'] >= SUBSTANTIAL_GAIN
                and entry['confirmation']['paired']['win_delta'] >= SUBSTANTIAL_GAIN):
            break
        unchanged += 1
    if unchanged >= PLATEAU_RESULT_COUNT:
        tested_variants = {entry['variant'] for entry in results}
        for architecture in ARCHITECTURE_VARIANTS:
            if architecture[0] not in tested_variants:
                return 'architecture', architecture
        if HISTORY_VARIANT[0] not in tested_variants and not any(
            entry['accepted'] and entry['variant'] == PUBLIC_VARIANT[0] for entry in results
        ):
            return 'replay', HISTORY_VARIANT
        if PUBLIC_REPLICATION[0] not in tested_variants and promising_public_trial(results):
            return 'replication', PUBLIC_REPLICATION
        if LATE_RERANK_VARIANT[0] not in tested_variants:
            return 'architecture', LATE_RERANK_VARIANT
        if LATE_WIN_VARIANT[0] not in tested_variants:
            return 'architecture', LATE_WIN_VARIANT
        if LATE_FORK_WIN_VARIANT[0] not in tested_variants:
            return 'architecture', LATE_FORK_WIN_VARIANT
        if LATE_CLICK_VARIANT[0] not in tested_variants:
            return 'replay', LATE_CLICK_VARIANT
        if LATE_SYMMETRY_VARIANT[0] not in tested_variants:
            return 'policy', LATE_SYMMETRY_VARIANT
        if PUBLIC_AUXILIARY[0] not in tested_variants:
            return 'architecture', PUBLIC_AUXILIARY
        if PROBE_VARIANT[0] not in tested_variants:
            return 'probe', PROBE_VARIANT
        tested = sum(entry.get('variant_class') == 'plateau' for entry in results[-unchanged:])
        return 'plateau', PLATEAU_VARIANTS[tested % len(PLATEAU_VARIANTS)]
    return 'regular', VARIANTS[len(results) % len(VARIANTS)]


def report(files, prefix, state):
    rows = state['results']
    end = f'{state["deadline"]} KST' if state['deadline'] else '독립 검증 목표 달성 또는 안전 중단 시'
    lines = ['# 초급 승률 90% 위험 점수 보정 야간 연구', '',
             f'실행 종료 조건 · {end}. 최초 기준은 독립 5,000판 82.90%의 모델입니다.',
             f'현재 보존 기준 모델 `{state["best"]["model"]}`. '
             f'채택 시 평가 승률 {state["best"]["win_rate"]:.2%} · 안전 대안이 있었던 패배 '
             f'{state["best"]["missed_safe_losses"]:,}판. 90% 목표는 '
             f'{"독립 재검증에서 달성" if state["target_confirmed"] else "진행 중"}입니다.',
             '각 비교는 동일 자기 플레이 12,000스텝과 모델별 3,000회 업데이트를 맞췄습니다. '
             '세 정책을 처음 보는 동일 5,000판에서 평가했습니다. 기준 모델보다 앞선 후보는 새 5,000판을 '
             '추가로 평가해 같은 조건에서 두 번 승률이 유의하게 올라야 채택했습니다. '
             '안전 대안 진단은 게임이 끝난 뒤 공개판만으로 수행했습니다.', '',
             '같은 공개판 두 클릭 비교는 모델이 고른 다른 칸의 실제 클릭 결과를 추가로 수집합니다. '
             '대조군과 후보가 같은 클릭과 미니배치를 학습하며, 후보에만 같은 공개판의 위험 순위 손실을 적용합니다. '
             '이 방식의 채택에는 두 독립 평가에서 모두 기준 모델과 같은 데이터의 대조군을 유의하게 앞서야 합니다.',
             f'이어 학습에 채택한 방식 · {state.get("learning_method_name", "기존 위험 보정")}', '',
             '비선형 위험 보정층은 모델의 기존 특징에서 클릭 위험을 추가로 학습합니다. '
             '같은 데이터와 업데이트의 기존 보정층을 대조군으로 사용합니다.',
             '공개 숫자와 진행률을 보는 공간 보정층은 공개판을 직접 입력받으며, 새 자기 플레이와 최근 두 회의 '
             '자기 플레이를 함께 사용합니다. 대조군도 같은 리플레이와 업데이트를 사용합니다.',
             '공간 보정층이 채택되지 않으면 기존 구조에서 데이터 재사용만 따로 시험합니다.',
             '공간 보정층이 독립 재검증에서도 두 비교 대상보다 앞선 경우, 이전 실험과 겹치지 않는 '
             '자기 플레이 데이터와 새 평가 시드로 학습부터 다시 검증합니다.',
             '공개 숫자 예측을 함께 학습하는 후보는 자신이 누른 안전한 칸에서 드러난 숫자를 보조 목표로 사용합니다. '
             '대조군과 후보가 같은 공간 보정층, 리플레이와 업데이트를 사용합니다.',
             '후반 승리 확률 후보는 완료된 자기 플레이의 최종 승패를 학습합니다. 전체 안전 칸의 65%를 '
             '연 뒤부터 8방향 Q 점수 상위 후보에 보정을 점진적으로 적용합니다.',
             '상위 4칸 재정렬 후보는 전체 안전 칸 90%를 연 뒤 기존 Q 점수로 좁힌 네 칸을 대상으로 '
             '완승 확률과 정규화한 Q 점수를 사용합니다.',
             '후반 분기 후보는 같은 공개판에서 두 선택을 각각 끝까지 플레이합니다. 같은 분기 기록을 학습한 '
             '대조군과 비교해 완승한 쪽을 높게 매기는 추가 손실의 효과를 검증합니다. '
             '이 후보는 기존 선택보다 예측 점수가 충분히 높을 때 순서를 바꿉니다.',
             '후반 클릭 위험 순위 후보는 안전 칸의 90%를 연 동일 공개판에서 상위 네 칸의 서로 다른 클릭을 '
             '실행합니다. 같은 리플레이와 미니배치를 학습한 대조군과 실제 안전·지뢰 결과의 쌍별 손실을 비교합니다.',
             '후반 8방향 불일치 후보는 안전 칸의 80% 이후부터 회전·반전별 점수 변동이 큰 행동의 점수를 '
             '보정합니다. 대조군과 같은 학습으로 얻은 점수를 사용합니다.',
             '패배 후 진단은 공개판에서 풀 수 있는 안전 대안의 모델 순위와 점수 차이를 기록합니다.',
             '목표 달성에는 서로 다른 5,000판 두 세트에서 각각 승률의 95% 윌슨 신뢰구간 하한이 90%를 넘어야 합니다. '
             '첫 검증에서 이 절대 기준을 넘긴 모델은 현 기준과의 차이가 작아도 독립 재검증을 받습니다.', '',
             '세 회차 동안 두 검증 모두에서 1.00%p 이상 개선한 후보가 없으면 학습 방식을 바꿉니다. '
             '8방향 평균 위험 보정, 클릭 위험 순위, 어려운 클릭, 후반 클릭, 더 넓은 탐험, 위험 보정 학습률을 순환합니다. '
             '후보가 채택되면 다음 회차의 비교도 그 모델의 학습 설정으로 이어갑니다. '
             '한 바퀴가 끝나면 최고 모델의 기존 방식도 다시 평가합니다. '
             '이 기준은 다음 비교 방법을 고르는 데 사용합니다. 모델 채택 기준은 독립 재검증 두 번의 유의한 승률 향상입니다.', '',
             '| 회차 | 변경 | 대조군 | 원본 승률 | 대조군 승률 | 후보 승률 | 원본/대조/후보 공개율 | 원본/대조/후보 안전 대안 패배 | 독립 재검증 원본/후보 | 결정 |',
             '|---:|---|---|---:|---:|---:|---|---|---|---|']
    for entry in rows:
        arms = {x['arm']: x for x in entry['results']}
        a, b, c = (arms[name] for name in ('origin', 'control', 'risk_calibrated'))
        confirmation = entry.get('confirmation')
        confirmed_rates = '—'
        if confirmation:
            confirmed_rates = ' / '.join(
                f'{confirmation[arm]["win_rate"]:.2%}' if arm in confirmation else '—' for arm in ('origin', 'candidate'))
        control_label = '기존 위험 보정' if entry.get('control_kind') == 'risk' else 'DQN'
        lines.append(f'| {entry["pair"]} | {entry["variant"]} | {control_label} | {a["win_rate"]:.2%} | {b["win_rate"]:.2%} | '
                     f'{c["win_rate"]:.2%} | {a["opened_ratio"]:.2%} / {b["opened_ratio"]:.2%} / {c["opened_ratio"]:.2%} | '
                     f'{a["missed_safe_losses"]:,} / {b["missed_safe_losses"]:,} / {c["missed_safe_losses"]:,} | '
                     f'{confirmed_rates} | {"채택" if entry["accepted"] else "기준 유지"} |')
    if state.get('reason'):
        lines.extend(['', f'마감 상태 · {state["reason"]}. 미완료 비교의 수치는 채택 판단에 포함하지 않았습니다.'])
    if verified := state.get('target_verification'):
        lines.extend(['', f'목표 검증 모델 · `{verified["model"]}`'])
        for test in verified['tests']:
            wins = f'{test["wins"]:,}/{test["games"]:,}승 · ' if 'wins' in test else ''
            lines.append(f'- 시드 {test["seed"]} · {wins}승률 {test["win_rate"]:.2%} · 95% 하한 {test["lower"]:.2%}')
    if audit := state['best'].get('safe_rank_audit'):
        late = audit['after_90_percent']
        lines.extend(['', f'채택 모델에서 90% 공개 후 안전 대안을 놓친 패배 {late["total"]:,}판 중 '
                           f'{late["in_top_8"]:,}판에서 안전 대안이 상위 8칸에 있었습니다.'])
    if state.get('continued_from'):
        lines.extend(['', f'이전 실행과 원본 기록 · `{state["continued_from"]}`'])
    files.write(f'{prefix}/report.md', ('\n'.join(lines) + '\n').encode('utf-8'))


def reusable_pair(files, state, number, cfg, source_hash, archived_replays):
    if not state.get('continued_from'):
        return None
    folder = files.root / state['continued_from'] / 'pairs' / f'{number:04d}'
    if not all((folder / name).is_file() for name in ('plan.json', 'self_play_replay.pt', 'self_play_games.csv')):
        return None
    plan = read_json(folder / 'plan.json')
    if (plan['config'] == cfg and plan['origin_sha256'] == source_hash
            and plan.get('archived_replays', []) == archived_replays):
        return folder
    return None


def history_replays(files, results, cfg, *, exclude=()):
    fresh_steps = cfg['environment_steps']
    capacity = (cfg['settings']['buffer'] - fresh_steps) // fresh_steps
    limit = min(cfg.get('risk_history_replays', 0), capacity)
    if limit <= 0:
        return []
    found = []
    for entry in reversed(results):
        training = entry['training']
        path = f'{entry["folder"]}/self_play_replay.pt'
        if (path not in exclude and training['steps'] == fresh_steps and not training.get('alternate_clicks')
                and (files.root / path).is_file()):
            found.append(path)
            if len(found) == limit:
                break
    return found


def pool_replays(replay, archives, capacity):
    if not archives:
        return replay
    frames = [replay, *archives]
    count = sum(item['size'] for item in frames)
    if count > capacity:
        raise ValueError('The shared replay pool exceeds the configured capacity.')
    arrays = [torch.cat(tensors) for tensors in zip(*(item['arrays'] for item in frames), strict=True)]
    pooled = dict(replay, arrays=arrays, size=count, pos=count % capacity, fresh_steps=replay['size'])
    if any('episode_outcomes' in item for item in frames):
        pooled['episode_outcomes'] = torch.cat([
            item['episode_outcomes'] if 'episode_outcomes' in item else torch.full((item['size'],), -1, dtype=torch.int8)
            for item in frames])
    offset = 0
    pairs = []
    for item in frames:
        if len(item.get('late_win_pairs', ())):
            pairs.append(item['late_win_pairs'] + offset)
        offset += item['size']
    if pairs:
        pooled['late_win_pairs'] = torch.cat(pairs)
    return pooled


def run_pair(files, prefix, state, reference, batch_size, check, status):
    number = len(state['results']) + 1
    variant_class, (name, tweaks) = select_variant(state['results'])
    pair = f'{prefix}/pairs/{number:04d}'
    path = files.root / pair
    cfg = dict(reference)
    cfg.update(state.get('learning_method', {}))
    cfg.update(tweaks)
    cfg.update(train_seed=201_000_000 + number * 10000, eval_seed=211_000_000 + number * 10000,
               optimizer_seed=67 + number, resume_risk_optimizer=True, preserve_partial=True,
               deadline=state['deadline'])
    source_path = files.root / state['best']['model']
    origin = source_path.read_bytes()
    files.write(f'{pair}/origin.pt', origin)
    source_hash = hashlib.sha256(origin).hexdigest()
    replicated = promising_public_trial(state['results']) if variant_class == 'replication' else None
    exclude = []
    if replicated:
        prior_folder = replicated['folder']
        prior_plan = read_json(files.root / prior_folder / 'plan.json')
        exclude = [f'{prior_folder}/self_play_replay.pt', *prior_plan.get('archived_replays', ())]
    archived_replays = history_replays(files, state['results'], cfg, exclude=exclude)
    previous_pair = reusable_pair(files, state, number, cfg, source_hash, archived_replays)
    files.json(f'{pair}/plan.json', dict(pair=number, variant=name, variant_class=variant_class, config=cfg,
                                        origin=state['best']['model'], origin_sha256=source_hash,
                                        archived_replays=archived_replays,
                                        replication_of=replicated['pair'] if replicated else None,
                                        reused_from=previous_pair.relative_to(RUN).as_posix() if previous_pair else None))
    del origin

    def update(phase, **data):
        status(phase, pair=number, variant=name, control_kind='risk' if matched_risk else 'dqn', **data)

    source = files.load(path / 'origin.pt')
    policy = load_model(path / 'origin.pt').requires_grad_(False)
    new_residual = cfg.get('risk_residual_width') and 'residual' not in source['outcome_risk_policy']
    new_public = cfg.get('risk_public_width') and 'public_map' not in source['outcome_risk_policy']
    new_auxiliary = cfg.get('risk_clue_aux') and 'clue_training' not in source['outcome_risk_policy']
    new_win = cfg.get('risk_win_weight') and 'win_probability_policy' not in source
    new_win_pairs = bool(tweaks.get('risk_win_pair_weight'))
    current_rerank = source.get('win_probability_policy', {}).get('rerank')
    changed_rerank = 'risk_win_rerank' in tweaks and cfg.get('risk_win_rerank') != current_rerank
    new_symmetry_policy = cfg.get('risk_symmetry_weight') and 'symmetry_penalty' not in source['outcome_risk_policy']
    matched_risk = bool(cfg.get('probe_rate') or new_residual or new_public or new_auxiliary or new_win
                        or new_win_pairs or changed_rerank or new_symmetry_policy)
    if previous_pair:
        for artifact in ('self_play_replay.pt', 'self_play_games.csv'):
            files.write(f'{pair}/{artifact}', (previous_pair / artifact).read_bytes())
        replay = files.load(path / 'self_play_replay.pt')
        with (path / 'self_play_games.csv').open(newline='', encoding='utf-8-sig') as handle:
            games = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(handle)]
    else:
        update('self_play', steps=0, target_steps=cfg['environment_steps'])
        replay, games = collect(policy, cfg, batch_size, check, lambda n, g, w:
                                update('self_play', steps=n, target_steps=cfg['environment_steps'], games=g, wins=w))
        replay['pos'] = replay['size'] % cfg['settings']['buffer']
        files.weights(f'{pair}/self_play_replay.pt', replay, 3_000_000)
        files.csv(f'{pair}/self_play_games.csv', games)
    fresh_replay = replay
    replay = pool_replays(fresh_replay, [files.load(name) for name in archived_replays], cfg['settings']['buffer'])
    update('train', arm='control', updates=0, target_updates=cfg['optimizer_updates'])
    if previous_pair and (previous_pair / 'control.pt').is_file():
        files.write(f'{pair}/control.pt', (previous_pair / 'control.pt').read_bytes())
        control = files.load(path / 'control.pt')
    elif matched_risk:
        control_policy = load_model(path / 'origin.pt').requires_grad_(False)
        control_cfg = dict(cfg)
        if new_symmetry_policy:
            control_cfg['risk_symmetry_weight'] = 0.
        elif new_win_pairs:
            control_cfg['risk_win_pair_weight'] = 0.
        elif new_win:
            control_cfg['risk_win_weight'] = 0.
        elif changed_rerank:
            control_cfg['risk_win_rerank'] = current_rerank
        elif new_auxiliary:
            control_cfg['risk_clue_aux'] = 0.
        elif new_public:
            control_cfg['risk_public_width'] = 0
        elif new_residual:
            control_cfg['risk_residual_width'] = 0
        else:
            control_cfg['probe_rank'] = 0.
        control, _ = train_risk(source, control_policy, replay, control_cfg, check,
                                lambda n, loss: update('train', arm='control', updates=n,
                                                       target_updates=cfg['optimizer_updates'], loss=loss))
        files.weights(f'{pair}/control.pt', control, 1_000_000)
    else:
        control = train_control(source, replay, cfg, check, lambda n, loss:
                                update('train', arm='control', updates=n, target_updates=cfg['optimizer_updates'],
                                       loss=loss))
        replay_bytes = sum(tensor.numel() * tensor.element_size() for tensor in replay['arrays'])
        files.weights(f'{pair}/control.pt', control, max(5_000_000, replay_bytes + 1_500_000))
    update('train', arm='risk_calibrated', updates=0, target_updates=cfg['optimizer_updates'])
    candidate, hits = train_risk(source, policy, replay, cfg, check, lambda n, loss:
                                 update('train', arm='risk_calibrated', updates=n, target_updates=cfg['optimizer_updates'],
                                        loss=loss), save_partial=lambda payload:
                                 files.weights(f'{pair}/risk_partial.pt', payload, 1_000_000))
    control_steps = control['risk_environment_steps'] if matched_risk else control['steps']
    control_updates = control['risk_updates'] if matched_risk else control['optimizer_updates']
    if (control_steps, control_updates, candidate['risk_environment_steps'],
            candidate['risk_updates']) != (cfg['environment_steps'], cfg['optimizer_updates'],
                                           cfg['environment_steps'], cfg['optimizer_updates']):
        raise ValueError('The matched arms need identical step and update counts.')
    if any(not torch.equal(weight, candidate['online'][key]) for key, weight in source['online'].items()):
        raise ValueError('The candidate must retain the original Q weights.')
    for key in ('risk', 'risk_residual', 'risk_public', 'risk_clue', 'risk_win'):
        if optimizer := candidate.get(f'{key}_optimizer'):
            if any(int(item['step']) != candidate[f'{key}_total_updates'] for item in optimizer['state'].values()):
                raise ValueError(f'The {key} optimizer step count does not match the recorded updates.')
    files.weights(f'{pair}/risk_calibrated.pt', candidate, 1_000_000)
    training = dict(steps=fresh_replay['size'], updates=cfg['optimizer_updates'], games=len(games),
                    wins=sum(x['won'] for x in games), replay_pool_steps=replay['size'],
                    clicked_mines=hits, risk_total_updates=candidate['risk_total_updates'])
    if cfg.get('probe_rate'):
        training.update(alternate_clicks=replay['probes'], probe_start=replay.get('probe_start', 0.),
                        same_board_pairs=len(replay['same_board_pairs']))
    if 'risk_residual_total_updates' in candidate:
        training['risk_residual_total_updates'] = candidate['risk_residual_total_updates']
    if 'risk_public_total_updates' in candidate:
        training['risk_public_total_updates'] = candidate['risk_public_total_updates']
    if 'risk_clue_total_updates' in candidate:
        training['risk_clue_total_updates'] = candidate['risk_clue_total_updates']
    if 'risk_win_total_updates' in candidate:
        training['risk_win_total_updates'] = candidate['risk_win_total_updates']
        known = replay['episode_outcomes'].ge(0)
        revealed = replay['arrays'][0].ge(0).flatten(1).sum(1)
        training['win_labeled_moves'] = int(known.sum())
        threshold = cfg['risk_win_late_start'] * (SIZE * SIZE - MINES)
        training['late_win_labeled_moves'] = int((known & (revealed > threshold)).sum())
    if cfg.get('late_fork_rate'):
        training.update(late_forks=fresh_replay['late_forks'], fork_steps=fresh_replay['fork_steps'],
                        completed_fork_steps=fresh_replay['complete_fork_steps'],
                        late_win_pairs=len(replay.get('late_win_pairs', ())))
    files.json(f'{pair}/training.json', training)
    del fresh_replay, replay, control, candidate, source, policy

    def evaluation_progress(phase):
        return lambda arm, n: update(phase, arm=arm, evaluated=n, target_games=cfg['eval_games'])

    arms = ('origin', 'control', 'risk_calibrated')
    evaluated = {arm: evaluate_arm(files, pair, path, arm, cfg, batch_size, check, evaluation_progress('evaluate'))
                 for arm in arms}
    results = [row(arm, evaluated[arm][1]) for arm in arms]
    comparisons = {arm: compare(evaluated['risk_calibrated'][0], evaluated[arm][0], cfg) for arm in ('origin', 'control')}
    entry = dict(pair=number, folder=pair, variant=name, variant_class=variant_class,
                 control_kind='risk' if matched_risk else 'dqn',
                 training=training, results=results, paired=comparisons,
                 confirmation=None, accepted=False)
    files.csv(f'{pair}/comparison.csv', results)
    files.json(f'{pair}/result.json', entry)
    comparisons_required = ('origin', 'control') if matched_risk else ('origin',)
    promotion_trial = all(promising(comparisons[arm], cfg) for arm in comparisons_required)
    target_candidates = tuple(arm for arm in ('origin', 'risk_calibrated') if passes_target(evaluated[arm][1], cfg))
    if promotion_trial or target_candidates:
        confirm_cfg = dict(cfg, eval_seed=221_000_000 + number * 10000)
        confirm_prefix = f'{pair}/confirmation'
        confirm_arms = (*comparisons_required, 'risk_calibrated') if promotion_trial else target_candidates
        checked = {arm: evaluate_arm(files, confirm_prefix, path, arm, confirm_cfg, batch_size, check,
                                     evaluation_progress('confirm')) for arm in confirm_arms}
        confirmation = dict(seed=confirm_cfg['eval_seed'])
        for arm, name_in_report in (('origin', 'origin'), ('control', 'control'), ('risk_calibrated', 'candidate')):
            if arm in checked:
                confirmation[name_in_report] = row(arm, checked[arm][1])
        entry['confirmation'] = confirmation
        if promotion_trial:
            deltas = {arm: compare(checked['risk_calibrated'][0], checked[arm][0], cfg) for arm in comparisons_required}
            confirmation['paired'] = deltas['origin']
            if matched_risk:
                confirmation['paired_control'] = deltas['control']
            if all(promising(delta, cfg) for delta in deltas.values()):
                entry['accepted'] = True
                state['best'] = dict(confirmation['candidate'], model=f'{pair}/risk_calibrated.pt',
                                     eval_seed=confirm_cfg['eval_seed'])
                state['learning_method'] = {key: cfg[key] for key in METHOD_OPTIONS if key in cfg}
                if tweaks:
                    state['learning_method_name'] = name
        priority = ('risk_calibrated', 'origin') if entry['accepted'] else ('origin', 'risk_calibrated')
        for stable_arm in priority:
            if stable_arm not in target_candidates or not passes_target(checked[stable_arm][1], cfg):
                continue
            tests = (evaluated[stable_arm][1], checked[stable_arm][1])
            verified_model = (f'{pair}/risk_calibrated.pt' if stable_arm == 'risk_calibrated'
                              else source_path.relative_to(files.root).as_posix())
            state['target_confirmed'] = True
            state['target_verification'] = dict(model=verified_model, pair=number, arm=stable_arm, tests=[
                dict(seed=seed, wins=metrics['wins'], games=metrics['games'], win_rate=metrics['win_rate'],
                     lower=metrics['win_ci'][0])
                for seed, metrics in zip((cfg['eval_seed'], confirm_cfg['eval_seed']), tests, strict=True)])
            break
    files.json(f'{pair}/result.json', entry)
    state['results'].append(entry)
    files.json(f'{prefix}/state.json', state)
    report(files, prefix, state)
    print(f'Pair {number}: {results[0]["win_rate"]:.2%}, {results[1]["win_rate"]:.2%}, '
          f'{results[2]["win_rate"]:.2%}, accepted={entry["accepted"]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    end = parser.add_mutually_exclusive_group(required=True)
    end.add_argument('--deadline', type=datetime.fromisoformat)
    end.add_argument('--until-target', action='store_true')
    parser.add_argument('--continue-from', type=Path, help='Continue a stopped overnight study without altering its files.')
    args = parser.parse_args()
    if args.deadline and (args.deadline.utcoffset() is None or args.deadline <= datetime.now(KST)):
        parser.error('Provide a future deadline with a time zone.')
    deadline = args.deadline.astimezone(KST) if args.deadline else None
    deadline_text = deadline.isoformat() if deadline else None
    limit = read_json(ROOT / 'research_round3_config.json')
    files = Files(RUN, limit['limits'])
    reference = read_json(REFERENCE / 'summary.json')
    first = next(x for x in reference['results'] if x['arm'] == 'risk_calibrated')
    if first['win_rate'] != .829 or reference['plan']['stage'] != 1:
        raise ValueError('The overnight origin must be the 82.90% beginner policy.')
    start = datetime.now(KST)
    prefix = start.strftime('beginner_90_overnight/%Y%m%d-%H%M%S')
    print(f'Study directory: {RUN / prefix}', flush=True)
    set_process_priority('below_normal')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with training_lock():
        if args.continue_from:
            previous = args.continue_from.resolve()
            if previous.parent != RUN / 'beginner_90_overnight':
                parser.error('Choose a study under the overnight runs directory.')
            state = read_json(previous / 'state.json')
            if read_json(previous / 'status.json')['phase'] != 'stopped' or not state.get('finished_at'):
                parser.error('Safely stop the previous overnight study before continuing.')
            if deadline and (not state['deadline'] or datetime.fromisoformat(state['deadline']) != deadline):
                parser.error('The deadline must match the previous overnight study.')
            best = (RUN / state['best']['model']).resolve()
            if RUN / 'beginner_90_overnight' not in best.parents or not best.is_file():
                parser.error('The preserved policy checkpoint is missing.')
            state.pop('reason', None)
            state.pop('finished_at', None)
            state['deadline'] = deadline_text
            if not state.get('target_verification'):
                state['target_confirmed'] = False
            if 'learning_method' not in state:
                latest_acceptance = next((entry for entry in reversed(state['results']) if entry['accepted']), None)
                if latest_acceptance:
                    plan = read_json(RUN / latest_acceptance['folder'] / 'plan.json')
                    state['learning_method'] = {key: plan['config'][key] for key in METHOD_OPTIONS if key in plan['config']}
                    state['learning_method_name'] = plan['variant']
            state['continued_from'] = previous.relative_to(RUN).as_posix()
            state.setdefault('study_started_at', state['started_at'])
            state['started_at'] = start.isoformat()
            for entry in state['results']:
                if entry['variant'] == 'self_play_games.csv':
                    original_plan = read_json(RUN / entry['folder'] / 'plan.json')
                    entry['variant'] = original_plan['variant']
        else:
            origin = (REFERENCE / 'risk_calibrated.pt').read_bytes()
            files.write(f'{prefix}/origin_82_90.pt', origin)
            state = dict(deadline=deadline_text, started_at=start.isoformat(),
                         source=(REFERENCE / 'risk_calibrated.pt').relative_to(RUN).as_posix(),
                         source_sha256=hashlib.sha256(origin).hexdigest(), results=[], target_confirmed=False,
                         best=dict(first, model=f'{prefix}/origin_82_90.pt', eval_seed=reference['config']['eval_seed']))
        files.json(f'{prefix}/state.json', state)
        report(files, prefix, state)
        latest = {}

        def check():
            if deadline and datetime.now(KST) >= deadline:
                raise Stopped('설정한 학습 마감 시각 도달')
            if (RUN / prefix / 'stop.request').is_file():
                raise Stopped('사용자 안전 중단 요청')

        def status(phase, **extra):
            latest.clear()
            latest.update(extra)
            files.json(f'{prefix}/status.json', dict(phase=phase, pid=os.getpid(), updated_at=timestamp(),
                                                    deadline=state['deadline'], completed_pairs=len(state['results']),
                                                    best=state['best'], torch_threads=torch.get_num_threads(),
                                                    interop_threads=torch.get_num_interop_threads(),
                                                    max_hours=None if deadline is None else (deadline - start).total_seconds() / 3600,
                                                    target_confirmed=state['target_confirmed'], **extra))

        try:
            while not state['target_confirmed']:
                check()
                run_pair(files, prefix, state, reference['config'], limit['eval_batch'], check, status)
            raise Stopped('독립 평가 두 세트에서 승률 90% 목표 검증 완료')
        except (Stopped, RunLimit, KeyboardInterrupt) as error:
            state['reason'] = str(error) or '사용자 안전 중단 요청'
            state['finished_at'] = timestamp()
            try:
                files.json(f'{prefix}/state.json', state)
                report(files, prefix, state)
                status('stopped', reason=state['reason'], last_progress=latest.copy())
            except RunLimit:
                print('Saved models and comparisons remain on disk. The storage limit prevented a final status write.', flush=True)
            print(state['reason'], flush=True)
        except Exception as error:
            status('error', reason=str(error), last_progress=latest.copy())
            raise


if __name__ == '__main__':
    main()
