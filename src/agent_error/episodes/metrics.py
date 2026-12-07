"""Annotation-episode-valid metrics on uninterrupted per-step alarm flags."""
from __future__ import annotations
from collections import defaultdict
from typing import Sequence
import numpy as np
from agent_error.evidence.alarms import monitor as legacy_monitor

VERSION = 'annotation_episodes_v2'

def intervals(labels: Sequence[int]) -> list[tuple[int, int]]:
    """Maximal incorrect intervals, inclusive ordinal endpoints."""
    result = []
    start = None
    for t, label in enumerate(list(labels) + [None]):
        if label == -1 and start is None:
            start = t
        elif label != -1 and start is not None:
            result.append((start, t - 1)); start = None
    return result

def ordered_trajectories(examples: list[dict]) -> list[list[int]]:
    by_id = defaultdict(list)
    for i, ex in enumerate(examples): by_id[ex['trajectory_id']].append(i)
    result = []
    for ids in by_id.values():
        ids.sort(key=lambda i: examples[i]['step_index'])
        assert [examples[i]['step_index'] for i in ids] == list(range(len(ids)))
        messages = [examples[i]['message_index'] for i in ids]
        assert all(a < b for a, b in zip(messages, messages[1:]))
        assert len({examples[i]['leakage_group_id'] for i in ids}) == 1
        result.append(ids)
    return result

def rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None

def episode_metrics(examples: list[dict], scores, thresholds) -> dict:
    """Threshold can differ by fold, but must be constant within a trajectory.

    Passing score-minus-threshold margins with scalar zero is equivalent and
    explicitly tested. Neither masks nor runtime states use episode boundaries.
    """
    scores = np.asarray(scores, dtype=float)
    thresholds = np.broadcast_to(np.asarray(thresholds, dtype=float), scores.shape)
    assert scores.shape == (len(examples),) and np.isfinite(scores).all()
    assert np.isfinite(thresholds).all()
    flags = scores > thresholds
    episodes, trajectories, segments = [], [], []
    for ids in ordered_trajectories(examples):
        assert np.all(thresholds[ids] == thresholds[ids[0]])
        rows = [examples[i] for i in ids]
        y = [r['label'] for r in rows]
        assert set(y) <= {-1, 0, 1}
        alarms = flags[ids]
        blocks = intervals(y)
        first = blocks[0][0] if blocks else None
        alarm_positions = np.flatnonzero(alarms)
        first_flag = int(alarm_positions[0]) if len(alarm_positions) else None
        record = {'trajectory_id': rows[0]['trajectory_id'], 'group': rows[0]['leakage_group_id'],
            'n_steps': len(ids), 'clean': not blocks, 'n_episodes': len(blocks),
            'clean_false_alarm': bool(alarms.any()) if not blocks else None,
            'alarm_first_error_exact': first_flag == first,
            'premature': bool(first is not None and alarms[:first].any()),
            'premature_step_flags': int(alarms[:first].sum()) if first is not None else 0,
            'premature_steps': int(first) if first is not None else 0,
            'legacy_any_post_onset_alarm': bool(alarms[first:].any()) if first is not None else None,
            'strict_error_step_detection': bool(np.any(alarms & (np.array(y) == -1))) if blocks else None,
            'first_episode_detection': None, 'legacy_nonincorrect_only_hit': False}
        for j, (a, b) in enumerate(blocks):
            hit = np.flatnonzero(alarms[a:b + 1])
            delay = int(hit[0]) if len(hit) else None
            episode = {'trajectory_id': record['trajectory_id'], 'group': record['group'],
                'episode_index': j, 'onset_ordinal': a, 'end_ordinal': b,
                'onset_message_index': rows[a]['message_index'], 'end_message_index': rows[b]['message_index'],
                'length': b - a + 1, 'terminal_observed_episode': b == len(y) - 1,
                'detected': delay is not None, 'missed': delay is None, 'delay': delay,
                'onset_flag': bool(alarms[a]), 'incorrect_step_flags': int(alarms[a:b+1].sum()),
                'exit_observed': b + 1 < len(y),
                'exit_false_alarm': bool(alarms[b + 1]) if b + 1 < len(y) else None}
            for k in [0, 1, 3]: episode[f'detected_within_{k}'] = delay is not None and delay <= k
            episodes.append(episode)
            if j == 0: record['first_episode_detection'] = episode['detected']
            end = blocks[j + 1][0] - 1 if j + 1 < len(blocks) else len(y) - 1
            if b < end:
                assert all(label != -1 for label in y[b + 1:end + 1])
                segments.append({'trajectory_id': record['trajectory_id'], 'group': record['group'],
                    'kind': 'between' if j + 1 < len(blocks) else 'after',
                    'start_ordinal': b + 1, 'end_ordinal': end, 'length': end - b,
                    'flagged_steps': int(alarms[b + 1:end + 1].sum()),
                    'any_flag': bool(alarms[b + 1:end + 1].any())})
        if blocks:
            assert not record['strict_error_step_detection'] or record['legacy_any_post_onset_alarm']
            assert not record['first_episode_detection'] or record['strict_error_step_detection']
            record['legacy_nonincorrect_only_hit'] = bool(record['legacy_any_post_onset_alarm'] and not record['strict_error_step_detection'])
        trajectories.append(record)
    error = [r for r in trajectories if not r['clean']]
    clean = [r for r in trajectories if r['clean']]
    exits = [r for r in episodes if r['exit_observed']]
    delays = [r['delay'] for r in episodes if r['detected']]
    counts = {'episodes': len(episodes), 'detected_episodes': sum(r['detected'] for r in episodes),
        'missed_episodes': sum(r['missed'] for r in episodes), 'onset_flags': sum(r['onset_flag'] for r in episodes),
        'terminal_episodes': sum(r['terminal_observed_episode'] for r in episodes),
        'error_trajectories': len(error), 'strict_detected_error_trajectories': sum(r['strict_error_step_detection'] for r in error),
        'legacy_detected_error_trajectories': sum(r['legacy_any_post_onset_alarm'] for r in error),
        'legacy_nonincorrect_only_hits': sum(r['legacy_nonincorrect_only_hit'] for r in error),
        'first_episodes_detected': sum(r['first_episode_detection'] for r in error),
        'premature_trajectories': sum(r['premature'] for r in error),
        'premature_step_flags': sum(r['premature_step_flags'] for r in error),
        'premature_steps': sum(r['premature_steps'] for r in error),
        'observed_exits': len(exits), 'exit_false_flags': sum(r['exit_false_alarm'] for r in exits),
        'clean_trajectories': len(clean), 'clean_false_alarm_trajectories': sum(r['clean_false_alarm'] for r in clean),
        'alarm_first_error_exact_errors': sum(r['alarm_first_error_exact'] for r in error),
        'alarm_first_error_exact_all': sum(r['alarm_first_error_exact'] for r in trajectories),
        'trajectories': len(trajectories), 'steps': len(examples),
        'components': len({e['leakage_group_id'] for e in examples})}
    for k in [0, 1, 3]: counts[f'episodes_detected_within_{k}'] = sum(r[f'detected_within_{k}'] for r in episodes)
    for kind in ['between', 'after', 'between_or_after']:
        selected = [r for r in segments if kind == 'between_or_after' or r['kind'] == kind]
        counts.update({kind+'_segments': len(selected), kind+'_flagged_segments': sum(r['any_flag'] for r in selected),
            kind+'_steps': sum(r['length'] for r in selected), kind+'_flagged_steps': sum(r['flagged_steps'] for r in selected)})
    numerator_denominator = {
        'episode_detection_rate': ('detected_episodes','episodes'),
        'episode_miss_rate': ('missed_episodes','episodes'),
        'episode_onset_recall': ('onset_flags','episodes'),
        'strict_erroneous_trajectory_detection': ('strict_detected_error_trajectories','error_trajectories'),
        'legacy_any_post_onset_alarm': ('legacy_detected_error_trajectories','error_trajectories'),
        'first_episode_detection_rate': ('first_episodes_detected','error_trajectories'),
        'premature_alarm_trajectory_rate': ('premature_trajectories','error_trajectories'),
        'exit_false_alarm_rate': ('exit_false_flags','observed_exits'),
        'clean_trajectory_far': ('clean_false_alarm_trajectories','clean_trajectories'),
        'alarm_first_error_exact_errors': ('alarm_first_error_exact_errors','error_trajectories'),
        'alarm_first_error_exact_all': ('alarm_first_error_exact_all','trajectories')}
    for k in [0, 1, 3]: numerator_denominator[f'episode_detection_within_{k}'] = (f'episodes_detected_within_{k}','episodes')
    for kind in ['between', 'after', 'between_or_after']:
        numerator_denominator[kind+'_segment_flag_rate'] = (kind+'_flagged_segments',kind+'_segments')
        numerator_denominator[kind+'_step_flag_rate'] = (kind+'_flagged_steps',kind+'_steps')
    rates = {name: rate(counts[a],counts[b]) for name,(a,b) in numerator_denominator.items()}
    rates['strict_erroneous_trajectory_miss'] = rate(len(error)-counts['strict_detected_error_trajectories'],len(error))
    rates['first_episode_miss_rate'] = rate(len(error)-counts['first_episodes_detected'],len(error))
    if error:
        assert rates['strict_erroneous_trajectory_miss'] + 1e-12 >= 1 - rates['legacy_any_post_onset_alarm']
    return {'metric_version': VERSION, 'counts': counts, 'rates': rates,
        'rate_definitions': numerator_denominator,
        'detected_only_delay': {'n': len(delays), 'values': delays,
            'mean': float(np.mean(delays)) if delays else None,
            'median': float(np.median(delays)) if delays else None,
            'q90': float(np.quantile(delays,.9)) if delays else None,
            'misses_excluded_from_delay_only': counts['missed_episodes']},
        'episodes': episodes, 'trajectory_records': trajectories, 'nonincorrect_segments': segments,
        'interpretation': 'Uninterrupted per-step flags; annotation episodes are not causal errors or verified recoveries. Terminal endpoints are observation boundaries. No true-label resets or alert suppression.'}

def compare_legacy(examples, scores, thresholds) -> tuple[dict, dict]:
    margins = np.asarray(scores) - np.asarray(thresholds)
    old = legacy_monitor(examples, margins, 0.)
    new = episode_metrics(examples, scores, thresholds)
    c = new['counts']
    assert old['n_error'] == c['error_trajectories'] and old['n_clean'] == c['clean_trajectories']
    assert old['n_error'] - old['n_misses'] == c['legacy_detected_error_trajectories']
    assert old['clean_false_alarm_rate'] == new['rates']['clean_trajectory_far']
    return old, new
