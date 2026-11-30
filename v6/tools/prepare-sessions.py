"""Freeze the locally recorded V5 sessions and build private-observation training examples."""
import argparse
import collections
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from room_game import DECK, STREETS, action_menu, features

SAMARA = dt.timezone(dt.timedelta(hours=4))


def local_day(at):
    return dt.datetime.fromisoformat(at.replace('Z', '+00:00')).astimezone(SAMARA).date().isoformat()


def complete_prefix(path):
    # Capture a fixed byte boundary while the playing process keeps appending.
    with path.open('rb') as stream:
        size = path.stat().st_size
        data = stream.read(size)
    end = data.rfind(b'\n') + 1
    return data[:end], {'path': str(path), 'captured_bytes': end, 'source_bytes_at_capture': size,
                        'sha256': hashlib.sha256(data[:end]).hexdigest()}


def validate_observation(state):
    hero, other = state['hero'], state['opponent']
    if 'cards' in other or 'deck' in state:
        raise ValueError('Hidden opponent cards/deck in training observation')
    cards = hero['cards'] + state['board']
    if len(hero['cards']) != 2 or len(cards) != len(set(cards)) or any(c not in DECK for c in cards):
        raise ValueError('Invalid private/public cards')
    if state['actor'] != hero['seat'] or hero['seat'] == other['seat']:
        raise ValueError('Invalid acting seat')
    if hero['total'] + other['total'] != state['pot'] or state['bigBlind'] != 100:
        raise ValueError('Incompatible pot/blinds')
    if any(p[k] < 0 for p in [hero, other] for k in ['stack', 'total', 'contribution']):
        raise ValueError('Negative chips')


def training_target(record):
    menu = action_menu(record['state'])
    def slot(action):
        return next((index for index, option in menu.items() if option == action), None)
    chosen = slot(record['action'])
    target = np.zeros(9, np.float32)
    if record.get('evGuard', {}).get('changed') or not record.get('options'):
        if chosen is None or record['mode'] == 'monte-carlo-fallback':
            return None, 'unsupported_or_fallback'
        target[chosen] = 1
        source = 'guarded_action' if record.get('evGuard', {}).get('changed') else 'recorded_action'
    else:
        for option in record['options']:
            probability = float(option['prob'])
            if not np.isfinite(probability) or probability < 0:
                raise ValueError('Invalid teacher probability')
            if probability == 0:
                continue
            action = (dict(kind='raise_to', amount=option['toAmount'])
                      if option['action'] in ['raise', 'allin'] else dict(kind=option['action']))
            index = slot(action)
            if index is None:
                return None, 'unsupported_distribution'
            target[index] += probability
        if not 0.99 <= float(target.sum()) <= 1.01:
            raise ValueError('Teacher distribution is not normalized')
        target /= target.sum()
        source = 'teacher_distribution'
    mask = np.array([i in menu for i in range(9)], bool)
    return (target, mask), source


def split_matches(rows, validation_fraction=0.2):
    first = {}
    for row in rows:
        first.setdefault(row['matchId'], row['at'])
    split = {}
    for day in sorted({local_day(at) for at in first.values()}):
        matches = sorted((key for key, at in first.items() if local_day(at) == day), key=first.get)
        cut = max(1, min(len(matches) - 1, int(len(matches) * (1 - validation_fraction))))
        split.update({key: int(i >= cut) for i, key in enumerate(matches)})
    return split


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--days', nargs='+', default=['2026-11-07', '2026-11-08'])
    p.add_argument('--out', required=True)
    args = p.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    raw, source = complete_prefix(ROOT.parent / '.runtime/training/decisions.jsonl')
    live = json.loads((ROOT.parent / '.runtime/status.json').read_text())
    identity_keys = ['policySha256', 'rangeBookSha256', 'evPolicySha256']
    rows, seen, counts, filtered = [], set(), collections.Counter(), collections.Counter()
    allowed = ['at', 'model', *identity_keys, 'matchId', 'tableId', 'requestId', 'state', 'action', 'mode', 'options', 'evGuard']
    for line in raw.splitlines():
        record = json.loads(line)
        if local_day(record['at']) not in args.days or record.get('model') != 'range-ev-v5':
            continue
        if record.get('tableId') != live['tableId'] or any(record.get(k) != live[k] for k in identity_keys):
            filtered['other_identity'] += 1
            continue
        if record['requestId'] in seen:
            filtered['duplicate_request'] += 1
            continue
        validate_observation(record['state'])
        seen.add(record['requestId'])
        rows.append({key: record[key] for key in allowed if key in record})
        counts[local_day(record['at'])] += 1
    if not rows:
        raise ValueError('No compatible V5 records')
    hashes = {}
    for day in args.days:
        path = out / f'decisions-{day}.jsonl'
        path.write_text(''.join(json.dumps(r, separators=(',', ':')) + '\n' for r in rows if local_day(r['at']) == day), encoding='utf-8')
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    # The currently observed last match is archived, but not used for fitting or validation.
    active = rows[-1]['matchId']
    finished_rows = [r for r in rows if r['matchId'] != active]
    splits = split_matches(finished_rows)
    x, y, masks, groups, streets, days, match_ids, request_ids, target_sources = [], [], [], [], [], [], [], [], []
    hand_keys = {(r['matchId'], r['state']['hand']) for r in rows}
    for i, row in enumerate(finished_rows):
        state = row['state']
        depth = min(p['stack'] + p['total'] for p in [state['hero'], state['opponent']]) / 100
        if not 10 <= depth <= 100:
            filtered['outside_depth_10_100'] += 1
            continue
        if len(state['history']) > 64:
            filtered['history_over_64'] += 1
            continue
        result, source_name = training_target(row)
        if result is None:
            filtered[source_name] += 1
            continue
        target, mask = result
        x.append(features(state, 64)); y.append(target); masks.append(mask)
        groups.append(splits[row['matchId']]); streets.append(STREETS.index(state['street']))
        days.append(local_day(row['at'])); match_ids.append(row['matchId']); request_ids.append(row['requestId'])
        target_sources.append(source_name)
        if (i + 1) % 5000 == 0:
            print(json.dumps({'processed': i + 1, 'eligible': len(x)}), flush=True)
    if set(groups) != {0, 1}:
        raise ValueError('Both whole-match training and validation are required')
    dataset = out / 'dataset.npz'
    np.savez_compressed(dataset, x=np.asarray(x), y=np.asarray(y), legal=np.asarray(masks), split=np.asarray(groups, np.uint8),
                        street=np.asarray(streets, np.uint8), day=np.asarray(days), match_id=np.asarray(match_ids),
                        request_id=np.asarray(request_ids), target_source=np.asarray(target_sources))
    hashes[dataset.name] = hashlib.sha256(dataset.read_bytes()).hexdigest()
    completed_raw, completion_source = complete_prefix(ROOT.parent / '.runtime/training/completed-hands.jsonl')
    completed = [json.loads(line) for line in completed_raw.splitlines()]
    completed = [r for r in completed if (r['matchId'], r['hand']['number']) in hand_keys]
    completion_path = out / 'completed-hands.jsonl'
    completion_path.write_text(''.join(json.dumps(r) + '\n' for r in completed), encoding='utf-8')
    hashes[completion_path.name] = hashlib.sha256(completion_path.read_bytes()).hexdigest()
    report = {'schema': 'v5-session-dataset-v1', 'captured_at': dt.datetime.now(dt.timezone.utc).isoformat(),
              'timezone': 'Europe/Samara (UTC+04:00)', 'days': dict(counts), 'source': source,
              'model': 'range-ev-v5', 'v5_identity': {k: live[k] for k in identity_keys},
              'decision_rows': len(rows), 'unique_hands_with_decisions': len(hand_keys),
              'unique_matches': len({r['matchId'] for r in rows}), 'training_rows': groups.count(0), 'validation_rows': groups.count(1),
              'training_matches': len({m for m, group in zip(match_ids, groups) if group == 0}),
              'validation_matches': len({m for m, group in zip(match_ids, groups) if group == 1}),
              'streets': dict(collections.Counter(STREETS[s] for s in streets)),
              'label_sources': dict(collections.Counter(target_sources)), 'filtered': dict(filtered),
              'excluded_open_match': active, 'input_size': 549, 'num_actions': 9, 'depths': [10, 20, 40, 60, 100],
              'history_limit': 64, 'completed_hand_records': len(completed), 'completion_source': completion_source,
              'server_archive_complete': False, 'credentials_included': False, 'files_sha256': hashes,
              'limitations': ['Only decisions actually recorded by V5 are available.',
                              'Completed outcomes have partial coverage; they are not training features or labels.',
                              'Targets imitate V5; this is supervision, not counterfactual regret/GTO ground truth.',
                              'Validation is chronologically held out by whole match and is used for early stopping.']}
    (out / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
