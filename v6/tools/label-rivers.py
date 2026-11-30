"""Generate river CFR+ targets from a frozen private session snapshot, using public entry beliefs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from room_game import DECK, card_id
from river_solver import RANGE_SCHEMA, RiverSolver, board_kernel, public_ranges, range_features, reconstruct, river_features, tree


def label(job):
    index, record, split, count, iterations, out, seed = job
    state = record['state']; start = time.perf_counter()
    kernel = board_kernel(tuple(state['board'])); priors, provenance = public_ranges(state, kernel)
    solver = RiverSolver(tree(reconstruct(state)), kernel, priors)
    initial = solver.quality()['exploitability_chips']
    quality = solver.solve(iterations, target_gap=max(2, state['pot']*.01))
    accepted = quality['exploitability_chips'] <= max(5, state['pot']*.02)
    quality.update(index=index, request_id=record['requestId'], match_id=record['matchId'],
                   root_pot=state['pot'], initial_exploitability_chips=initial, accepted=accepted,
                   elapsed_seconds=time.perf_counter()-start, range_model=provenance)
    prefix = Path(out) / 'teachers' / f'{index:04}'
    if accepted:
        policy = solver.policy(solver.root, average=True)
        rng = np.random.default_rng(seed + index)
        actual = tuple(sorted(card_id(c) for c in state['hero']['cards']))
        actual_index = int(np.flatnonzero((kernel.combos == actual).all(axis=1))[0])
        chances = .5*priors[state['actor']] + .5/len(kernel.combos)
        chosen = np.unique(np.r_[actual_index, rng.choice(len(chances), min(count, len(chances)), replace=False, p=chances)])
        mass, weak, tied = kernel.masses(priors[1-state['actor']]); um, uw, ut = kernel.masses(np.ones(len(chances)))
        context = (range_features(state, kernel, priors), (weak+.5*tied)/mass, (uw+.5*ut)/um)
        x = []; y = np.zeros((len(chosen), 9), np.float32); legal = np.zeros_like(y, dtype=bool)
        for j, combo_index in enumerate(chosen):
            variant = {**state, 'hero': {**state['hero'], 'cards': [DECK[c] for c in kernel.combos[combo_index]]}}
            x.append(river_features(variant, 64, kernel, priors, context))
            y[j, list(solver.root.slots)] = policy[combo_index]
            legal[j, list(solver.root.slots)] = True
        np.savez_compressed(prefix.with_suffix('.npz'), x=np.array(x), y=y, legal=legal,
                            split=np.full(len(x),split,np.uint8), street=np.full(len(x),3,np.uint8),
                            day=np.full(len(x),record['at'][:10]), match_id=np.full(len(x),record['matchId']),
                            request_id=np.array([record['requestId']+'/'+str(i) for i in chosen]),
                            target_source=np.full(len(x),'river-cfr-plus'),
                            public_priors=priors, root_strategy=policy, combos=kernel.combos, selected_combos=chosen)
        quality['examples'] = len(x)
    prefix.with_suffix('.json').write_text(json.dumps({'state':state, 'quality':quality},indent=2)+'\n')
    return quality


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sessions', default='data/sessions/v5-20261107-08-snapshot-01')
    p.add_argument('--out', default='data/sessions/river-cfr-01')
    p.add_argument('--roots', type=int, default=96)
    p.add_argument('--hands-per-root', type=int, default=256)
    p.add_argument('--iterations', type=int, default=384)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=20261109)
    args = p.parse_args()
    sessions = (ROOT/args.sessions).resolve(); out = (ROOT/args.out).resolve()
    out.mkdir(parents=True,exist_ok=False); (out/'teachers').mkdir()
    manifest = json.loads((sessions/'manifest.json').read_text())
    dataset = sessions/'dataset.npz'
    if hashlib.sha256(dataset.read_bytes()).hexdigest()!=manifest['files_sha256']['dataset.npz']:
        raise ValueError('Session snapshot checksum mismatch')
    arrays = np.load(dataset,allow_pickle=False)
    groups = dict(zip(arrays['request_id'],arrays['split'].tolist()))
    rng = np.random.default_rng(args.seed); pools = {0:{},1:{}}
    for day_file in sorted(sessions.glob('decisions-*.jsonl')):
        if hashlib.sha256(day_file.read_bytes()).hexdigest()!=manifest['files_sha256'][day_file.name]:
            raise ValueError('Raw session snapshot checksum mismatch')
        for line in day_file.open():
            record = json.loads(line)
            if record['state']['street']!='river' or record['requestId'] not in groups: continue
            split = groups[record['requestId']]
            pools[split].setdefault((record['matchId'],record['state']['hand']),[]).append(record)
    selected=[]
    for split,count in [(0,args.roots*3//4),(1,args.roots-args.roots*3//4)]:
        hands=list(pools[split].values());rng.shuffle(hands)
        for records in hands[:count]: selected.append((records[int(rng.integers(len(records)))],split))
    jobs=[(i,record,split,args.hands_per_root,args.iterations,str(out),args.seed) for i,(record,split) in enumerate(selected)]
    quality=[];started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(label,job) for job in jobs]):
            result=future.result();quality.append(result)
            progress={'completed':len(quality),'total':len(jobs),'accepted':sum(r['accepted'] for r in quality),
                      'last_seconds':result['elapsed_seconds'],'last_gap_bb':result['exploitability_chips']/100,
                      'elapsed_seconds':time.perf_counter()-started}
            (out/'progress.json').write_text(json.dumps(progress,indent=2)+'\n')
            if len(quality)%4==0 or len(quality)==len(jobs):print(json.dumps(progress),flush=True)
    fields=['x','y','legal','split','street','day','match_id','request_id','target_source']
    parts={name:[] for name in fields}
    for path in sorted((out/'teachers').glob('*.npz')):
        with np.load(path,allow_pickle=False) as part:
            for name in fields:parts[name].append(part[name])
    arrays={name:np.concatenate(values) for name,values in parts.items()}
    for split in [0,1]:
        if not (arrays['split']==split).any():raise ValueError('Both whole-match data splits are required')
    if set(arrays['match_id'][arrays['split']==0]) & set(arrays['match_id'][arrays['split']==1]):
        raise ValueError('Training/validation match leakage')
    path=out/'dataset.npz';np.savez_compressed(path,**arrays)
    report={'schema':'river-cfr-teacher-dataset-v1','feature_schema':RANGE_SCHEMA,'policy_streets':['river'],
            'history_limit':64,'input_size':890,'num_actions':9,'depths':[10,20,40,60,100],
            'source_manifest':str(sessions/'manifest.json'),'args':vars(args),
            'training_rows':int((arrays['split']==0).sum()),'validation_rows':int((arrays['split']==1).sum()),
            'accepted_roots':sum(r['accepted'] for r in quality),'rejected_roots':sum(not r['accepted'] for r in quality),
            'files_sha256':{'dataset.npz':hashlib.sha256(path.read_bytes()).hexdigest()},
            'quality':sorted(quality,key=lambda r:r['index']),'elapsed_seconds':time.perf_counter()-started,
            'full_nlhe_gto_certified':False,'safe_continual_resolving':False,
            'limitations':['Entry ranges use a regularized 100BB preflop reference and heuristic postflop likelihoods.',
                           'Best-response bounds apply only to this finite river game and these entry ranges.',
                           'Isolated subgame solutions need not preserve full-game equilibrium.',
                           'Validation uses whole matches; counterfactual hands from one root stay in the same split.']}
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='quality'},indent=2),flush=True)


if __name__=='__main__':main()
