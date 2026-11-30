"""Audit and export every visited infoset of the pinned full-game MCCFR teacher."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from gto import ROOT, read_json, sha256, write_json
from preflop import CONFIG, REFERENCE, load_blueprint

SLOTS={1:0,2:1,3:2,6:7}

def action_slot(node):
    if node.action_kind in SLOTS:return SLOTS[node.action_kind]
    return {(4,500):3,(4,1000):4,(5,500):5,(5,1000):6}[(node.action_kind,node.frac_milli)]

def main():
    source=read_json(CONFIG);bp=load_blueprint(source)
    names=['policy.gpobp.gz','flop.u8.gz','turn.u8.gz','boards.u32.gz','meta.json']
    paths=['blueprint/web/'+n for n in names]
    subprocess.run(['git','-c',f'safe.directory={REFERENCE.as_posix()}','-C',str(REFERENCE),'diff','--exit-code','HEAD','--',*paths],check=True,capture_output=True)
    manifest={**source,'schema':'full-blueprint-v4-source','assets':{n:sha256(REFERENCE/'blueprint/web'/n) for n in names},
              'scope':'Published quantized 100-BB full-game abstract MCCFR teacher; independent equilibrium error is not certified.'}
    write_json(ROOT/'configs/full-blueprint.json',manifest)
    node_ids=[];bucket_ids=[];targets=[];splits=[];streets=[];masks=np.zeros((len(bp.nodes),8),dtype=np.bool_)
    rng=np.random.default_rng(20261110);counts={};offsets=[0,169,369,569]
    for index,node in enumerate(bp.nodes):
        if node.type!=0:continue
        nb=bp.header['buckets'][node.street]
        raw=np.frombuffer(bp.data,dtype=np.uint8,count=nb*node.nact,
                          offset=bp.header['strategy_offset']+node.strategy_offset).reshape(nb,node.nact)
        if not (raw.sum(1)==255).all():raise ValueError('Unvisited or malformed source policy')
        labels=np.zeros((nb,8),dtype=np.uint8)
        slots=[action_slot(bp.nodes[child]) for child in range(node.child,node.child+node.nact)]
        if len(set(slots))!=len(slots):raise ValueError('Duplicate action slot')
        labels[:,slots]=raw;masks[index,slots]=True
        order=rng.permutation(nb);split=np.zeros(nb,dtype=np.uint8)
        split[order[:nb//10]]=1;split[order[nb//10:2*(nb//10)]]=2
        node_ids.extend([index]*nb);bucket_ids.extend(range(offsets[node.street],offsets[node.street]+nb))
        targets.append(labels);splits.extend(split);streets.extend([node.street]*nb)
        counts[node.street]=counts.get(node.street,0)+nb
    out=ROOT/'data/gto/blueprint-v4';out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'teacher.npz',nodes=np.asarray(node_ids,np.int32),buckets=np.asarray(bucket_ids,np.int16),
        targets=np.concatenate(targets),splits=np.asarray(splits,np.uint8),streets=np.asarray(streets,np.uint8),masks=masks)
    write_json(out/'manifest.json',{'schema':'full-blueprint-distillation-v4','source':manifest,'rows':len(node_ids),
        'street_rows':counts,'node_count':len(bp.nodes),'bucket_count':769,'dataset_sha256':sha256(out/'teacher.npz'),
        'split':'Seeded held-out (betting-node, private-bucket) pairs within every decision node; not independent poker games',
        'gto_certified':False,'live_play_ready':False})
    print(json.dumps({'rows':len(node_ids),'street_rows':counts,'data':str(out)},indent=2))

if __name__=='__main__':main()
