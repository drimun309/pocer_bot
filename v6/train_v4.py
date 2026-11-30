"""Full-game MCCFR distillation with a quantized, teacher-bounded deployment artifact."""
import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset,WeightedRandomSampler

from gto import ROOT,read_json,sha256,write_json
from preflop import CONFIG,load_blueprint

SCHEMA='full-game-blueprint-student-v4'
DATA=ROOT/'data/gto/blueprint-v4'
SLOTS=('fold','check','call','bet_half','bet_pot','raise_half','raise_pot','allin')

class BlueprintStudent(nn.Module):
    def __init__(self,nodes=31938,buckets=769):
        super().__init__()
        self.node=nn.Embedding(nodes,32)
        self.bucket=nn.Embedding(buckets,32)
        self.bias=nn.Embedding(nodes,8)
        self.head=nn.Sequential(nn.Linear(96,64),nn.ReLU(),nn.Linear(64,8))
        nn.init.normal_(self.node.weight,std=0.1);nn.init.normal_(self.bucket.weight,std=0.1)
        nn.init.zeros_(self.bias.weight)

    def forward(self,nodes,buckets,masks):
        public,private=self.node(nodes),self.bucket(buckets)
        return (self.head(torch.cat((public,private,public*private),-1))+self.bias(nodes)).masked_fill(~masks[nodes],-1e9)

@torch.no_grad()
def evaluate(model,values,masks):
    model.eval();sums=np.zeros((5,5),dtype=np.float64)
    for nodes,buckets,labels,streets in DataLoader(TensorDataset(*values),batch_size=8192):
        y=labels.float()/255;logp=model(nodes,buckets,masks).log_softmax(-1);p=logp.exp()
        logy=y.clamp_min(1e-30).log();uniform=masks[nodes].float()/masks[nodes].sum(-1,keepdim=True)
        kl=(y*(logy-logp)).sum(-1);tv=(y-p).abs().sum(-1)/2
        ukl=(y*(logy-uniform.clamp_min(1e-30).log())).sum(-1)
        for group in range(5):
            selected=torch.ones(len(nodes),dtype=torch.bool) if group==4 else streets==group
            sums[group]+=[float(kl[selected].sum()),float(tv[selected].sum()),float(ukl[selected].sum()),
                          float(((p[selected].argmax(-1)==y[selected].argmax(-1))).sum()),int(selected.sum())]
    return {name:{'kl':v[0]/v[4],'tv':v[1]/v[4],'uniform_kl':v[2]/v[4],'argmax_agreement':v[3]/v[4]}
            for name,v in zip(('preflop','flop','turn','river','overall'),sums) if v[4]}

@torch.no_grad()
def export_guarded(model,arrays,masks,checkpoint_hash):
    source=load_blueprint(read_json(CONFIG));strategy=bytearray(source.data[source.header['strategy_offset']:])
    accepted=0;total=0;flags=[];offsets=[0,169,369,569]
    for index,node in enumerate(source.nodes):
        if node.type!=0:continue
        nb=source.header['buckets'][node.street]
        nodes=torch.full((nb,),index,dtype=torch.long);buckets=torch.arange(nb)+offsets[node.street]
        q=model(nodes,buckets,masks).softmax(-1).numpy()
        scaled=q*255;base=np.floor(scaled).astype(np.int16)
        for row in range(nb):
            remaining=255-int(base[row].sum())
            order=np.argsort(-(scaled[row]-base[row]),kind='stable')
            base[row,order[:remaining]]+=1
        start=node.strategy_offset
        original=np.frombuffer(source.data,dtype=np.uint8,count=nb*node.nact,
                               offset=source.header['strategy_offset']+start).reshape(nb,node.nact)
        slot_map={1:0,2:1,3:2,6:7}
        slots=[]
        for child in range(node.child,node.child+node.nact):
            action=source.nodes[child]
            slots.append(slot_map[action.action_kind] if action.action_kind in slot_map else
                         {(4,500):3,(4,1000):4,(5,500):5,(5,1000):6}[(action.action_kind,action.frac_milli)])
        p=np.zeros((nb,8),dtype=np.float64);p[:,slots]=original.astype(np.float64)/255
        candidate=base.astype(np.float64)/255
        kl=(p*(np.log(np.maximum(p,1e-30))-np.log(np.maximum(candidate,1e-30)))).sum(1)
        tv=np.abs(p-candidate).sum(1)/2
        safe=(kl<=0.01)&(tv<=0.025)&(np.abs(p[:,7]-candidate[:,7])<=0.005)
        raw=np.where(safe[:,None],base[:,slots],original).astype(np.uint8)
        if not (raw.sum(1)==255).all():raise ValueError('Quantization broke probability sums')
        strategy[start:start+nb*node.nact]=raw.tobytes()
        flags.extend((start+bucket*node.nact) for bucket in np.flatnonzero(safe))
        accepted+=int(safe.sum());total+=nb
    import gzip
    header=dict(source.header)
    header['derived']={'kind':'teacher-guarded-neural-distillation','checkpoint_sha256':checkpoint_hash,
                       'max_kl':0.01,'max_tv':0.025,'max_allin_probability_change':0.005}
    records=source.data[source.header['nodes_offset']:source.header['strategy_offset']]
    for _ in range(5):
        encoded=json.dumps(header,separators=(',',':')).encode()
        node_offset=64*math.ceil((12+len(encoded))/64)
        if header['nodes_offset']==node_offset:break
        header['nodes_offset']=node_offset;header['strategy_offset']=node_offset+len(records)
    encoded=json.dumps(header,separators=(',',':')).encode()
    payload=b'GPOBP001'+len(encoded).to_bytes(4,'little')+encoded
    payload+=bytes(header['nodes_offset']-len(payload))+records+strategy
    policy_path=ROOT/'models/blueprint-v4-policy.gpobp.gz'
    policy_path.write_bytes(gzip.compress(payload,mtime=0))
    gate=np.zeros(len(strategy),dtype=np.uint8);gate[flags]=1
    gate_path=ROOT/'models/blueprint-v4-gates.gz';gate_path.write_bytes(gzip.compress(gate.tobytes(),mtime=0))
    report={'schema':SCHEMA,'policy_sha256':sha256(policy_path),'gates_sha256':sha256(gate_path),
            'checkpoint_sha256':checkpoint_hash,'teacher_source_sha256':read_json(CONFIG)['policy_sha256'],
            'neural_infosets':accepted,'teacher_fallback_infosets':total-accepted,'total_infosets':total,
            'guard':header['derived'],'gto_certified':False,'live_play_ready':False}
    write_json(ROOT/'models/blueprint-v4-export.json',report)
    print(json.dumps(report,indent=2),flush=True)

def main(args):
    random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(3)
    manifest=read_json(DATA/'manifest.json')
    if sha256(DATA/'teacher.npz')!=manifest['dataset_sha256']:raise ValueError('Teacher dataset checksum mismatch')
    archive=np.load(DATA/'teacher.npz');masks=torch.from_numpy(archive['masks'])
    splits={}
    for i,name in enumerate(('train','validation','test')):
        selected=archive['splits']==i
        splits[name]=(torch.from_numpy(archive['nodes'][selected].astype(np.int64)),
                      torch.from_numpy(archive['buckets'][selected].astype(np.int64)),
                      torch.from_numpy(archive['targets'][selected]),torch.from_numpy(archive['streets'][selected]))
    model=BlueprintStudent(manifest['node_count'],manifest['bucket_count'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.003,weight_decay=0.0001)
    streets=splits['train'][3];counts=torch.bincount(streets.long(),minlength=4).float()
    weights=counts[streets.long()].rsqrt()
    sampler=WeightedRandomSampler(weights,args.samples_per_epoch,replacement=True,generator=torch.Generator().manual_seed(args.seed))
    loader=DataLoader(TensorDataset(*splits['train']),batch_size=1024,sampler=sampler)
    best,best_epoch,state,history=float('inf'),0,None,[]
    for epoch in range(1,args.epochs+1):
        model.train()
        for nodes,buckets,y,_ in loader:
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(model(nodes,buckets,masks),y.float()/255)
            loss.backward();optimizer.step()
        validation=evaluate(model,splits['validation'],masks)
        value=sum(validation[s]['kl'] for s in ('preflop','flop','turn','river'))/4
        if value<best:
            best,best_epoch=value,epoch;state={key:value.detach().clone() for key,value in model.state_dict().items()}
        history.append({'epoch':epoch,'balanced_validation_kl':value,'validation':validation})
        if epoch==1 or epoch%5==0:print(f'epoch={epoch} balanced_validation_KL={value:.6f} best={best:.6f}',flush=True)
        if epoch-best_epoch>=args.patience:break
    model.load_state_dict(state)
    metrics={name:evaluate(model,values,masks) for name,values in splits.items()}
    path=ROOT/'models/blueprint-v4.pt'
    torch.save({'schema':SCHEMA,'state_dict':state,'node_count':manifest['node_count'],'bucket_count':manifest['bucket_count'],
        'dataset_sha256':manifest['dataset_sha256'],'slots':SLOTS,'gto_certified':False,'live_play_ready':False},path)
    write_json(path.with_name('blueprint-v4-metrics.json'),{'schema':SCHEMA,'seed':args.seed,'epochs':len(history),
        'best_epoch':best_epoch,'samples_per_epoch':args.samples_per_epoch,'split_rows':{k:len(v[0]) for k,v in splits.items()},
        'dataset_sha256':manifest['dataset_sha256'],'checkpoint_sha256':sha256(path),'metrics':metrics,'history':history,
        'evaluation':'Held-out abstract node/bucket pairs; poker strength must be measured independently.',
        'gto_certified':False,'live_play_ready':False})
    print(json.dumps({'checkpoint':str(path),'best_epoch':best_epoch,'test':metrics['test']},indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs',type=int,default=80);parser.add_argument('--samples-per-epoch',type=int,default=160000)
    parser.add_argument('--export-only',action='store_true')
    parser.add_argument('--patience',type=int,default=12);parser.add_argument('--seed',type=int,default=20261110)
    args=parser.parse_args()
    if min(args.epochs,args.samples_per_epoch,args.patience)<1:parser.error('Training counts must be positive')
    if args.export_only:
        checkpoint=torch.load(ROOT/'models/blueprint-v4.pt',weights_only=True)
        model=BlueprintStudent(checkpoint['node_count'],checkpoint['bucket_count'])
        model.load_state_dict(checkpoint['state_dict']);model.eval();torch.set_num_threads(3)
        archive=np.load(DATA/'teacher.npz');masks=torch.from_numpy(archive['masks'])
        export_guarded(model,archive,masks,sha256(ROOT/'models/blueprint-v4.pt'))
    else:main(args)
