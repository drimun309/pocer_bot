"""CFR+ for the explicitly restricted HU preflop shove/fold/call game."""
import json
import numpy as np
import torch
from gto import ROOT,read_json,sha256,write_json
from preflop import blocker_counts,class_name

def solve(equity,depths,joint,iterations=6000):
    torch.set_num_threads(2)
    p=torch.tensor(joint,dtype=torch.float64)
    payoff=(2*torch.tensor(equity,dtype=torch.float64)-1)[None,:,:]*torch.tensor(depths,dtype=torch.float64)[:,None,None]
    n=len(depths);classes=len(joint)
    regrets=torch.zeros(n,2,classes,2,dtype=torch.float64);average=torch.zeros_like(regrets)
    forced=torch.tensor(depths)<=1
    for iteration in range(1,iterations+1):
        strategy=regrets.clamp_min(0)
        strategy=torch.where(strategy.sum(-1,keepdim=True)>0,strategy/strategy.sum(-1,keepdim=True).clamp_min(1e-30),0.5)
        strategy[forced,1,:,0]=0;strategy[forced,1,:,1]=1
        x,y=strategy[:,0,:,1],strategy[:,1,:,1]
        sb_shove=(p[None,:,:]*((1-y[:,None,:])+y[:,None,:]*payoff)).sum(2)
        sb_fold=-0.5*p.sum(1)[None,:].expand(n,-1)
        bb_fold=-(p[None,:,:]*x[:,:,None]).sum(1)
        bb_call=-(p[None,:,:]*x[:,:,None]*payoff).sum(1)
        values=torch.stack((torch.stack((sb_fold,sb_shove),-1),torch.stack((bb_fold,bb_call),-1)),1)
        regrets=(regrets+values-(strategy*values).sum(-1,keepdim=True)).clamp_min(0)
        if iteration>100:average+=(iteration-100)*strategy
    strategies=average/average.sum(-1,keepdim=True)
    return strategies.numpy()

def metrics(strategy,equity,depth,joint):
    x,y=strategy[:,:,1];payoff=(2*equity-1)*depth
    v=(joint*((1-x[:,None])*(-0.5)+x[:,None]*((1-y[None,:])+y[None,:]*payoff))).sum()
    sb=np.maximum(-0.5*joint.sum(1),(joint*((1-y[None,:])+y[None,:]*payoff)).sum(1)).sum()
    bb_const=(joint*(1-x[:,None])*0.5).sum()
    bb_fold=-(joint*x[:,None]).sum(0);bb_call=-(joint*x[:,None]*payoff).sum(0)
    bb=bb_const+(bb_call if depth<=1 else np.maximum(bb_fold,bb_call)).sum()
    return {'sb_ev_bb':float(v),'nash_conv_bb':max(0,float(sb+bb))}

def main():
    path=ROOT/'data/gto/shortstack-equity.json';data=read_json(path)
    if data['classes']!=[class_name(i) for i in range(169)]:raise ValueError('Hand-class order differs')
    counts,multiplicities=blocker_counts();joint=multiplicities[:,None]*counts/(1326*1225)
    assert np.allclose(joint,joint.T) and np.isclose(joint.sum(),1)
    training=np.asarray(data['training']);validation=np.asarray(data['validation'])
    if not np.allclose(training+training.T,1):raise ValueError('Asymmetric equity matrix')
    depths=[1,1.5,2,3,5,8,10,12,15,20,25]
    strategies=solve(training,depths,joint)
    output=[]
    for depth,strategy in zip(depths,strategies):
        output.append({'depth_bb':depth,'sb_shove':strategy[0,:,1].tolist(),'bb_call':strategy[1,:,1].tolist(),
            'training_game':metrics(strategy,training,depth,joint),'independent_chance_check':metrics(strategy,validation,depth,joint)})
    result={'schema':'hu-shortstack-cfr-v4','equity_sha256':sha256(path),'classes':data['classes'],'profiles':output,
        'iterations':6000,'scope':'Only unopened SB shove/fold and BB call/fold versus an effective shove, with sampled class-equity payoffs.',
        'gto_certified':False,'live_play_ready':False}
    write_json(ROOT/'models/shortstack-v4.json',result)
    print(json.dumps({p['depth_bb']:{'training_nash_conv_bb':p['training_game']['nash_conv_bb'],
        'validation_nash_conv_bb':p['independent_chance_check']['nash_conv_bb']} for p in output},indent=2))

if __name__=='__main__':main()
