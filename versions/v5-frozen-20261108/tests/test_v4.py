import gzip
import unittest
import numpy as np
import torch
from gto import ROOT,read_json,sha256
from preflop import Blueprint,CONFIG,load_blueprint
from train_shortstack import solve,metrics


class V4Checks(unittest.TestCase):
    def test_shortstack_solver_converges_in_a_small_known_zero_sum_game(self):
        equity=np.array([[0.5,0.25],[0.75,0.5]])
        joint=np.full((2,2),0.25)
        strategies=solve(equity,[1,3,10],joint,iterations=1500)
        self.assertTrue(np.isfinite(strategies).all())
        self.assertTrue(np.allclose(strategies.sum(-1),1))
        for depth,strategy in zip([1,3,10],strategies):
            self.assertLess(metrics(strategy,equity,depth,joint)['nash_conv_bb'],0.005)
        self.assertTrue((strategies[0,1,:,1]==1).all())

    def test_every_exported_neural_strategy_respects_the_teacher_guard(self):
        path=ROOT/'models/blueprint-v4-policy.gpobp.gz'
        if not path.exists():self.skipTest('V4 not trained')
        report=read_json(ROOT/'models/blueprint-v4-export.json')
        self.assertEqual(sha256(path),report['policy_sha256'])
        self.assertEqual(sha256(ROOT/'models/blueprint-v4.pt'),report['checkpoint_sha256'])
        source=load_blueprint(read_json(CONFIG));derived=Blueprint(gzip.decompress(path.read_bytes()))
        self.assertEqual(source.nodes,derived.nodes)
        gates=gzip.decompress((ROOT/'models/blueprint-v4-gates.gz').read_bytes());count=0
        for i,node in enumerate(source.nodes):
            if node.type!=0:continue
            nb=source.header['buckets'][node.street];size=nb*node.nact
            p=np.frombuffer(source.data,np.uint8,count=size,offset=source.header['strategy_offset']+node.strategy_offset).reshape(nb,node.nact)
            q=np.frombuffer(derived.data,np.uint8,count=size,offset=derived.header['strategy_offset']+node.strategy_offset).reshape(nb,node.nact)
            self.assertTrue((q.sum(1)==255).all())
            safe=np.frombuffer(gates,np.uint8,count=size,offset=node.strategy_offset).reshape(nb,node.nact)[:,0].astype(bool)
            self.assertTrue(np.array_equal(p[~safe],q[~safe]));count+=int(safe.sum())
            if safe.any():
                a=p[safe].astype(float)/255;b=q[safe].astype(float)/255
                kl=(a*(np.log(np.maximum(a,1e-30))-np.log(np.maximum(b,1e-30)))).sum(1)
                self.assertLessEqual(float(kl.max()),0.01+1e-12)
                self.assertLessEqual(float((np.abs(a-b).sum(1)/2).max()),0.025+1e-12)
                allin=next((k for k,child in enumerate(range(node.child,node.child+node.nact))
                            if source.nodes[child].action_kind==6),None)
                if allin is not None:self.assertLessEqual(float(np.abs(a[:,allin]-b[:,allin]).max()),0.005+1e-12)
        self.assertEqual(count,report['neural_infosets'])


if __name__=='__main__':unittest.main()
