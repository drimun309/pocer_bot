import assert from 'node:assert/strict';
import fs from 'node:fs';
import { loadFullBlueprint,createBlueprintPlayer } from '../blueprint-runtime.mjs';
import { Hand,RANKS,SUITS } from '../.reference/room/src/poker.js';
import { seededRandom } from '../.reference/room/bots/random.js';

const full=await loadFullBlueprint();let edges=0,infosets=0;
const clone=hand=>Object.assign(Object.create(Hand.prototype),structuredClone(hand));
const deck=[...RANKS].flatMap(r=>[...SUITS].map(s=>r+s));
for(const button of [0,1]){
  function visit(index,hand){
    const node=full.blueprint.node(index);
    if(node.type!==0){while(hand.status==='runout')hand.advanceRunout();assert.equal(hand.status,'finished');return;}
    assert.equal(hand.actor,node.player===0?button:1-button);
    assert.equal(['preflop','flop','turn','river'][node.street],hand.street);
    assert.deepEqual([hand.players[button].total,hand.players[1-button].total],node.contrib);
    for(const child of full.blueprint.children(index)){
      const next=clone(hand),n=full.blueprint.node(child.node);
      const kind=n.actKind;
      const action=['fold','check','call'].includes(kind)?{kind}:{kind:'raise_to',amount:n.contrib[node.player]-
        (hand.players[next.actor].total-hand.players[next.actor].contribution)};
      next.act(next.actor,action);next.assertInvariant();edges++;visit(child.node,next);
    }
  }
  visit(0,new Hand({button,deck}));
}
for(let i=0;i<full.blueprint.numNodes;i++){
  const node=full.blueprint.node(i);if(node.type!==0)continue;
  for(let bucket=0;bucket<full.blueprint.header.buckets[node.street];bucket++){
    const answer=full.blueprint.strategyAt(i,bucket);
    assert.ok(answer.visited);assert.ok(Math.abs(answer.probs.reduce((a,b)=>a+b,0)-1)<1e-10);infosets++;
  }
}
const player=await createBlueprintPlayer({random:seededRandom('full-blueprint-audit')});
for(const stacks of [[10000,10000],[7500,12500],[2500,2500]]){
  const hand=new Hand({stacks,deck});let decisions=0;
  while(hand.status!=='finished'){
    if(hand.status==='runout'){hand.advanceRunout();continue;}
    const result=await player.decide(hand.observation(hand.actor),'audit/'+stacks.join('/'));
    hand.act(hand.actor,result.action);hand.assertInvariant();if(++decisions>100)throw new Error('Nonterminating hand');
  }
}
const report={schema:'full-blueprint-audit-v4',room_edges_both_buttons:edges,visited_infosets:infosets,agent:player.stats,gto_certified:false};
fs.writeFileSync(new URL('../data/gto/blueprint-v4/room-parity.json',import.meta.url),JSON.stringify(report,null,2));
console.log(JSON.stringify(report));
