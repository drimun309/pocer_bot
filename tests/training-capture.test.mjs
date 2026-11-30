import test from 'node:test';
import assert from 'node:assert/strict';
import { publicHand,observerRecords,privateTrainingObservation } from '../training-capture.mjs';

test('anonymous training capture strips active and folded hole cards',()=>{
  const hand={number:1,status:'active',street:'flop',players:[{seat:0,cards:['As','Ah']},{seat:1,cards:['Ks','Kh']}],result:null};
  assert.deepEqual(publicHand(hand).players.map(p=>p.cards),[[null,null],[null,null]]);
  hand.status='finished';hand.result={reason:'fold',evaluations:[{cards:['As','Ah']}]};
  assert.deepEqual(publicHand(hand).players[0].cards,[null,null]);assert.equal(publicHand(hand).result.evaluations,undefined);
  hand.result.reason='showdown';assert.deepEqual(publicHand(hand).players[0].cards,['As','Ah']);
});

test('private decision export contains own cards and omits opponent cards',()=>{
  const state={hero:{seat:0,cards:['As','Ah'],stack:100},opponent:{seat:1,cards:['Ks','Kh'],stack:200},board:[],history:[]};
  const result=privateTrainingObservation(state);
  assert.deepEqual(result.hero.cards,['As','Ah']);assert.equal(result.opponent.cards,undefined);
});

test('observer separates complete hands from a current decision',()=>{
  const hand={number:1,status:'active',players:[{seat:0,cards:['As','Ah']}],result:null};
  const room={id:'table-baseline',matchId:'a',settings:{},players:[{seat:0,botId:'x',name:'X'}],history:[],hand};
  assert.equal(observerRecords(room)[0].type,'public-state');
  hand.status='finished';hand.result={reason:'fold'};
  assert.equal(observerRecords(room)[0].type,'completed-hand');
});
