import test from 'node:test';
import assert from 'node:assert/strict';
import {deckFor,summarize} from '../tools/duel-v5-v6.mjs';

test('duplicate decks are complete, reproducible and independent across pairs/hands',()=>{
  const deck=deckFor('test',7,1);assert.equal(new Set(deck).size,52);
  assert.deepEqual(deck,deckFor('test',7,1));assert.notDeepEqual(deck,deckFor('test',8,1));
  assert.notDeepEqual(deck,deckFor('test',7,2));
});
test('duel statistics cluster reversed seats and never count censored matches as wins',()=>{
  const game=(v6Seat,v6Win)=>({v6Seat,v6Win,hands:10,stacks:v6Win===null?[10000,10000]:v6Win?[v6Seat?0:20000,v6Seat?20000:0]:[v6Seat?20000:0,v6Seat?0:20000]});
  const paired=Array.from({length:20},(_,pair)=>({pair,games:[game(0,true),game(1,false)]}));
  let report=summarize(paired,40);
  assert.equal(report.v6WinRate,.5);assert.deepEqual(report.pairedWinRate95CI,[.5,.5]);assert.equal(report.v6NetChips,0);
  assert.equal(report.v6AdvantageDemonstrated,false);
  report=summarize([...paired,{pair:20,games:[game(0,null),game(1,null)]}],42);
  assert.equal(report.censored,2);assert.equal(report.v6Wins,20);assert.equal(report.matchesFinished,40);
  assert.equal(report.allMatchesFinished,false);assert.equal(report.v6AdvantageDemonstrated,false);
});
