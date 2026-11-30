// Elimination matches with carried stacks; distinct from the fixed-stack hand benchmark.
import fs from 'node:fs';
import { parseArgs } from 'node:util';
import { performance } from 'node:perf_hooks';
import { createBlueprintPlayer } from '../blueprint-runtime.mjs';
import { createRangeEvPlayer } from '../range-ev-policy.mjs';
import { Hand,RANKS,SUITS } from '../.reference/room/src/poker.js';
import { seededRandom } from '../.reference/room/bots/random.js';
import { chooseMonteCarloAction } from '../.reference/room/bots/monte-carlo.js';
import { choosePressureAction,chooseRockAction } from '../.reference/room/bots/personalities.js';

const {values}=parseArgs({options:{matches:{type:'string',default:'60'},seed:{type:'string',default:'v5-elimination-baseline-20261113'},
  candidate:{type:'string',default:'v4'},samples:{type:'string',default:'128'},
  opponent:{type:'string'},pair:{type:'string'},seat:{type:'string'},
  'max-hands':{type:'string',default:'1000'},out:{type:'string',default:'models/v4-elimination-baseline.json'}}});
const matches=Number(values.matches),maxHands=Number(values['max-hands']);
if(!Number.isInteger(matches)||matches<6||matches%6||!Number.isInteger(maxHands)||maxHands<1
  ||!['v4','v4-ranges','v5-ev'].includes(values.candidate))throw new Error('Invalid match benchmark arguments');
const report={schema:'hu-elimination-benchmark-v5',policy:values.candidate,matches,seed:values.seed,maxHands,
  method:'Paired matches with seat reversal; stacks carry between hands; deterministic per-hand duplicate decks. Unfinished matches are censored, never counted as wins.',results:{}};
const started=performance.now();
for(const [name,opponent] of Object.entries({monteCarlo:chooseMonteCarloAction,pressure:choosePressureAction,rock:chooseRockAction})){
  if(values.opponent&&name!==values.opponent)continue;
  const outcomes=[],modes={},depths={};let wins=0,losses=0,censored=0,totalHands=0;
  for(let pair=0;pair<matches/6;pair++)for(const ownSeat of [0,1]){
    if(values.pair!==undefined&&pair!==Number(values.pair)||values.seat!==undefined&&ownSeat!==Number(values.seat))continue;
    const options={policy:'student',shortstack:true,preflopRanges:values.candidate==='v4-ranges',
      samples:Number(values.samples),random:seededRandom(`${values.seed}/${name}/${pair}/${ownSeat}/own`)};
    const own=values.candidate==='v5-ev'?await createRangeEvPlayer(options):await createBlueprintPlayer(options);
    const random=seededRandom(`${values.seed}/${name}/${pair}/${ownSeat}/opponent`);
    let balances=[10000,10000],hands=0,checkpoint;
    while(balances.every(stack=>stack>0)&&hands<maxHands){
      hands++;const rng=seededRandom(`${values.seed}/${name}/${pair}/deck/${hands}`);
      const deck=[...RANKS].flatMap(r=>[...SUITS].map(s=>r+s));
      for(let i=51;i>0;i--){const j=Math.floor(rng()*(i+1));[deck[i],deck[j]]=[deck[j],deck[i]];}
      const hand=new Hand({number:hands,stacks:balances,button:(hands-1)%2,deck});let steps=0;
      while(hand.status!=='finished'){
        if(++steps>300)throw new Error('Hand did not terminate');
        if(hand.status==='runout'){hand.advanceRunout();continue;}
        const state=hand.observation(hand.actor);let action;
        if(hand.actor===ownSeat){
          const result=await own.decide(state,`${values.seed}/${name}/${pair}/${ownSeat}`);action=result.action;
          modes[result.mode]=(modes[result.mode]??0)+1;
          const d=Math.min(...balances)/100,key=d<=10?'0-10':d<=25?'10-25':d<=50?'25-50':d<=80?'50-80':'80+';
          depths[key]=(depths[key]??0)+1;
        }else action=opponent(state,{samples:128,random});
        hand.act(hand.actor,action);hand.assertInvariant();
      }
      balances=hand.players.map(p=>p.stack);if(balances[0]+balances[1]!==20000)throw new Error('Lost chips');
      if(hands===1000)checkpoint={stacks:[...balances],modes:{...modes},depths:{...depths}};
    }
    const winner=balances.includes(0)?balances[ownSeat]>0?1:0:null;
    if(winner===1)wins++;else if(winner===0)losses++;else censored++;
    totalHands+=hands;outcomes.push({pair,ownSeat,hands,win:winner,finalStacks:balances,...(checkpoint?{checkpoint1000:checkpoint}:{})});
  }
  report.results[name]={wins,losses,censored,totalHands,modes,depths,outcomes};
  console.log(JSON.stringify({opponent:name,wins,losses,censored,totalHands}));
}
report.elapsedSeconds=(performance.now()-started)/1000;
fs.writeFileSync(values.out,JSON.stringify(report,null,2)+'\n');
