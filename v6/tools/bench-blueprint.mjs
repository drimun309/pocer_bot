// Frozen duplicate deals: each policy plays both seats on the same shuffled deck.
import fs from 'node:fs';
import { parseArgs } from 'node:util';
import { performance } from 'node:perf_hooks';
import { createBlueprintPlayer } from '../blueprint-runtime.mjs';
import { Hand,RANKS,SUITS } from '../.reference/room/src/poker.js';
import { chooseMonteCarloAction } from '../.reference/room/bots/monte-carlo.js';
import { choosePressureAction,chooseRockAction } from '../.reference/room/bots/personalities.js';
import { seededRandom } from '../.reference/room/bots/random.js';

const {values}=parseArgs({options:{hands:{type:'string',default:'600'},seed:{type:'string',default:'v4-development-20261110'},out:{type:'string',default:'models/blueprint-teacher-benchmark.json'}}});
const total=Number(values.hands);
if(!Number.isInteger(total)||total<12||total%12)throw new Error('Hands must be a positive multiple of 12');
const report={schema:'duplicate-poker-benchmark-v4',seed:values.seed,hands:total,method:'Fixed-stack paired duplicate deals with seat reversal. Every policy sees only its own observation. Development benchmark, not a Nash certificate.',results:{}};
const opponents={monteCarlo:chooseMonteCarloAction,pressure:choosePressureAction,rock:chooseRockAction};
const started=performance.now();
for(const [name,opponent] of Object.entries(opponents)){
  const pairs=[],byDepth={25:[],50:[],100:[]},coverage={answered:0,fallbacks:0};let maxMs=0;
  const nPairs=total/6;
  for(let pair=0;pair<nPairs;pair++){
    const rng=seededRandom(`${values.seed}/${name}/deck/${pair}`),depth=[25,50,100][pair%3];
    const deck=[...RANKS].flatMap(r=>[...SUITS].map(s=>r+s));
    for(let i=51;i>0;i--){const j=Math.floor(rng()*(i+1));[deck[i],deck[j]]=[deck[j],deck[i]];}
    let profit=0;
    for(const seat of [0,1]){
      const own=await createBlueprintPlayer({random:seededRandom(`${values.seed}/${name}/own/${pair}/${seat}`)});
      const otherRandom=seededRandom(`${values.seed}/${name}/other/${pair}/${seat}`);
      const hand=new Hand({stack:depth*100,deck,button:0});let steps=0;
      while(hand.status!=='finished'){
        if(++steps>300)throw new Error('Hand did not terminate');
        if(hand.status==='runout'){hand.advanceRunout();continue;}
        const state=hand.observation(hand.actor);let action;
        if(hand.actor===seat){const tick=performance.now();action=(await own.decide(state,`${pair}/${seat}`)).action;maxMs=Math.max(maxMs,performance.now()-tick);}
        else action=opponent(state,{samples:128,random:otherRandom});
        hand.act(hand.actor,action);hand.assertInvariant();
      }
      profit+=hand.result.deltas[seat]/100;coverage.answered+=own.stats.answered;coverage.fallbacks+=own.stats.fallbacks;
    }
    pairs.push(profit/2);
    byDepth[depth].push(profit/2);
  }
  const mean=pairs.reduce((a,b)=>a+b,0)/pairs.length;
  const variance=pairs.reduce((a,b)=>a+(b-mean)**2,0)/Math.max(1,pairs.length-1);
  const margin=1.96*Math.sqrt(variance/pairs.length)*100;
  report.results[name]={hands:nPairs*2,bbPer100:mean*100,approximate95CI:[mean*100-margin,mean*100+margin],
    depthBbPer100:Object.fromEntries(Object.entries(byDepth).map(([depth,points])=>[depth,points.reduce((a,b)=>a+b,0)/points.length*100])),coverage,maxDecisionMs:maxMs};
  console.log(JSON.stringify({opponent:name,...report.results[name]}));
}
report.elapsedSeconds=(performance.now()-started)/1000;
fs.writeFileSync(values.out,JSON.stringify(report,null,2)+'\n');
