import fs from 'node:fs';
import { parseArgs } from 'node:util';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';
import { createBlueprintPlayer } from '../blueprint-runtime.mjs';
import { createRangeEvPlayer } from '../range-ev-policy.mjs';
import { Hand,RANKS,SUITS } from '../.reference/room/src/poker.js';
import { seededRandom } from '../.reference/room/bots/random.js';
import { chooseMonteCarloAction } from '../.reference/room/bots/monte-carlo.js';
import { choosePressureAction,chooseRockAction } from '../.reference/room/bots/personalities.js';
import { choosePreflop } from '../preflop-policy.mjs';
import { handFeatures,legalAction } from '../live-policy.mjs';

const {values}=parseArgs({options:{hands:{type:'string',default:'1200'},seed:{type:'string',default:'v4-frozen-comparison-20261111'},
  candidate:{type:'string',default:'v4'},samples:{type:'string',default:'128'},out:{type:'string',default:'models/v4-comparison.json'}}});
const hands=Number(values.hands);
if(!Number.isInteger(hands)||hands<12||hands%12||!['v3','v4','v4-ranges','v5-ev','teacher-short'].includes(values.candidate))throw new Error('Invalid benchmark arguments');
let worker,serial=0;const pending=new Map();
if(values.candidate==='v3'){
  worker=spawn(fileURLToPath(new URL('../.venv/Scripts/python.exe',import.meta.url)),['-u','tools/eval-v3-worker.py'],
    {cwd:new URL('../',import.meta.url),windowsHide:true,stdio:['pipe','pipe','pipe']});
  let resolveReady,rejectReady;const ready=new Promise((resolve,reject)=>{resolveReady=resolve;rejectReady=reject;});
  worker.on('error',rejectReady);worker.stderr.on('data',()=>{});
  createInterface({input:worker.stdout}).on('line',line=>{const message=JSON.parse(line);if(message.ready)resolveReady();else pending.get(message.id)?.(message);});
  process.on('exit',()=>worker.kill());await ready;
}
async function oldDecision(state,seed,random){
  if(state.street==='preflop'){
    try{return {action:choosePreflop(state,random),mode:'imported-preflop'};}
    catch{return {action:chooseMonteCarloAction(state,{samples:512,random}),mode:'monte-carlo-fallback'};}
  }
  const id=++serial;const response=new Promise(resolve=>pending.set(id,resolve));
  worker.stdin.write(JSON.stringify({id,state,seed,features:handFeatures(state.board)})+'\n');
  const answer=await response;pending.delete(id);
  return answer.error?{action:chooseMonteCarloAction(state,{samples:512,random}),mode:'monte-carlo-fallback'}:answer;
}
function summarize(points){const mean=points.reduce((a,b)=>a+b,0)/points.length;
  const variance=points.reduce((a,b)=>a+(b-mean)**2,0)/Math.max(1,points.length-1),margin=1.96*Math.sqrt(variance/points.length)*100;
  return {bbPer100:mean*100,approximate95CI:[mean*100-margin,mean*100+margin]};}
const report={schema:'paired-policy-comparison-v4',candidate:values.candidate,seed:values.seed,hands,
  method:'Fixed-stack duplicate deals and seat reversal; pairs are independent clusters. Same decks/opponent streams across candidate runs. Private observations only.',results:{}};
const started=performance.now();
try{
  for(const [opponentName,opponent] of Object.entries({monteCarlo:chooseMonteCarloAction,pressure:choosePressureAction,rock:chooseRockAction})){
    const points=[],byDepth={25:[],50:[],100:[]},modes={};let maxMs=0;
    for(let pair=0;pair<hands/6;pair++){
      const deckRandom=seededRandom(`${values.seed}/${opponentName}/deck/${pair}`),depth=[25,50,100][pair%3];
      const deck=[...RANKS].flatMap(r=>[...SUITS].map(s=>r+s));
      for(let i=51;i>0;i--){const j=Math.floor(deckRandom()*(i+1));[deck[i],deck[j]]=[deck[j],deck[i]];}
      let profit=0;
      for(const seat of [0,1]){
        const ownRandom=seededRandom(`${values.seed}/${opponentName}/own/${pair}/${seat}`);
        const otherRandom=seededRandom(`${values.seed}/${opponentName}/other/${pair}/${seat}`);
        const options={random:ownRandom,shortstack:true,preflopRanges:values.candidate==='v4-ranges',
          policy:values.candidate==='teacher-short'?'teacher':'student',samples:Number(values.samples)};
        const player=values.candidate==='v3'?null:values.candidate==='v5-ev'?await createRangeEvPlayer(options):await createBlueprintPlayer(options);
        const hand=new Hand({stack:depth*100,deck,button:0});let steps=0;
        while(hand.status!=='finished'){
          if(++steps>300)throw new Error('Nonterminating hand');
          if(hand.status==='runout'){hand.advanceRunout();continue;}
          const state=hand.observation(hand.actor);let action;
          if(hand.actor===seat){const tick=performance.now();
            const result=player?await player.decide(state,`${opponentName}/${pair}/${seat}`):await oldDecision(state,`${values.seed}/${opponentName}/${pair}/${seat}/${steps}`,ownRandom);
            action=result.action;modes[result.mode]=(modes[result.mode]??0)+1;maxMs=Math.max(maxMs,performance.now()-tick);
          }else action=opponent(state,{samples:128,random:otherRandom});
          if(!legalAction(action,state.legal))throw new Error('Illegal action in benchmark');
          hand.act(hand.actor,action);hand.assertInvariant();
        }
        profit+=hand.result.deltas[seat]/100;
      }
      points.push(profit/2);byDepth[depth].push(profit/2);
      if(pair%50===49)console.log(`${values.candidate} ${opponentName}: ${(pair+1)*2}/${hands/3} hands`);
    }
    report.results[opponentName]={hands:hands/3,...summarize(points),depths:Object.fromEntries(Object.entries(byDepth).map(([d,p])=>[d,summarize(p)])),modes,maxDecisionMs:maxMs,pairBb:points};
    console.log(JSON.stringify({candidate:values.candidate,opponent:opponentName,...summarize(points)}));
  }
}finally{worker?.kill();}
report.elapsedSeconds=(performance.now()-started)/1000;
fs.writeFileSync(values.out,JSON.stringify(report,null,2)+'\n');
