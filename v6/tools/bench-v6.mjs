// Paired fixed-stack hands and complete carried-stack matches against the frozen V5 and three bots.
import fs from 'node:fs';
import path from 'node:path';
import {parseArgs} from 'node:util';
import {performance} from 'node:perf_hooks';
import {createV6Player} from '../v6-player.mjs';
import {createRangeEvPlayer} from '../../versions/v5-frozen-20261108/range-ev-policy.mjs';
import {Hand,RANKS,SUITS} from '../../versions/v5-frozen-20261108/.reference/room/src/poker.js';
import {seededRandom} from '../../versions/v5-frozen-20261108/.reference/room/bots/random.js';
import {chooseMonteCarloAction} from '../../versions/v5-frozen-20261108/.reference/room/bots/monte-carlo.js';
import {choosePressureAction,chooseRockAction} from '../../versions/v5-frozen-20261108/.reference/room/bots/personalities.js';
import {legalAction} from '../../versions/v5-frozen-20261108/live-policy.mjs';

const {values}=parseArgs({options:{checkpoint:{type:'string'},hands:{type:'string',default:'1200'},
  matches:{type:'string',default:'0'},depths:{type:'string',default:'20,40'},alpha:{type:'string',default:'1'},
  raw:{type:'boolean',default:false},
  seed:{type:'string',default:'v6-development-20261108'},out:{type:'string',default:'models/v6-development.json'},
  'max-hands':{type:'string',default:'2000'}}});
const hands=Number(values.hands),matches=Number(values.matches),depths=values.depths.split(',').map(Number),maxHands=Number(values['max-hands']);
if(!values.checkpoint||hands<0||hands%8||matches<0||matches%8||!Number.isInteger(maxHands)||maxHands<1
  ||depths.some(d=>!Number.isInteger(d)||d<1||d>100))throw new Error('Invalid paired benchmark arguments');
let ownRandom,opponentRandom;
const old=await createRangeEvPlayer({random:()=>ownRandom(),samples:128,strengthSamples:16});
// Agents memoize betting histories. Separate instances prevent cross-policy history contamination.
const frozenOpponents={
  v5:await createRangeEvPlayer({random:()=>opponentRandom(),samples:128,strengthSamples:16}),
  v6:await createRangeEvPlayer({random:()=>opponentRandom(),samples:128,strengthSamples:16})};
const candidate=await createV6Player({checkpoint:path.resolve(values.checkpoint),alpha:Number(values.alpha),evGuard:!values.raw,random:()=>ownRandom()});
const report={schema:'v6-vs-frozen-v5',seed:values.seed,depths,hands,matches,maxHands,alpha:Number(values.alpha),
  opponentInstancesIsolated:true,
  candidate:candidate.identity,method:'Same per-hand decks, seat reversal, paired differences; only normal private observations.',fixed:{},elimination:{}};
const started=performance.now();
const originalMathRandom=Math.random;
const deckFor=key=>{const rng=seededRandom(key),deck=[...RANKS].flatMap(r=>[...SUITS].map(s=>r+s));
  for(let i=51;i>0;i--){const j=Math.floor(rng()*(i+1));[deck[i],deck[j]]=[deck[j],deck[i]];}return deck;};
const summarize=xs=>{const mean=xs.reduce((s,x)=>s+x,0)/xs.length;
  const se=Math.sqrt(xs.reduce((s,x)=>s+(x-mean)**2,0)/Math.max(1,xs.length-1)/xs.length);
  return {clusters:xs.length,mean,approximate95CI:[mean-1.96*se,mean+1.96*se]};};
try{
  for(const [name,opponent] of Object.entries({v5:null,monteCarlo:chooseMonteCarloAction,pressure:choosePressureAction,rock:chooseRockAction})){
    const modes={v5:{},v6:{}},decisionMs={v5:0,v6:0};
    async function play(variant,hand,ownSeat,key){
      let steps=0;
      while(hand.status!=='finished'){
        if(++steps>500)throw new Error('Nonterminating hand');
        if(hand.status==='runout'){hand.advanceRunout();continue;}
        const state=hand.observation(hand.actor);let action;
        // The frozen V5's rare MC fallback uses Math.random; seed it without editing the snapshot.
        Math.random=hand.actor===ownSeat?()=>ownRandom():()=>opponentRandom();
        if(hand.actor===ownSeat){
          const tick=performance.now(),result=await(variant==='v6'?candidate:old).decide(state,key);
          decisionMs[variant]=Math.max(decisionMs[variant],performance.now()-tick);
          modes[variant][result.mode]=(modes[variant][result.mode]??0)+1;action=result.action;
        }else action=opponent?opponent(state,{samples:128,random:()=>opponentRandom()}):(await frozenOpponents[variant].decide(state,key+'/other')).action;
        if(!legalAction(action,state.legal))throw new Error('Illegal benchmark action');
        hand.act(hand.actor,action);hand.assertInvariant();
      }
      return hand.players.map(p=>p.stack);
    }
    if(hands){
      const results={v5:[],v6:[]},byDepth={};
      for(let pair=0;pair<hands/8;pair++){
        const depth=depths[pair%depths.length],profit={v5:0,v6:0};
        for(const ownSeat of [0,1])for(const variant of ['v5','v6']){
          const key=`${values.seed}/fixed/${name}/${pair}/${ownSeat}`;
          ownRandom=seededRandom(key+'/own');opponentRandom=seededRandom(key+'/other');
          const hand=new Hand({stack:depth*100,deck:deckFor(`${values.seed}/fixed/${name}/${pair}/deck`)});
          await play(variant,hand,ownSeat,key);profit[variant]+=hand.result.deltas[ownSeat]/100/2;
        }
        results.v5.push(profit.v5);results.v6.push(profit.v6);
        (byDepth[depth]??=[]).push((profit.v6-profit.v5)*100);
        if(pair%50===49)console.log(JSON.stringify({opponent:name,pairedHands:(pair+1)*2,total:hands/4}));
      }
      report.fixed[name]={v5:summarize(results.v5.map(x=>x*100)),v6:summarize(results.v6.map(x=>x*100)),
        improvementBbPer100:summarize(results.v6.map((x,i)=>(x-results.v5[i])*100)),
        depthImprovements:Object.fromEntries(Object.entries(byDepth).map(([d,x])=>[d,summarize(x)])),modes,decisionMs,pairBb:results};
      console.log(JSON.stringify({opponent:name,fixed:report.fixed[name].improvementBbPer100}));
    }
    if(matches){
      const outcomes={v5:[],v6:[]};
      for(let pair=0;pair<matches/8;pair++)for(const ownSeat of [0,1])for(const variant of ['v5','v6']){
        const key=`${values.seed}/match/${name}/${pair}/${ownSeat}`;
        ownRandom=seededRandom(key+'/own');opponentRandom=seededRandom(key+'/other');
        let stacks=[10000,10000],count=0;
        while(stacks.every(x=>x>0)&&count<maxHands){
          count++;const hand=new Hand({number:count,stacks,button:(count-1)%2,
            deck:deckFor(`${values.seed}/match/${name}/${pair}/deck/${count}`)});
          stacks=await play(variant,hand,ownSeat,key);
        }
        outcomes[variant].push({pair,ownSeat,hands:count,win:stacks.includes(0)?stacks[ownSeat]>0?1:0:null,stacks});
      }
      const summary={};
      for(const variant of ['v5','v6'])summary[variant]={wins:outcomes[variant].filter(r=>r.win===1).length,
        losses:outcomes[variant].filter(r=>r.win===0).length,censored:outcomes[variant].filter(r=>r.win===null).length};
      report.elimination[name]={...summary,outcomes,modes,decisionMs};
      console.log(JSON.stringify({opponent:name,matches:summary}));
    }
    report.elapsedSeconds=(performance.now()-started)/1000;
    fs.writeFileSync(values.out,JSON.stringify(report,null,2)+'\n');
  }
}finally{Math.random=originalMathRandom;candidate.close();}
