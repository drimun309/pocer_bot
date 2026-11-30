// Experimental one-step range EV, not a GTO solver. Candidate is gated by independent matches.
import fs from 'node:fs';
import crypto from 'node:crypto';
import { createBlueprintPlayer } from './blueprint-runtime.mjs';
import { estimateEquity } from './.reference/room/bots/monte-carlo.js';
import { cardId, scoreSeven } from './.reference/room/bots/evaluator.js';
import { seededRandom } from './.reference/room/bots/random.js';
import { handClass } from './preflop-policy.mjs';
import { legalAction } from './live-policy.mjs';

const sigmoid=x=>1/(1+Math.exp(-x));
const deck=[...'23456789TJQKA'].flatMap(r=>[...'cdhs'].map(s=>r+s));
const chanceBytes=fs.readFileSync(new URL('./data/gto/shortstack-equity.json',import.meta.url));
const chanceHash=crypto.createHash('sha256').update(chanceBytes).digest('hex');
const shortstack=JSON.parse(fs.readFileSync(new URL('./models/shortstack-v4.json',import.meta.url),'utf8'));
const preflop=JSON.parse(chanceBytes);
if(chanceHash!==shortstack.equity_sha256||JSON.stringify(preflop.classes)!==JSON.stringify(shortstack.classes)
  ||preflop.training.length!==169||preflop.training.some(row=>row.length!==169||row.some(q=>!Number.isFinite(q)||q<0||q>1)))
  throw new Error('Range-EV chance-model provenance mismatch');
const multiplicity=name=>name.length===2?6:name.endsWith('s')?4:12;
const strengthByClass=new Map(preflop.classes.map((name,i)=>[name,
  preflop.training[i].reduce((sum,q,j)=>sum+q*multiplicity(preflop.classes[j]),0)/1326]));

function lineEvidence(state){
  const starting=[null,null];
  for(const p of [state.hero,state.opponent])starting[p.seat]=p.stack+p.total;
  const total=[0,0],contribution=[0,0],records=[];let street='preflop',pot=0;
  for(const event of state.history){
    if(event.street!==street){street=event.street;contribution.fill(0);}
    if(!['blind','call','raise','fold','check'].includes(event.kind))continue;
    const seat=event.seat,paid=event.kind==='raise'?event.amount-contribution[seat]:event.kind==='blind'||event.kind==='call'?event.amount:0;
    const due=Math.max(...contribution)-contribution[seat],remaining=starting[seat]-total[seat];
    if(seat===state.opponent.seat&&event.kind!=='blind')records.push({street,kind:event.kind,
      price:due/Math.max(1,pot+due),pressure:due/Math.max(1,remaining),call:due,bigBlind:state.bigBlind,
      cheap:due<=Math.max(state.bigBlind*2,pot*0.2),canRaise:remaining>due&&starting[1-seat]-total[1-seat]>0});
    contribution[seat]+=paid;total[seat]+=paid;pot=event.pot;
  }
  return records;
}

// Surrogate opponent families, not the unknown live opponent's source code.
function response(q,c,style){
  const gt=t=>sigmoid((q-t)/0.05),free=c.call===0;
  let raise=0,call;
  if(style===0){
    raise=gt(0.8);call=gt(Math.max(0.57,c.price+0.2+(c.pressure>0.25?0.08:0)));
  }else if(style===1){
    const value=gt(0.64),light=c.cheap?0.65*gt(0.44):0;
    raise=value+(1-value)*(light+(1-light)*(free?0.16:0));
    call=gt(c.price+0.06+(c.pressure>0.4?0.1:0));
  }else if(style===2){
    const threshold=c.call>5*c.bigBlind?0.79:c.street==='preflop'?0.66:0.72;
    raise=gt(threshold);call=gt(c.price+(c.street==='preflop'?0.065:0.045)+Math.min(0.14,c.pressure*0.28));
  }else{
    raise=0.3*gt(0.85);call=gt(c.price);
  }
  if(!c.canRaise)raise=0;
  return {raise,call:free?0:(1-raise)*call,check:free?1-raise:0,fold:free?0:(1-raise)*(1-call)};
}

export function rangeActionValues(state,actions,{samples=256,strengthSamples=16,random=Math.random}={}){
  if(!Number.isInteger(samples)||samples<32||samples>4096)throw new RangeError('Invalid EV sample count');
  if(actions.some(a=>!legalAction(a,state.legal)))throw new RangeError('Illegal EV candidate action');
  const known=new Set([...state.hero.cards,...state.board]);
  const available=deck.filter(c=>!known.has(c)),own=state.hero.cards.map(cardId),board=state.board.map(cardId);
  const evidence=lineEvidence(state),streets={preflop:0,flop:3,turn:4,river:5};
  const sums=actions.map(()=>({sum:0,sq:0}));let mass=0,massSquared=0,equityMass=0,foldMass=actions.map(()=>0);
  const cached=new Map();
  function strength(hole,n){
    const key=hole.join('')+'/'+n;if(cached.has(key))return cached.get(key);
    const q=n===0?strengthByClass.get(handClass(hole)):
      estimateEquity({hero:{cards:hole},board:state.board.slice(0,n)},{samples:strengthSamples,random}).equity;
    cached.set(key,q);return q;
  }
  for(let sample=0;sample<samples;sample++){
    const pool=[...available];const need=2+5-board.length;
    for(let j=0;j<need;j++){const k=j+Math.floor(random()*(pool.length-j));[pool[j],pool[k]]=[pool[k],pool[j]];}
    const hole=pool.slice(0,2),runout=[...board,...pool.slice(2,need).map(cardId)];
    const a=scoreSeven([...own,...runout]),b=scoreSeven([...hole.map(cardId),...runout]),win=a===b?0.5:a>b?1:0;
    const styleWeights=[0,1,2,3].map(style=>{
      let w=0.25;for(const event of evidence)w*=Math.max(0.01,response(strength(hole,streets[event.street]),event,style)[event.kind]);
      return w;
    });
    const modelWeight=styleWeights.reduce((a,b)=>a+b,0),weight=0.01+0.99*modelWeight;
    const q=strength(hole,board.length);mass+=weight;massSquared+=weight*weight;equityMass+=weight*win;
    actions.forEach((action,i)=>{
      let value=0;
      if(action.kind==='check')value=win*state.pot;
      else if(action.kind==='call')value=win*(state.pot+state.legal.call)-state.legal.call;
      else if(action.kind==='raise_to'){
        const otherPays=Math.min(state.opponent.stack,Math.max(0,action.amount-state.opponent.contribution));
        const paid=Math.min(action.amount-state.hero.contribution,
          state.opponent.contribution+otherPays-state.hero.contribution);
        const responsePrice=otherPays/Math.max(1,state.pot+paid+otherPays);
        const responsePressure=otherPays/Math.max(1,state.opponent.stack);
        const context={street:state.street,price:responsePrice,pressure:responsePressure,call:otherPays,bigBlind:state.bigBlind,
          cheap:otherPays<=Math.max(2*state.bigBlind,(state.pot+paid)*0.2),
          canRaise:state.opponent.stack>otherPays&&state.hero.stack>paid};
        const calls=styleWeights.reduce((sum,w,style)=>sum+w*(1-response(q,context,style).fold),0)/Math.max(1e-30,modelWeight);
        value=(1-calls)*state.pot+calls*(win*(state.pot+paid+otherPays)-paid);
        foldMass[i]+=weight*(1-calls);
      }
      sums[i].sum+=weight*value;sums[i].sq+=weight*value*value;
    });
  }
  const effectiveSamples=mass*mass/massSquared;
  return {equity:equityMass/mass,effectiveSamples,values:actions.map((action,i)=>{
    const ev=sums[i].sum/mass,variance=Math.max(0,sums[i].sq/mass-ev*ev);
    return {action,ev,stderr:Math.sqrt(variance/effectiveSamples),foldProbability:foldMass[i]/mass};
  })};
}

export async function createRangeEvPlayer({random=Math.random,samples=128,strengthSamples=16,scope='guard',basePlayer=null}={}){
  if(!['guard','all','postflop'].includes(scope)||!Number.isInteger(samples)||samples<32||samples>4096
    ||!Number.isInteger(strengthSamples)||strengthSamples<16||strengthSamples>4096)throw new RangeError('Invalid range-EV settings');
  const base=basePlayer??await createBlueprintPlayer({random,policy:'student',shortstack:true,preflopRanges:true});
  const stats={decisions:0,changes:0};
  return {stats,identity:{...base.identity,model:'range-ev-v5',samples,strengthSamples,scope,equity_sha256:chanceHash,
    range_ev_source_sha256:crypto.createHash('sha256').update(fs.readFileSync(new URL(import.meta.url))).digest('hex')},async decide(state,matchKey='offline'){
    const original=await base.decide(state,matchKey);stats.decisions++;
    if(scope==='postflop'&&state.street==='preflop')return original;
    const actions=[];
    const add=a=>{if(legalAction(a,state.legal)&&!actions.some(b=>b.kind===a.kind&&b.amount===a.amount))actions.push(a);};
    add({kind:state.legal.check?'check':'fold'});if(state.legal.call)add({kind:'call'});
    for(const o of original.blueprintOptions??[])add(o.action==='raise'||o.action==='allin'?{kind:'raise_to',amount:o.toAmount}:{kind:o.action});
    add(original.action);
    if(state.legal.raiseTo){
      const call=state.legal.call??0;
      for(const fraction of [0.5,1])add({kind:'raise_to',amount:Math.min(state.legal.raiseTo.max,Math.max(state.legal.raiseTo.min,
        state.hero.contribution+call+Math.round((state.pot+call)*fraction)))});
    }
    const rng=seededRandom(`${matchKey}/${state.hand}/${state.history.length}/range-ev`);
    const analysis=rangeActionValues(state,actions,{samples,strengthSamples,random:rng});
    const same=(a,b)=>a.kind===b.kind&&a.amount===b.amount;
    const prior=analysis.values.find(v=>same(v.action,original.action));
    const candidates=scope==='guard'?analysis.values.filter(v=>v.action.kind!=='raise_to'):analysis.values;
    const best=candidates.reduce((a,b)=>b.ev>a.ev?b:a);
    const margin=1.5*Math.max(prior.stderr,best.stderr);
    const chosen=best.ev>prior.ev+margin&&(scope!=='guard'||prior.ev < -1.5*prior.stderr)?best:prior;
    const changed=!same(chosen.action,original.action);if(changed)stats.changes++;
    return {...original,action:chosen.action,mode:changed?'range-ev-v5':original.mode,
      evGuard:{changed,equity:analysis.equity,evBb:chosen.ev/state.bigBlind,priorEvBb:prior.ev/state.bigBlind,
        effectiveSamples:analysis.effectiveSamples,assumption:'one-step showdown continuation with heuristic opponent likelihoods'}};
  }};
}
