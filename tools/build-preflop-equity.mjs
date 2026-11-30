// Chance model for a small, independently solved HU push/fold game.
import fs from 'node:fs';
import { performance } from 'node:perf_hooks';
import { scoreSeven } from '../.reference/room/bots/evaluator.js';
import { seededRandom } from '../.reference/room/bots/random.js';
const policy=JSON.parse(fs.readFileSync('data/preflop/policy.json','utf8'));
const ranks='23456789TJQKA';
const byClass=new Map(policy.classes.map(name=>[name,[]]));
function name(a,b){const ra=a>>2,rb=b>>2,high=Math.max(ra,rb),low=Math.min(ra,rb);
  return ranks[high]+ranks[low]+(high===low?'':(a&3)===(b&3)?'s':'o');}
for(let a=0;a<52;a++)for(let b=a+1;b<52;b++)byClass.get(name(a,b)).push([a,b]);
const training=Array.from({length:169},()=>Array(169).fill(0.5));
const validation=training.map(row=>[...row]);const started=performance.now();
for(let i=0;i<169;i++){
  const own=byClass.get(policy.classes[i])[0];
  for(let j=i+1;j<169;j++){
    const opponents=byClass.get(policy.classes[j]).filter(h=>!h.some(c=>own.includes(c)));
    const rng=seededRandom(`shortstack-equity-20261110/${i}/${j}`);
    let train=0,check=0;
    for(let sample=0;sample<640;sample++){
      const other=opponents[Math.floor(rng()*opponents.length)];
      const pool=Array.from({length:52},(_,c)=>c).filter(c=>!own.includes(c)&&!other.includes(c));
      for(let k=0;k<5;k++){const pick=k+Math.floor(rng()*(pool.length-k));[pool[k],pool[pick]]=[pool[pick],pool[k]];}
      const board=pool.slice(0,5),a=scoreSeven([...own,...board]),b=scoreSeven([...other,...board]);
      const point=a===b?0.5:a>b?1:0;
      if(sample<512)train+=point;else check+=point;
    }
    training[i][j]=train/512;training[j][i]=1-training[i][j];
    validation[i][j]=check/128;validation[j][i]=1-validation[i][j];
  }
  if(i%26===0)console.log(`Equity classes ${i+1}/169`);
}
const out='data/gto/shortstack-equity.json';
fs.writeFileSync(out,JSON.stringify({schema:'hu-class-equity-v1',classes:policy.classes,training,validation,
  samplesPerClassPair:512,independentValidationSamples:128,seed:'shortstack-equity-20261110',
  elapsedSeconds:(performance.now()-started)/1000,meaning:'Sampled chance payoffs, not an exact full-game GTO solution'}));
console.log(`Saved ${out}`);
