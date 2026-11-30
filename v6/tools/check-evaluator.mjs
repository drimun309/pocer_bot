import fs from 'node:fs';
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {scoreSeven,cardId} from '../.reference/room/bots/evaluator.js';
import {seededRandom} from '../.reference/room/bots/random.js';
const random=seededRandom('v6-evaluator-parity-20261108'),cases=[];
for(const n of [5,6,7])for(let i=0;i<10000;i++){
  const deck=Array.from({length:52},(_,i)=>i);
  for(let k=0;k<n;k++){const j=k+Math.floor(random()*(52-k));[deck[k],deck[j]]=[deck[j],deck[k]];}
  cases.push(deck.slice(0,n));
}
for(const cards of [['Ac','Kc','Qc','Jc','Tc','2d','3h'],['As','Ad','Ah','Ks','Kd','Kh','2c'],
  ['Ac','2c','3c','4c','5c','Kh','Kd'],['8c','8s','Ac','Ad','Kc','3d','Jc']])cases.push(cards.map(cardId));
const child=spawn(fileURLToPath(new URL('../.venv/Scripts/python.exe',import.meta.url)),
  [fileURLToPath(new URL('../room_game.py',import.meta.url))],{cwd:new URL('../',import.meta.url),windowsHide:true,stdio:['pipe','pipe','pipe']});
let stdout='',stderr='';child.stdout.on('data',data=>{stdout+=data;});child.stderr.on('data',data=>{stderr+=data;});
child.stdin.end(JSON.stringify({scores:cases})+'\n');
const code=await new Promise((resolve,reject)=>{child.on('error',reject);child.on('exit',resolve);});
if(code)throw new Error(stderr);
const result=JSON.parse(stdout).scores;
cases.forEach((cards,i)=>assert.equal(result[i],scoreSeven(cards),JSON.stringify(cards)));
const report={schema:'v6-evaluator-parity',cases:cases.length,cardCounts:[5,6,7],all_scores_identical:true};
fs.writeFileSync(new URL('../models/v6-evaluator-parity.json',import.meta.url),JSON.stringify(report,null,2)+'\n');
console.log(JSON.stringify(report));
