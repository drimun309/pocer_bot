// Independent, paired comparisons. Development results never enter the release gate.
import fs from 'node:fs';
import crypto from 'node:crypto';
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const files={handsV4:'models/v4-ranges-independent-hands.json',handsV5:'models/v5-guard-independent-hands.json',
  matchesV4:'models/v4-ranges-independent-matches.json',matchesV5:'models/v5-guard-independent-matches.json'};
const data=Object.fromEntries(Object.entries(files).map(([k,p])=>[k,read(p)]));
// Finish the single censored match on the same deals, verifying its original 1,000-hand prefix.
const extensionPath='models/v5-guard-extended-match.json',extension=read(extensionPath);
const extended=extension.results.rock.outcomes[0],rock=data.matchesV5.results.rock;
const index=rock.outcomes.findIndex(r=>r.pair===extended.pair&&r.ownSeat===extended.ownSeat),original=rock.outcomes[index];
if(!original||original.win!==null||extended.win===null||extension.seed!==data.matchesV5.seed
  ||original.hands!==1000||JSON.stringify(original.finalStacks)!==JSON.stringify(extended.checkpoint1000?.stacks)){
  throw new Error('Extended match does not reproduce the censored match prefix');
}
rock.outcomes[index]=extended;rock.censored--;extended.win===1?rock.wins++:rock.losses++;
rock.totalHands+=extended.hands-original.hands;
files.extendedMatch=extensionPath;
function summary(values,scale=1){
  const mean=values.reduce((a,b)=>a+b,0)/values.length;
  const variance=values.reduce((s,x)=>s+(x-mean)**2,0)/(values.length-1),se=Math.sqrt(variance/values.length);
  return {clusters:values.length,mean:mean*scale,se:se*scale,approximate95CI:[(mean-1.96*se)*scale,(mean+1.96*se)*scale]};
}
const hands={},matches={};
for(const opponent of ['monteCarlo','pressure','rock']){
  const a=data.handsV4.results[opponent],b=data.handsV5.results[opponent];
  if(data.handsV4.seed!==data.handsV5.seed||a.pairBb.length!==b.pairBb.length)throw new Error('Unpaired hand samples');
  hands[opponent]={v4BbPer100:a.bbPer100,v5BbPer100:b.bbPer100,
    delta:summary(b.pairBb.map((x,i)=>x-a.pairBb[i]),100),maxDecisionMs:b.maxDecisionMs};
  const before=data.matchesV4.results[opponent],after=data.matchesV5.results[opponent];
  if(data.matchesV4.seed!==data.matchesV5.seed||before.outcomes.length!==after.outcomes.length)throw new Error('Unpaired matches');
  const deltas=[];
  for(let i=0;i<before.outcomes.length;i+=2){
    const old=before.outcomes.slice(i,i+2),current=after.outcomes.slice(i,i+2);
    if([...old,...current].some(r=>r.win===null))continue;
    if(old.some((r,j)=>r.pair!==current[j].pair||r.ownSeat!==current[j].ownSeat))throw new Error('Match seat/pair mismatch');
    deltas.push((current[0].win+current[1].win-old[0].win-old[1].win)/2);
  }
  matches[opponent]={v4:{wins:before.wins,losses:before.losses,censored:before.censored},
    v5:{wins:after.wins,losses:after.losses,censored:after.censored},deltaPercentagePoints:summary(deltas,100)};
}
function balanced(rows,key){
  const items=Object.values(rows).map(r=>r[key]),mean=items.reduce((s,x)=>s+x.mean,0)/items.length;
  const se=Math.sqrt(items.reduce((s,x)=>s+x.se*x.se,0))/items.length;
  return {mean,approximate95CI:[mean-1.96*se,mean+1.96*se]};
}
const handDelta=balanced(hands,'delta'),matchDelta=balanced(matches,'deltaPercentagePoints');
const gate=handDelta.approximate95CI[0]>0&&matchDelta.approximate95CI[0]>0
  &&Object.values(matches).every(r=>r.v5.wins>=r.v4.wins&&r.v5.censored===0)
  &&Object.values(hands).every(r=>r.maxDecisionMs<1000);
const hash=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const report={schema:'v5-range-ev-private-lab-release',files,handComparisons:hands,matchComparisons:matches,
  extendedMatch:{pair:extended.pair,ownSeat:extended.ownSeat,hands:extended.hands,originalPrefixVerified:true},
  balancedHandImprovementBbPer100:handDelta,balancedMatchImprovementPercentagePoints:matchDelta,
  testCounts:{node:24},rangeEvSourceSha256:hash('range-ev-policy.mjs'),
  policy:{base:'full-game-v4 with HU preflop range book',samples:128,strengthSamples:16,scope:'guard',marginStandardErrors:1.5},
  private_lab_trial_ready:gate,gto_certified:false,trainedNewNeuralNetwork:false,
  limitations:['One-step continuation EV and heuristic opponent-family likelihoods are approximations, not equilibrium solving.',
    'Unknown live opponent grok is not one of the validation bots; improvement against grok is not yet measured.',
    '25-BB Pressure remains an unresolved weakness; full depth-specific preflop/postflop solving is still required.']};
fs.writeFileSync('models/v5-release.json',JSON.stringify(report,null,2)+'\n');
console.log(JSON.stringify(report,null,2));
