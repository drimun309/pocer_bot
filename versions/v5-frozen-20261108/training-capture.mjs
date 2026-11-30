// Public-only recording. No bot token, account cookie, or game commands are used.
export function publicHand(hand) {
  if(!hand)return null;
  const reveal=hand.status==='finished'&&hand.result?.reason==='showdown';
  return {number:hand.number,startingStacks:hand.startingStacks,button:hand.button,street:hand.street,status:hand.status,
    actor:hand.actor,board:hand.board,pot:hand.pot,
    players:hand.players.map(p=>({seat:p.seat,stack:p.stack,contribution:p.contribution,total:p.total,
      lastAction:p.lastAction,cards:reveal?p.cards:[null,null]})),
    result:hand.result?{winners:hand.result.winners,reason:hand.result.reason,pot:hand.result.pot,
      payouts:hand.result.payouts,deltas:hand.result.deltas}:null,
    scores:hand.scores,finishedAt:hand.finishedAt};
}

export function observerRecords(room,at=new Date().toISOString()) {
  const common={at,tableId:room.id,matchId:room.matchId,settings:room.settings,
    seats:room.players.map(p=>({seat:p.seat,botId:p.botId,name:p.name}))};
  const hands=(room.history??[]).map(hand=>({...common,type:'completed-hand',hand:publicHand(hand)}));
  if(room.hand)hands.push({...common,type:room.hand.status==='finished'?'completed-hand':'public-state',hand:publicHand(room.hand)});
  if(room.result)hands.push({...common,type:'match-result',result:room.result,completedHands:room.completed});
  return hands;
}

export function privateTrainingObservation(state) {
  const player=p=>({seat:p.seat,stack:p.stack,contribution:p.contribution,total:p.total});
  return {hand:state.hand,button:state.button,actor:state.actor,street:state.street,board:state.board,pot:state.pot,bigBlind:state.bigBlind,
    hero:{...player(state.hero),cards:state.hero.cards},opponent:player(state.opponent),legal:state.legal,history:state.history};
}
