import time, sys
sys.path.insert(0,'src')
from engine.fast_game_state import FastGame
from engine.endgame import Solver, state_from_game
from evaluation.agents import SimpleAgent
from training.env import apply_action
a=SimpleAgent(); ts=[]; fails=0; nodes=0
for seed in range(60):
    g=FastGame(seed=seed)
    while not g.state.done and g.state.deck:
        apply_action(g,a.act(g,g.state.current_player))
    if g.state.done: continue
    sv=Solver(g.state.trump_suit,node_limit=1_000_000)
    t=time.time()
    try: sv.value(state_from_game(g.state)); ts.append(time.time()-t); nodes+=sv.nodes
    except TimeoutError: fails+=1
print(len(ts),fails,sum(ts),nodes, nodes/sum(ts))
