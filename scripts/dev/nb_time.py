import sys, time
sys.path.insert(0, 'src')
from engine.fast_game_state import FastGame
from engine.endgame import Solver, state_from_game
from engine.endgame_nb import FastSolver
from evaluation.agents import SimpleAgent
from training.env import apply_action
a = SimpleAgent()
pos = []
for seed in range(200):
    g = FastGame(seed=seed)
    while not g.state.done and g.state.deck:
        apply_action(g, a.act(g, g.state.current_player))
    if not g.state.done:
        pos.append((g.state.trump_suit, state_from_game(g.state)))
t = time.time(); FastSolver(pos[0][0]).value(pos[0][1]); print("first call", time.time() - t)
for name, cls in (("nb", FastSolver), ("py", Solver)):
    t = time.time(); nodes = 0; to = 0
    for tr, st in pos[:150]:
        s = cls(tr, 1_000_000)
        try:
            s.value(st); nodes += s.nodes
        except TimeoutError:
            to += 1
    dt = time.time() - t
    print(name, round(dt, 2), "s", nodes, "nodes", int(nodes / dt), "nodes/s", to, "timeouts")
