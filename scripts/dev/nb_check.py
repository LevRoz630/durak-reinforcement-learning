import sys, time, random
sys.path.insert(0, 'src')
from engine.fast_game_state import FastGame
from engine.endgame import Solver, state_from_game
from engine.endgame_nb import FastSolver
from evaluation.agents import SimpleAgent
from training.env import apply_action
a = SimpleAgent(); agree = 0; tpy = tnb = 0; nbto = 0
for seed in range(int(sys.argv[1])):
    rng = random.Random(seed)
    g = FastGame(seed=seed)
    while not g.state.done and g.state.deck:
        if rng.random() < 0.3:
            m = g.legal_mask(); legal = [i for i in range(38) if m[i]]; apply_action(g, rng.choice(legal))
        else:
            apply_action(g, a.act(g, g.state.current_player))
    while not g.state.done:
        st = state_from_game(g.state)
        sv = Solver(g.state.trump_suit, node_limit=300_000)
        t = time.time()
        try:
            v1 = sv.value(st)
        except TimeoutError:
            v1 = None
        tpy += time.time() - t
        fs = FastSolver(g.state.trump_suit, node_limit=300_000)
        t = time.time()
        try:
            v2 = fs.value(st)
        except TimeoutError:
            v2 = None; nbto += 1
        tnb += time.time() - t
        if v1 is not None:
            assert v1 == v2, (seed, st, v1, v2)
            agree += 1
        m = g.legal_mask(); legal = [i for i in range(38) if m[i]]
        apply_action(g, rng.choice(legal))
print("agree", agree, "py s", round(tpy, 2), "nb s", round(tnb, 2), "nb timeouts", nbto)
