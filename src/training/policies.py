"""Load a frozen policy from a finished run (night 2: cross-play and best responses).

Modes:
    default   the policy as evaluated in the main runs: greedy for dqn and dmc, sampled for
              ppo, bcppo and nfsp (NFSP's average policy)
    greedy    argmax of the policy network (ppo, bcppo, nfsp average policy); same as
              default for dqn and dmc
    br        NFSP's best-response Q-network, greedy
The learner is read from the run folder's config.json unless given."""

import json
import os

import torch

from engine.fast_game_state import ACTION_DIM
from engine.obs_encode import OBS_DIM
from training.common import GreedyNet, SampleNet, mlp
from training.runner import BatchSimple

SAMPLE_SEED = 12345


def run_learner(run_dir: str) -> str:
    return json.load(open(os.path.join(run_dir, "config.json")))["learner"]


def load_policy(run_dir: str, mode: str = "default", ckpt: str = "last.pt",
                learner: str | None = None, seed: int = SAMPLE_SEED):
    if run_dir == "simple":
        return BatchSimple()
    learner = learner or run_learner(run_dir)
    ck = torch.load(os.path.join(run_dir, ckpt), map_location="cpu", weights_only=True)
    hist_len = ck.get("hist_len", 0)
    if learner == "dqn":
        from training.dqn_agent import QNetwork
        net = QNetwork(hidden_dim=ck.get("hidden_dim", 256))
        net.load_state_dict(ck["state_dict"])
        pol = GreedyNet(net.eval())
    elif learner == "dmc":
        from training.dmc import DMCPolicy, QsaNet
        net = QsaNet(hist_len)
        net.load_state_dict(ck["state_dict"])
        pol = DMCPolicy(net.eval(), 0.0, hist_len=hist_len)
    elif learner in ("ppo", "bcppo"):
        from training.ppo import PolicyValueNet
        net = PolicyValueNet(hist_len)
        net.load_state_dict(ck["state_dict"])
        pol = SampleNet(net.eval(), seed=seed, greedy=(mode == "greedy"))
        pol.hist_len = hist_len
    elif learner == "nfsp":
        if mode == "br":
            q = mlp(OBS_DIM, ACTION_DIM)
            q.load_state_dict(ck["q"])
            pol = GreedyNet(q.eval())
        else:
            pi = mlp(OBS_DIM, ACTION_DIM)
            pi.load_state_dict(ck["pi"])
            pol = SampleNet(pi.eval(), seed=seed, greedy=(mode == "greedy"))
    else:
        raise ValueError(learner)
    pol.name = f"{learner}:{mode}"
    return pol
