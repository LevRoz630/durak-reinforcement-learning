"""Night 2 job queue (compute machine). Builds the preregistered job list, then launches
jobs in list order, at most MAX_PROCS at once, each detached in its own session. A job
is done when its output file exists, running while its recorded pid is alive, and
waits until every file it requires exists. Safe to restart.

Usage (repo root): setsid nohup python scripts/night2_queue.py [MAX_PROCS] > runs/night2_queue/log 2>&1 &
Create runs/night2_queue/STOP to stop launching new jobs.
"""

import itertools
import os
import subprocess
import sys
import time

PY = sys.executable
MAX_PROCS = int(sys.argv[1]) if len(sys.argv) > 1 else 56
Q = "runs/night2_queue"
STOP_FILE = f"{Q}/STOP"
SEEDS = [1, 2, 3]
BR_BUDGET = 400_000
OLD = ["ppo", "bcppo", "dmc", "dqn", "nfsp"]


def learn(name, learner, seed, budget, kw="{}", time_limit=None):
    d = f"runs/{name}"
    cmd = [PY, "-m", "training.learn", "--learner", learner, "--seed", str(seed), "--budget",
           str(budget), "--bc-games", "5000", "--eval-deals", "500", "--final-deals", "2000",
           "--kw", kw, "--out", d]
    if time_limit:
        cmd += ["--time-limit", str(time_limit)]
    return {"name": name, "cmd": cmd, "out": f"{d}/final_eval.json", "requires": [], "log": f"{d}/log"}


def br(tag, target, mode, seed, requires=(), budget=BR_BUDGET, prefix="br"):
    d = f"runs/{prefix}_{tag}"
    cmd = [PY, "-m", "training.best_response", "--target", target, "--target-mode", mode, "--seed",
           str(seed), "--budget", str(budget), "--out", d]
    return {"name": f"{prefix}_{tag}", "cmd": cmd, "out": f"{d}/final_eval.json", "requires": list(requires),
            "log": f"{d}/log"}


def xp(a, b):
    """a, b = (label, run, mode)."""
    out = f"runs/crossplay/{a[0]}__vs__{b[0]}.json"
    req = [f"{r}/final_eval.json" for r in (a[1], b[1]) if r != "simple"]
    cmd = [PY, "scripts/crossplay.py", a[1], a[2], b[1], b[2], out, "2000"]
    return {"name": f"xp_{a[0]}__{b[0]}", "cmd": cmd, "out": out, "requires": req,
            "log": f"runs/crossplay/logs/{a[0]}__vs__{b[0]}.log"}


def jobs():
    J = []
    # 1. larger budget (slowest first), 4. move history
    J += [learn(f"n2_nfsp2m_s{s}", "nfsp", s, 2_000_000, time_limit=9 * 3600) for s in SEEDS]
    J += [learn(f"n2_dmc4m_s{s}", "dmc", s, 4_000_000, time_limit=9 * 3600) for s in SEEDS]
    J += [learn(f"n2_ppohist_s{s}", "ppo", s, 400_000, '{"hist_len": 16}') for s in SEEDS]
    J += [learn(f"n2_dmchist_s{s}", "dmc", s, 400_000, '{"hist_len": 16}') for s in SEEDS]
    # entrants: (label, run folder, mode)
    old = [(f"{l}_s{s}", f"runs/main_{l}_s{s}", "default") for l in OLD for s in SEEDS]
    greedy = [(f"{l}greedy_s{s}", f"runs/main_{l}_s{s}", "greedy") for l in ("ppo", "bcppo") for s in SEEDS]
    new = [(f"{t}_s{s}", f"runs/n2_{t}_s{s}", "default")
           for t in ("ppohist", "dmchist", "dmc4m", "nfsp2m") for s in SEEDS]
    new_greedy = [(f"ppohistgreedy_s{s}", f"runs/n2_ppohist_s{s}", "greedy") for s in SEEDS]
    simple = [("simple", "simple", "default")]
    # 3. greedy evaluation against SimpleAgent and re-evaluation of the sampled ones (paired)
    for e in greedy + new_greedy + [x for x in old if x[0].startswith(("ppo_", "bcppo_"))] + \
            [x for x in new if x[0].startswith("ppohist")]:
        J.append(xp(e, simple[0]))
    # 1. NFSP components (secondary metric) on the final deals, new and old finals
    for t, run in [(f"nfsp2m_s{s}", f"runs/n2_nfsp2m_s{s}") for s in SEEDS] + \
            [(f"nfsp_s{s}", f"runs/main_nfsp_s{s}") for s in SEEDS]:
        out = f"runs/nfsp_components/{t}.json"
        J.append({"name": f"nfspcomp_{t}", "out": out, "log": f"runs/nfsp_components/{t}.log",
                  "requires": [f"{run}/final_eval.json"] if "n2_" in run else [],
                  "cmd": [PY, "scripts/nfsp_diagnostic.py", f"{run}/last.pt", out, "2000", "0"]})
    # 2a. best responses against the old finals, the greedy PPO policies and SimpleAgent
    J += [br(e[0], e[1], e[2], int(e[0][-1])) for e in old + greedy]
    J += [br(f"simple_s{s}", "simple", "default", s) for s in SEEDS]
    # 2b. cross-play among the old finals (different learner or mode)
    ents = old + greedy
    J += [xp(a, b) for a, b in itertools.combinations(ents, 2) if a[0].split("_")[0] != b[0].split("_")[0]]
    # amendment 2: longer best responses (2M games) against the old finals, greedy PPO and
    # SimpleAgent, then the history and DMC 4M finals (not NFSP 2M: it ends too late)
    J += [br(e[0], e[1], e[2], int(e[0][-1]), budget=2_000_000, prefix="br2m") for e in old + greedy]
    J += [br(f"simple_s{s}", "simple", "default", s, budget=2_000_000, prefix="br2m") for s in SEEDS]
    J += [br(e[0], e[1], e[2], int(e[0][-1]), [f"{e[1]}/final_eval.json"], budget=2_000_000, prefix="br2m")
          for e in new + new_greedy if not e[0].startswith("nfsp2m")]
    # after the new runs: best responses and cross-play for them
    J += [br(e[0], e[1], e[2], int(e[0][-1]), [f"{e[1]}/final_eval.json"]) for e in new + new_greedy]
    allents = old + greedy + new + new_greedy
    for a, b in itertools.combinations(allents, 2):
        if a[0].split("_")[0] == b[0].split("_")[0]:
            continue
        if a in new + new_greedy or b in new + new_greedy:
            J.append(xp(a, b))
    return J


def alive(pid):
    try:
        os.kill(pid, 0)
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split()[2] != "Z"
    except OSError:
        return False


def state(j):
    if os.path.exists(j["out"]):
        return "done"
    pidf = f"{Q}/pids/{j['name']}"
    if os.path.exists(pidf):
        return "running" if alive(int(open(pidf).read())) else "failed"
    if not all(os.path.exists(r) for r in j["requires"]):
        return "waiting"
    return "pending"


def launch(j):
    os.makedirs(os.path.dirname(j["log"]), exist_ok=True)
    os.makedirs(os.path.dirname(j["out"]), exist_ok=True)
    env = dict(os.environ, PYTHONPATH="src", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    p = subprocess.Popen(j["cmd"], stdout=open(j["log"], "a"), stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    open(f"{Q}/pids/{j['name']}", "w").write(str(p.pid))
    print(time.strftime("%H:%M:%S"), "started", j["name"], p.pid, " ".join(j["cmd"]), flush=True)


def main():
    os.makedirs(f"{Q}/pids", exist_ok=True)
    J = jobs()
    reported = set()
    while True:
        st = {j["name"]: state(j) for j in J}
        for n, v in st.items():
            if v in ("done", "failed") and n not in reported:
                print(time.strftime("%H:%M:%S"), v, n, flush=True)
                reported.add(n)
        counts = {k: sum(v == k for v in st.values()) for k in ("done", "running", "failed", "waiting", "pending")}
        open(f"{Q}/status", "w").write(time.strftime("%H:%M:%S ") + str(counts) + "\n")
        if counts["running"] == 0 and counts["pending"] == 0 and counts["waiting"] == 0:
            print(time.strftime("%H:%M:%S"), "queue finished", counts, flush=True)
            return
        if counts["waiting"] and counts["running"] == 0 and counts["pending"] == 0:
            print(time.strftime("%H:%M:%S"), "only jobs whose inputs failed remain", counts, flush=True)
            return
        free = MAX_PROCS - counts["running"]
        if free > 0 and not os.path.exists(STOP_FILE):
            for j in J:
                if free == 0:
                    break
                if st[j["name"]] == "pending":
                    launch(j)
                    st[j["name"]] = "running"
                    free -= 1
        time.sleep(20)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "--list":
        for j in jobs():
            print(j["name"], " ".join(j["cmd"]))
    else:
        main()
