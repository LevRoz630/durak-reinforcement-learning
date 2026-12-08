"""Run the main learner runs in rounds (seed 1 of every learner, then seed 2, then 3),
at most MAX_PROCS at once, each detached with nice -n 10. Safe to restart: runs whose
final_eval.json exists are skipped, runs whose recorded pid is alive are left running.

Usage (repo root): setsid nohup .venv/bin/python scripts/run_queue.py BUDGET [MAX_PROCS] > runs/queue/log 2>&1 &
"""

import os
import subprocess
import sys
import time

BUDGET = int(sys.argv[1])
MAX_PROCS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
LEARNERS = ["dqn", "nfsp", "ppo", "dmc", "bcppo"]  # slowest first within a round
SEEDS = [1, 2, 3]
STOP_FILE = "runs/queue/STOP"  # create to stop launching new runs


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split()[2] != "Z"
    except OSError:
        return False


def run_dir(learner: str, seed: int) -> str:
    return f"runs/main_{learner}_s{seed}"


def state(learner: str, seed: int) -> str:
    d = run_dir(learner, seed)
    if os.path.exists(os.path.join(d, "final_eval.json")):
        return "done"
    pidf = os.path.join(d, "pid")
    if os.path.exists(pidf) and alive(int(open(pidf).read())):
        return "running"
    if os.path.exists(pidf):
        return "failed"
    return "pending"


def launch(learner: str, seed: int) -> None:
    d = run_dir(learner, seed)
    os.makedirs(d, exist_ok=True)
    cmd = ["nice", "-n", "10", ".venv/bin/python", "-m", "training.learn", "--learner", learner,
           "--seed", str(seed), "--budget", str(BUDGET), "--bc-games", "5000",
           "--eval-deals", "500", "--final-deals", "2000", "--out", d]
    env = dict(os.environ, PYTHONPATH="src")
    p = subprocess.Popen(cmd, stdout=open(os.path.join(d, "log"), "a"), stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    open(os.path.join(d, "pid"), "w").write(str(p.pid))
    print(time.strftime("%H:%M:%S"), "started", d, "pid", p.pid, " ".join(cmd), flush=True)


def main() -> None:
    order = [(lr, s) for s in SEEDS for lr in LEARNERS]
    reported = set()
    while True:
        st = {k: state(*k) for k in order}
        for k, v in st.items():
            if v in ("done", "failed") and k not in reported:
                print(time.strftime("%H:%M:%S"), v, run_dir(*k), flush=True)
                reported.add(k)
        running = sum(v == "running" for v in st.values())
        pending = [k for k in order if st[k] == "pending"]
        if not pending and running == 0:
            print(time.strftime("%H:%M:%S"), "queue finished", flush=True)
            return
        if pending and running < MAX_PROCS and not os.path.exists(STOP_FILE):
            launch(*pending[0])
            time.sleep(5)
            continue
        time.sleep(30)


if __name__ == "__main__":
    main()
