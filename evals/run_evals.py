"""Run tinyagent on the tasks in evals/tasks with one model, check each result, and log speed.

Usage: python evals/run_evals.py MODEL [--ctx 16384] [--only bugfix,ctf_xor] [--repeat 3] [--agent OLD_tinyagent.py]
Each task folder: prompt.txt, the files the agent starts with, and check.py (never shown to the agent;
called as `check.py WORKDIR TASKDIR`, passes if it exits 0). The agent runs in a fresh temp copy in yolo mode:
only these known, harmless prompts run unattended. Results append to evals/results.jsonl.
"""
import argparse, json, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent / "tinyagent.py"
STAT = re.compile(r"step (\d+)\].*?\| (\d+|\?) tok in, (\d+|\?) out(?:, ([\d.]+) tok/s)?")


def run_task(task, model, ctx, timeout, agent=AGENT, tag=""):
    work = Path(tempfile.mkdtemp(prefix=f"eval_{task.name}_"))
    for f in task.iterdir():
        if f.name not in ("check.py", "prompt.txt"):
            shutil.copy2(f, work / f.name)
    prompt = (task / "prompt.txt").read_text().strip()
    t0 = time.time()
    # Log to a file, not a pipe: on Windows a pipe held open by a grandchild made the timeout wait for hours.
    log_path = work.parent / f"{work.name}.log"
    with open(log_path, "w", encoding="utf-8", errors="replace") as out:
        p = subprocess.Popen([sys.executable, str(agent), "-p", prompt, "--model", model, "--ctx", str(ctx), "--mode", "yolo"],
                             cwd=work, stdout=out, stderr=subprocess.STDOUT)
        try:
            p.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            else:
                p.kill()
            p.wait()
    log = log_path.read_text(encoding="utf-8", errors="replace")
    log_path.unlink()
    secs = time.time() - t0
    chk = subprocess.run([sys.executable, str(task / "check.py"), str(work), str(task)], capture_output=True, text=True)
    steps = STAT.findall(log)
    speeds = [float(s[3]) for s in steps if s[3]]
    (HERE / "logs").mkdir(exist_ok=True)
    (HERE / "logs" / f"{model.replace('/', '_').replace(':', '_')}_{task.name}{tag}.log").write_text(log, encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    return {"task": task.name, "pass": chk.returncode == 0 and not timed_out, "timed_out": timed_out, "secs": round(secs),
            "steps": len(steps), "gen_tok_s": round(sum(speeds) / len(speeds), 1) if speeds else None,
            "why": (chk.stderr.strip().splitlines() or [""])[-1][:160]}


def main():
    if sys.platform == "win32":  # keep the PC awake while this process runs (released when it exits); no settings change
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--only")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--repeat", type=int, default=1, help="runs per task; a single run per task cannot separate a real difference from noise")
    ap.add_argument("--agent", default=str(AGENT), help="tinyagent.py to test, e.g. an old version for a before/after")
    a = ap.parse_args()
    agent = Path(a.agent).resolve()
    label = "current" if agent == AGENT else agent.stem
    tasks = sorted(p for p in (HERE / "tasks").iterdir() if p.is_dir() and (not a.only or p.name in a.only.split(",")))
    rows = []
    for r in range(1, a.repeat + 1):
        for t in tasks:
            row = dict(run_task(t, a.model, a.ctx, a.timeout, agent, f"_{label}_run{r}"), run=r)
            rows.append(row)
            print(f"[{label} run {r}] {row['task']:<8} {'PASS' if row['pass'] else 'FAIL'} {row['secs']:>4}s "
                  f"{row['steps']:>2} steps {row['gen_tok_s'] or '-':>5} tok/s  {'' if row['pass'] else row['why']}", flush=True)
    with open(HERE / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"date": time.strftime("%Y-%m-%d %H:%M"), "model": a.model, "ctx": a.ctx, "agent": label,
                            "results": rows}) + "\n")
    for t in tasks:
        mine = [r for r in rows if r["task"] == t.name]
        ok = sorted(r["secs"] for r in mine if r["pass"])
        print(f"  {t.name:<8} {len(ok)}/{len(mine)} passed" + (f", median {ok[len(ok) // 2]}s" if ok else ""))
    print(f"{label} on {a.model}: {sum(r['pass'] for r in rows)}/{len(rows)} passed")


if __name__ == "__main__":
    main()
