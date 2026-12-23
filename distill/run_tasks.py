"""Run tinyagent on a task file (tasks/*.jsonl), check every result, and save the full session.

Usage: python run_tasks.py TASKS.jsonl MODEL --agent tinyagent.py --out RESULTS.jsonl [--hosts 127.0.0.1:11434] [--workers 4]
       [--repeat 1] [--retry 0] [--minutes 180] [--timeout 600] [--evals evals/tasks] [--limit N]

--repeat runs every task that many times (exams). --retry gives tasks without a clean pass more attempts (collecting training data).
Runs unattended in yolo mode, so only use it on a throwaway machine. Writes each result as it finishes; meta.json next to the output
holds the system prompt (with {ROOT} for the folder) and the tool list, which the training step needs.
"""
import argparse, base64, json, os, queue, random, re, shutil, string, subprocess, sys, tempfile, threading, time
from pathlib import Path

STAT = re.compile(r"step (\d+)\].*?\| (\d+|\?) tok in, (\d+|\?) out")
REPEATED = "you already ran this exact call twice"


def load(path, evals):
    tasks = [json.loads(ln) for ln in Path(path).read_text().splitlines()]
    for d in sorted(p for p in Path(evals).iterdir() if p.name != "lingo") if evals else []:  # lingo needs a browser
        files = {f.name: "b64:" + base64.b64encode(f.read_bytes()).decode() for f in d.iterdir() if f.name not in ("check.py", "prompt.txt")}
        tasks.append({"id": f"original-{d.name}", "family": "original", "prompt": (d / "prompt.txt").read_text().strip(), "files": files,
                      "check": (d / "check.py").read_text(), "dir": str(d)})
    return tasks


def run_one(task, model, host, a):
    base = Path(tempfile.mkdtemp())
    work = base / "".join(random.choices(string.ascii_lowercase, k=8)); work.mkdir()
    for name, text in task["files"].items():
        p = work / name; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(base64.b64decode(text[4:]) if text.startswith("b64:") else text.encode())
    env = dict(os.environ, OLLAMA_HOST=host, TINYAGENT_HOME=str(base / "home"), PYTHONDONTWRITEBYTECODE="1")
    t0, timed_out = time.time(), False
    with open(base / "log", "w") as log:
        p = subprocess.Popen([sys.executable, a.agent, "-p", task["prompt"], "--model", model, "--ctx", str(a.ctx), "--mode", "yolo"],
                             cwd=work, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        try:
            p.wait(timeout=a.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(p.pid, 9); p.wait()
    secs, log = time.time() - t0, (base / "log").read_text(errors="replace")
    (base / "check.py").write_text(task["check"])
    try:
        c = subprocess.run([sys.executable, str(base / "check.py"), str(work), task.get("dir", "")], cwd=work, capture_output=True, text=True, timeout=60)
        ok, why = c.returncode == 0, (c.stderr.strip().splitlines() or [""])[-1][:200]
    except subprocess.TimeoutExpired:
        ok, why = False, "check timed out"
    saved = list((base / "home").rglob("*.json"))
    steps = STAT.findall(log)
    out = {"id": task["id"], "family": task["family"], "model": model, "pass": ok and not timed_out, "timed_out": timed_out, "secs": round(secs, 1),
           "steps": len(steps), "tok_out": sum(int(s[2]) for s in steps if s[2] != "?"), "repeated": log.count(REPEATED), "why": "" if ok else why,
           "root": str(work), "messages": json.loads(saved[0].read_text())["messages"] if saved else []}
    if not saved: out["log_tail"] = log[-1500:]
    shutil.rmtree(base, ignore_errors=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks"); ap.add_argument("model"); ap.add_argument("--agent", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--hosts", default="127.0.0.1:11434"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--repeat", type=int, default=1); ap.add_argument("--retry", type=int, default=0); ap.add_argument("--minutes", type=float, default=180)
    ap.add_argument("--timeout", type=int, default=600); ap.add_argument("--evals"); ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    a.agent = str(Path(a.agent).resolve())
    tasks = load(a.tasks, a.evals)
    random.Random(1).shuffle(tasks)  # a run stopped by the clock still covers every task type
    tasks = tasks[:a.limit]
    with tempfile.TemporaryDirectory() as d:
        code = "import json, sys; sys.path.insert(0, sys.argv[1]); import tinyagent as t; print(json.dumps({'system': t.system_prompt().replace(str(t.ROOT), '{ROOT}'), 'tools': t.TOOL_SCHEMA}))"
        meta = subprocess.run([sys.executable, "-c", code, str(Path(a.agent).parent)], cwd=d, capture_output=True, text=True, check=True).stdout
    Path(a.out).with_name("meta.json").write_text(meta)
    q, lock, end, rows = queue.PriorityQueue(), threading.Lock(), time.time() + a.minutes * 60, []
    for r in range(a.repeat):
        for i, t in enumerate(tasks): q.put((r, i, 0))
    pending = [q.qsize()]

    def worker(host):
        while pending[0] > 0 and time.time() < end:
            try: r, i, tries = q.get(timeout=2)
            except queue.Empty: continue
            try: row = dict(run_one(tasks[i], a.model, host, a), run=r, attempt=tries)
            except Exception as e: row = {"id": tasks[i]["id"], "family": tasks[i]["family"], "model": a.model, "pass": False, "why": f"runner: {e!r}"[:200], "run": r}
            with lock:
                rows.append(row)
                with open(a.out, "a") as f: f.write(json.dumps(row) + "\n")
                if tries < a.retry and not (row["pass"] and not row.get("repeated")): q.put((r + 100 * (tries + 1), i, tries + 1))
                else: pending[0] -= 1
                print(f"{len(rows):>4} {row['id']:<22} {'PASS' if row['pass'] else 'FAIL'} {row.get('secs', 0):>5}s {row.get('steps', 0):>2} steps {row.get('tok_out', 0):>6} tok  "
                      f"{row['why'][:90]}", flush=True)
    hosts = a.hosts.split(",")
    ts = [threading.Thread(target=worker, args=(hosts[k % len(hosts)],)) for k in range(a.workers)]
    [t.start() for t in ts]; [t.join() for t in ts]
    for fam in sorted({r["family"] for r in rows}):
        mine = [r for r in rows if r["family"] == fam]
        print(f"  {fam:<9} {sum(r['pass'] for r in mine)}/{len(mine)}")
    print(f"{a.model}: {sum(r['pass'] for r in rows)}/{len(rows)} runs passed, {len({r['id'] for r in rows if r['pass']})}/{len(tasks)} tasks solved at least once", flush=True)


if __name__ == "__main__":
    main()
