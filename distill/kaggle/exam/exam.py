"""Kaggle job (2x T4): the held-out exam before training. Both plain 4B models (one per GPU), then the 30B teacher."""
import os, subprocess, time, urllib.request

OUT = "/kaggle/working"
AGENT = "7a6be9e76a41ff15a7ac8f287d4d9d6269cae1af"  # tinyagent on abliterated-models, the version the first baseline used
ENV = dict(os.environ, OLLAMA_MODELS="/tmp/ollama", OLLAMA_KEEP_ALIVE="120m", OLLAMA_FLASH_ATTENTION="1", OLLAMA_CONTEXT_LENGTH="16384", PYTHONUNBUFFERED="1")


def sh(cmd, **kw):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, env=ENV, **kw)


def serve(port, **extra):
    env = dict(ENV, OLLAMA_HOST=f"127.0.0.1:{port}", **extra)
    p = subprocess.Popen(["ollama", "serve"], env=env, stdout=open(f"{OUT}/ollama-{port}.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(60):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/version", timeout=2); return p
        except OSError:
            time.sleep(1)
    raise SystemExit("ollama did not start")


sh("(apt-get update -qq; apt-get install -y -qq zstd pciutils lshw) 2>&1 | tail -3; curl -fsSL https://ollama.com/install.sh | sh 2>&1 | tail -3", check=True)
sh(f"git clone -q -b claude/distill-4b https://github.com/Julien-ser/zerovram /tmp/zv && cd /tmp/zv && git log --oneline -1 && git worktree add -q /tmp/agent {AGENT}", check=True)
RUN = "cd /tmp && python /tmp/zv/distill/run_tasks.py /tmp/zv/distill/tasks/{split}.jsonl {model} --agent /tmp/agent/tinyagent.py --out {out}"

import threading

EXAM = " --evals /tmp/agent/evals/tasks --repeat 2 --timeout 900"


def small(gpu, port, model):
    p = serve(port, CUDA_VISIBLE_DEVICES=str(gpu), OLLAMA_NUM_PARALLEL="2")
    sh(f"OLLAMA_HOST=127.0.0.1:{port} ollama pull {model} >/dev/null 2>&1", check=True)
    sh(RUN.format(split="exam", model=model, out=f"{OUT}/exam-{model.replace(':', '_')}.jsonl") + EXAM + f" --hosts 127.0.0.1:{port} --workers 2 --minutes 270")
    p.terminate(); p.wait()


ts = [threading.Thread(target=small, args=x) for x in ((0, 11434, "qwen3:4b"), (1, 11435, "qwen3:4b-instruct"))]
[t.start() for t in ts]; [t.join() for t in ts]
time.sleep(5)
serve(11436, OLLAMA_NUM_PARALLEL="4")
sh("OLLAMA_HOST=127.0.0.1:11436 ollama pull qwen3-coder:30b >/dev/null 2>&1", check=True)
sh(RUN.format(split="exam", model="qwen3-coder:30b", out=f"{OUT}/exam-qwen3-coder_30b.jsonl") + EXAM + " --hosts 127.0.0.1:11436 --workers 4 --minutes 90")
print("EXAM DONE", flush=True)
