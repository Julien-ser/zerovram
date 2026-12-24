"""Kaggle job (2x T4): the 30B teacher solves the training tasks. Every session is saved; filtering happens later."""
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

serve(11434, OLLAMA_NUM_PARALLEL="4")
sh("ollama pull qwen3-coder:30b >/dev/null 2>&1", check=True)
sh("ollama run qwen3-coder:30b 'Reply with one word: ready'; ollama ps; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader")
sh(RUN.format(split="train", model="qwen3-coder:30b", out=f"{OUT}/sessions.jsonl") + " --workers 4 --retry 2 --minutes 300 --timeout 400")
print("COLLECT DONE", flush=True)
