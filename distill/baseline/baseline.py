"""Kaggle script (2x T4): can the 30B teacher run here, and what does plain qwen3:4b score today?

Runs evals/run_evals.py from the public abliterated-models branch, 3 tries per task, for both models. Results land in the kernel output.
"""
import os, shutil, subprocess, time, urllib.request

ENV = dict(os.environ, OLLAMA_MODELS="/tmp/ollama", OLLAMA_KEEP_ALIVE="60m", OLLAMA_FLASH_ATTENTION="1", PYTHONUNBUFFERED="1")
OUT = "/kaggle/working"


def sh(cmd, **kw):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, env=ENV, **kw)


sh("(apt-get update -qq; apt-get install -y -qq zstd pciutils lshw) 2>&1 | tail -3; curl -fsSL https://ollama.com/install.sh | sh 2>&1 | tail -3", check=True)
subprocess.Popen(["ollama", "serve"], env=ENV, stdout=open(f"{OUT}/ollama.log", "w"), stderr=subprocess.STDOUT)
for _ in range(60):
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=2); break
    except OSError:
        time.sleep(1)
else:
    raise SystemExit("ollama didn't start")
sh("ollama --version; git clone -q --depth 1 -b abliterated-models https://github.com/Julien-ser/zerovram /tmp/zv && git -C /tmp/zv log --oneline -1", check=True)
for model in ("qwen3:4b", "qwen3-coder:30b"):
    t = time.time()
    if sh(f"ollama pull {model} >/dev/null 2>&1").returncode:
        print("PULL FAILED", model, flush=True); continue
    print(f"pulled {model} in {time.time() - t:.0f}s", flush=True)
    sh(f"ollama run {model} 'Reply with one word: ready' >/dev/null 2>&1; ollama ps; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader")
    sh(f"cd /tmp/zv && python evals/run_evals.py {model} --repeat 3 --timeout 420 2>&1")
    sh(f"ollama stop {model}")
for f in ("results.jsonl", "logs"):
    src = f"/tmp/zv/evals/{f}"
    if os.path.isdir(src): shutil.copytree(src, f"{OUT}/{f}", dirs_exist_ok=True)
    elif os.path.exists(src): shutil.copy(src, OUT)
print("BASELINE DONE", flush=True)
