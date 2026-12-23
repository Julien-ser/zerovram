"""Kaggle job (2x T4): prepare the sessions, tune the 4B, convert it for Ollama, then give it the same exam as before."""
import os, shutil, subprocess, time, urllib.request
from pathlib import Path

OUT, REPO, NAME = Path("/kaggle/working"), "/tmp/zv", "zerovram-4b"
AGENT = "7a6be9e76a41ff15a7ac8f287d4d9d6269cae1af"  # same tinyagent as the exam before training
ENV = dict(os.environ, OLLAMA_MODELS="/tmp/ollama", OLLAMA_KEEP_ALIVE="120m", OLLAMA_FLASH_ATTENTION="1", OLLAMA_CONTEXT_LENGTH="16384", PYTHONUNBUFFERED="1")


def sh(cmd, **env):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, env=dict(ENV, **env), check=True)


def serve(port, **extra):
    subprocess.Popen(["ollama", "serve"], env=dict(ENV, OLLAMA_HOST=f"127.0.0.1:{port}", **extra), stdout=open(f"/tmp/ollama-{port}.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(60):
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/api/version", timeout=2); return
        except OSError: time.sleep(1)
    raise SystemExit("ollama did not start")


def load_into_ollama(gguf):
    """Same prompt template and settings as the stock model; only the weights differ."""
    stock = subprocess.run("ollama show qwen3:4b-instruct --modelfile", shell=True, env=dict(ENV, OLLAMA_HOST="127.0.0.1:11434"), capture_output=True, text=True, check=True).stdout
    text = "\n".join(f"FROM {gguf}" if ln.startswith("FROM ") else ln for ln in stock.splitlines())
    Path("/tmp/Modelfile").write_text(text); shutil.copy("/tmp/Modelfile", OUT / "Modelfile")
    sh(f"ollama create {NAME} -f /tmp/Modelfile 2>&1 | tail -1", OLLAMA_HOST="127.0.0.1:11434")


EXAM = f"cd /tmp && python {REPO}/distill/run_tasks.py {REPO}/distill/tasks/exam.jsonl {NAME} --agent /tmp/agent/tinyagent.py --evals /tmp/agent/evals/tasks --timeout 900 --hosts 127.0.0.1:11434,127.0.0.1:11435 --workers 4 --out "

sh("(apt-get update -qq; apt-get install -y -qq zstd pciutils lshw) 2>&1 | tail -3; curl -fsSL https://ollama.com/install.sh | sh 2>&1 | tail -3")
sh(f"git clone -q -b claude/distill-4b https://github.com/Julien-ser/zerovram {REPO} && cd {REPO} && git log --oneline -1 && git worktree add -q /tmp/agent {AGENT}")
# Unsloth's own Kaggle recipe for this model
sh('pip install -q unsloth 2>&1 | tail -2; unsloth install-kernels xformers 2>&1 | tail -2; pip install -q --no-deps --upgrade "torchao>=0.16.0" 2>&1 | tail -2; '
   "pip install -q transformers==4.57.6 2>&1 | tail -2; pip install -q --no-deps trl==0.22.2 2>&1 | tail -2")
sessions = next(Path("/kaggle/input").rglob("sessions.jsonl"))
sh(f"python {REPO}/distill/prepare.py {sessions} {sessions.with_name('meta.json')} {REPO}/distill/tasks/train.jsonl /tmp/data.jsonl")
for g in (0, 1): serve(11434 + g, CUDA_VISIBLE_DEVICES=str(g), OLLAMA_NUM_PARALLEL="2")
sh("ollama pull qwen3:4b-instruct >/dev/null 2>&1", OLLAMA_HOST="127.0.0.1:11434")

# a 2-step dress rehearsal of every stage, so a broken export shows up in minutes and not after the training
sh(f"cd /tmp && python {REPO}/distill/train.py /tmp/data.jsonl /tmp/smoke --smoke", CUDA_VISIBLE_DEVICES="0")
load_into_ollama("/tmp/smoke/model.gguf")
sh(EXAM + "/tmp/smoke/exam.jsonl --limit 4 --minutes 10")
sh(f"ollama stop {NAME}; ollama rm {NAME}", OLLAMA_HOST="127.0.0.1:11434"); shutil.rmtree("/tmp/smoke"); time.sleep(5)

sh(f"cd /tmp && python {REPO}/distill/train.py /tmp/data.jsonl /tmp/tuned", CUDA_VISIBLE_DEVICES="0")
for f in ("log.json", "model.gguf"): shutil.copy(f"/tmp/tuned/{f}", OUT / f)
shutil.copytree("/tmp/tuned/lora", OUT / "lora")
load_into_ollama("/tmp/tuned/model.gguf")
sh(EXAM + f"{OUT}/exam-{NAME}.jsonl --repeat 2 --minutes 240")
print("TRAIN DONE", flush=True)
