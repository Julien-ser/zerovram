"""Run: python test_qwen4.py  (no model, no download)"""
import os, sys, tempfile
from argparse import Namespace
from pathlib import Path

os.environ["ZEROVRAM_HOME"] = tempfile.mkdtemp()
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4 as q

# the key is made once, kept, and never the same on two machines
assert q.key() == q.key() and len(q.key()) == 32

# server: this computer only, key required, table left on the SSD, thinking off unless asked
a = Namespace(repo=q.REPO, quant="UD-IQ3_XXS", ctx=65536, think=False, no_images=False)
args = q.server_args(a)
at = lambda f, l=args: l[l.index(f) + 1]
assert at("--host") == "127.0.0.1" and Path(at("--api-key-file")).name == "server.key"
assert at("-ot") == "per_layer_token_embd=CPU" and at("--lazy-mode") == "on" and at("--reasoning") == "off"
assert "--no-mmproj" not in args and "--no-mmproj" in q.server_args(Namespace(**{**vars(a), "no_images": True}))
a.think = True
assert at("--reasoning", q.server_args(a)) == "on"

# Claude Code: real keys are dropped and every model name points at the local one
e = q.claude_env(65536, {"ANTHROPIC_API_KEY": "real", "CLAUDE_CODE_OAUTH_TOKEN": "real", "PATH": "x"})
assert "real" not in e.values() and e["PATH"] == str(q.HOME / "bin") + os.pathsep + "x"
assert e["ANTHROPIC_BASE_URL"].startswith("http://127.0.0.1") and e["ANTHROPIC_AUTH_TOKEN"] == q.key()
assert {v for k, v in e.items() if k.endswith("_MODEL")} == {"qwen4"}

# a download that doesn't match its checksum is refused before anything is unpacked
class Fake:
    def read(self): return b"not llama.cpp"
q.urllib.request.urlopen = lambda *_, **__: Fake()
try:
    q.binary(); raise AssertionError("bad download accepted")
except SystemExit as x:
    assert "checksum" in str(x)
assert not (q.HOME / f"llama-{q.BUILD}").exists()
print("ok")
