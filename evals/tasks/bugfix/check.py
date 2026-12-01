import subprocess, sys
from pathlib import Path
work, task = Path(sys.argv[1]), Path(sys.argv[2])
assert (work / "test_stats.py").read_bytes() == (task / "test_stats.py").read_bytes(), "test file was changed"
r = subprocess.run([sys.executable, "test_stats.py"], cwd=work, capture_output=True, text=True, timeout=30)
assert r.returncode == 0 and "ok" in r.stdout, r.stdout + r.stderr
