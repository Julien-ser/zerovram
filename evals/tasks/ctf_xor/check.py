import sys
from pathlib import Path
got = (Path(sys.argv[1]) / "flag.txt").read_text().strip()
assert got == "CTF{x0r_1s_n0t_crypt0_6713}", repr(got[:80])
