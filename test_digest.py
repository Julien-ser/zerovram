"""Run with the readers' Python, like test_totext.py. Uses a pretend model."""
import os, sys, tempfile
from pathlib import Path

T = Path(tempfile.mkdtemp()); os.environ["ZEROVRAM_HOME"] = str(T / "home")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import digest as d
from PIL import Image

src = T / "My stuff"; (src / "sub").mkdir(parents=True); (src / ".git").mkdir(); (src / ".git" / "x.txt").write_text("no")
(src / "a.md").write_text("Alpha fact 111"); (src / "sub" / "a.md").write_text("Beta fact 222"); (src / "copy.md").write_text("Alpha fact 111")
(src / "big.txt").write_text("\n".join(f"line {i} of the long file" for i in range(6000))); (src / "bad.pdf").write_bytes(b"not a pdf")
(src / ".env").write_text("KEY=1"); (src / "song.mp3").write_bytes(b"x"); (src / "empty.txt").write_text(" "); Image.new("RGB", (50, 50)).save(src / "photo.png")
before = {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}
asked = []
d.ask = lambda p, most: (asked.append(p) or f"note {len(asked)}", False)
d.totext.look = lambda img: "WORDS IN PHOTO"


def run(*args):
    asked.clear(); sys.argv = ["digest", str(src), *args]; d.main()


out = T / "My stuff notes"
run("--dry"); assert not asked and not out.exists()
run()
text = (out / "Overview.md").read_text(encoding="utf-8"); sent = "\n".join(asked)
assert "Files read (4)" in text and "sub/a.md" in text and "Alpha fact 111" in sent and "Beta fact 222" in sent and "WORDS IN PHOTO" in sent
for lost in ("copy.md: same content", "bad.pdf: could not", ".env: looks like", "song.mp3: Sound", "empty.txt: empty"):
    assert lost in text, lost
assert "KEY=1" not in sent and "line 0 of" in sent and "line 5999 of" in sent and all(len(p) < d.PART + 2000 for p in asked)
assert before == {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}  # originals untouched

# again: only the overview. After a change: that file and the overview. Interrupted: continues.
run(); assert len(asked) == 1
(src / "a.md").write_text("Alpha fact 333"); run(); assert len(asked) == 3 and "333" in asked[0]  # copy.md is no longer a copy, so it is read too
run("--parts", "1"); assert "partly read" in (out / "Overview.md").read_text(encoding="utf-8")

# many notes are combined in rounds that always fit, and it always ends
asked.clear(); assert d.combine([f"n{i} " + "x" * 5000 for i in range(60)], "T", 9, []) and all(len(p) < d.PART + 6000 for p in asked)
d.combine(["y" * 30000] * 3, "T", 9, [])
for bad in (src, T):
    try:
        run("--out", str(bad)); raise AssertionError("bad --out accepted")
    except SystemExit:
        pass
print("ok")
