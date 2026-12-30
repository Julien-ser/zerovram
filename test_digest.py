"""Run with the readers' Python, like test_totext.py. Uses a pretend model."""
import io, os, sys, tempfile, zipfile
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

# a zip as the target: names that try to escape, a zip in a zip, junk, secrets, a damaged one
inner = io.BytesIO()
with zipfile.ZipFile(inner, "w") as z:
    z.writestr("deep.md", "Deep fact 444"); z.writestr("a.md", "Same name fact 555")
zp = T / "Bundle.zip"
with zipfile.ZipFile(zp, "w") as z:
    z.writestr("docs/a.md", "Zip fact 666"); z.writestr("../../escape.md", "Escape fact 777"); z.writestr("docs/more.zip", inner.getvalue())
    z.writestr("__MACOSX/._a.md", "junk"); z.writestr(".git/x.txt", "no"); z.writestr("passwords.txt", "KEY=2"); z.writestr("bad.zip", b"nope"); z.writestr("song.mp3", b"x")
raw, listing = zp.read_bytes(), sorted(p.name for p in T.iterdir())


def runzip(*args):
    asked.clear(); sys.argv = ["digest", *args]; d.main()


runzip(str(zp), "--dry"); assert not asked and sorted(p.name for p in T.iterdir()) == listing
runzip(str(zp) + '"')  # the quote PowerShell leaves behind
text, sent = (T / "Bundle notes" / "Overview.md").read_text(encoding="utf-8"), "\n".join(asked)
assert "Files read (4)" in text and "docs/more.zip/deep.md" in text and all(f"fact {n}" in sent for n in (444, 555, 666, 777)) and "KEY=2" not in sent
for lost in ("passwords.txt: looks", "bad.zip: could not be unzipped", "song.mp3: Sound"):
    assert lost in text, lost
assert "MACOSX" not in text and zp.read_bytes() == raw and not list(T.parent.glob("escape.md")) and not list((T / "home" / "unzipped").iterdir())
runzip(str(zp)); assert len(asked) == 1  # nothing read twice
(src / "in.zip").write_bytes(inner.getvalue()); run(); assert "in.zip/deep.md" in (out / "Overview.md").read_text(encoding="utf-8")
room, d.MAX_UNZIPPED = d.MAX_UNZIPPED, 5
runzip(str(src), "--parts", "2"); assert "too big for one run" in (out / "Overview.md").read_text(encoding="utf-8"); d.MAX_UNZIPPED = room
(T / "broken.zip").write_bytes(b"nope")
for bad in ("broken.zip", "missing.zip", "home/server.key"):
    try:
        runzip(str(T / bad)); raise AssertionError(bad)
    except SystemExit:
        pass

# a huge dump: junk dropped by name, then the model picks, then the clock stops it
big = T / "dump.zip"
with zipfile.ZipFile(big, "w") as z:
    for i in range(400):
        z.writestr(f"dump/Learning/note{i}.md", f"Lesson {i}"); z.writestr(f"dump/app/node_modules/p{i}/index.js", "x"); z.writestr(f"dump/app/src{i}.py", f"code {i}")
    z.writestr("dump/node-v24.1.0-win-x64/README.md", "node"); z.writestr("dump/app/x.pyc", b"x"); z.writestr("dump/Mailbox/m.md", "private mail"); z.writestr("dump/sc_task_1/t.md", "ticket")
made = T / "dump notes"; skip = ("--skip", "mailbox", "sc_task*", "--hours", "4")
runzip(str(big), *skip, "--dry"); assert not asked and not made.exists()
now = [1e9]; real_time = d.time.time; fake = d.ask


def choosy(p, most):
    asked.append(p)
    if "numbered list" in p:
        now[0] += 60
        names = p.split("<files>")[1].splitlines()
        return ", ".join(n.split(".")[0] for n in names if "note" in n and int(n.split("note")[1].split(".")[0]) % 4 == 0) or "none", False
    now[0] += 200
    return f"note {len(asked)}", False


d.ask = choosy; d.time.time = lambda: now[0]
runzip(str(big), *skip)
first = [p for p in asked if "<document>" in p]; text = (made / "Overview.md").read_text(encoding="utf-8"); left = (made / "Left out.md").read_text(encoding="utf-8")
assert 20 < len(first) < 80 and now[0] - 1e9 < 4.2 * 3600, (len(first), now[0] - 1e9)
assert all("Lesson" in p for p in first) and not any(w in "\n".join(asked) for w in ("node_modules", "private mail", "ticket", "Mailbox", "node-v24"))
assert "dump/app/node_modules/: installed" in left and "dump/Mailbox/: you asked" in left and "src7.py: the model judged" in left and d.LATER in left and "x x" not in text and "[[Left out]]" in text
runzip(str(big), *skip)  # goes on with the rest, same choice, nothing twice
second = [p for p in asked if "<document>" in p]
assert second and not set(first) & set(second) and not any("numbered list" in p for p in asked)
d.ask = lambda p, most: (asked.append(p) or "sorry, I can't", False)  # nonsense answer: keep the files
now[0] = 1e9; files = {Path(f"{i}.md"): f"{i}.md" for i in range(200)}
shop = T / "pick"; shop.mkdir(); assert len(d.pick(files, "", shop)[0]) == 200
d.time.time, d.ask = real_time, fake
print("ok")
