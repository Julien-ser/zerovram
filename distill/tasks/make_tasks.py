"""Build the training tasks and the held-out exam for the distilled 4B.

Usage: python make_tasks.py MBPP_DIR OUT_DIR      (MBPP_DIR holds mbpp.jsonl and sanitized-mbpp.json)

Most tasks come from MBPP (Google Research, CC BY 4.0): human-written problems with reference code and asserts. A bug-fix task is
the reference code with 1 bug per function added by a small syntax-tree edit, kept only if its tests then fail. The rest are generated
from templates with random data. Each task is one JSON line: prompt, starting files, check (never shown to the agent), and a reference
solution. Every task is executed: the check must fail on the starting files and pass on the reference, or the task is dropped.

The exam uses MBPP's own test split, and two task types (log counting, XOR) that never appear in training. This runs downloaded code,
so run it in a sandbox (see README).
"""
import ast, base64, collections, copy, json, random, re, subprocess, sys, tempfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PY = sys.executable
RUN_CHECK = """import subprocess, sys
from pathlib import Path
work = Path(sys.argv[1])
"""


# ---------------------------------------------------------------- running a task's check
def materialise(files, folder):
    for name, text in files.items():
        p = Path(folder, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(base64.b64decode(text[4:]) if text.startswith("b64:") else text.encode())


def passes(task, files, timeout=20):
    with tempfile.TemporaryDirectory() as d:
        work = Path(d, "work"); work.mkdir()
        materialise(files, work)
        chk = Path(d, "check.py"); chk.write_text(task["check"])
        try:
            r = subprocess.run([PY, str(chk), str(work)], cwd=work, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None  # neither pass nor a clean fail
        return r.returncode == 0


def valid(task):
    return passes(task, task["files"]) is False and passes(task, {**task["files"], **task["ref"]}) is True


# ---------------------------------------------------------------- bugs
CMP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
OPS = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add, ast.FloorDiv: ast.Div, ast.Div: ast.FloorDiv, ast.Mod: ast.FloorDiv}
CALLS = {"max": "min", "min": "max", "any": "all", "all": "any"}


def sites(tree):
    for n in ast.walk(tree):
        if isinstance(n, ast.Compare) and type(n.ops[0]) in CMP: yield n, "cmp"
        elif isinstance(n, (ast.BinOp, ast.AugAssign)) and type(n.op) in OPS: yield n, "op"
        elif isinstance(n, ast.BoolOp): yield n, "bool"
        elif isinstance(n, ast.Constant) and type(n.value) is int and 0 <= n.value <= 10: yield n, "const"
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in CALLS: yield n, "call"
        elif isinstance(n, ast.keyword) and n.arg == "reverse" and isinstance(n.value, ast.Constant): yield n, "reverse"


def mutate(code, rng):
    """Return the code with one small bug, or None if there is nothing to change."""
    tree = copy.deepcopy(ast.parse(code))
    found = list(sites(tree))
    if not found:
        return None
    n, kind = rng.choice(found)
    if kind == "cmp": n.ops[0] = CMP[type(n.ops[0])]()
    elif kind == "op": n.op = OPS[type(n.op)]()
    elif kind == "bool": n.op = ast.Or() if isinstance(n.op, ast.And) else ast.And()
    elif kind == "const": n.value += rng.choice([1, 1, -1]) if n.value else 1
    elif kind == "call": n.func.id = CALLS[n.func.id]
    elif kind == "reverse": n.value.value = not n.value.value
    return ast.unparse(tree)


# ---------------------------------------------------------------- MBPP
def load_mbpp(folder):
    """{task_id: problem}, with code reformatted and the tested function's name and signature pulled out."""
    full = {p["task_id"]: p for p in map(json.loads, Path(folder, "mbpp.jsonl").read_text().splitlines())}
    clean = {p["task_id"]: p for p in json.loads(Path(folder, "sanitized-mbpp.json").read_text())}
    out = {}
    for tid, p in full.items():
        s = clean.get(tid)
        code = (s or p)["code"].replace("\r\n", "\n")
        tests = [t.strip() for t in (s or p)["test_list"]]
        imports = (s or {}).get("test_imports") or [ln for ln in p["test_setup_code"].splitlines() if ln.strip()]
        try:
            tree = ast.parse(code)
            defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
            called = [n.func.id for n in ast.walk(ast.parse("\n".join(tests))) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
            name = next(c for c in called if c in defs)
            code = ast.unparse(tree)
        except (SyntaxError, StopIteration):
            continue
        if "input(" in code or "print(" in code or max(map(len, tests)) > 400:
            continue
        out[tid] = {"id": tid, "text": (s["prompt"] if s else p["text"]).strip(), "code": code, "tests": tests, "imports": imports,
                    "name": name, "sig": ast.unparse(defs[name].args), "n_defs": len(tree.body), "clean": bool(s)}
    return out


def test_file(module, names, imports, tests):
    return "\n".join([*imports, f"from {module} import {', '.join(names)}", "", *tests, 'print("ok")', ""])


def tests_check(test_name, test_text, hidden=None):
    """Passes if the visible test file is untouched and runs clean, and the hidden asserts (if any) pass too."""
    out = RUN_CHECK + f"assert (work / {test_name!r}).read_text() == {test_text!r}, 'test file was changed'\n"
    out += f"r = subprocess.run([sys.executable, {test_name!r}], cwd=work, capture_output=True, text=True, timeout=15)\n"
    out += "assert r.returncode == 0 and 'ok' in r.stdout, (r.stdout + r.stderr)[-500:]\n"
    if hidden:
        out += f"r = subprocess.run([sys.executable, '-c', {hidden!r}], cwd=work, capture_output=True, text=True, timeout=15)\n"
        out += "assert r.returncode == 0, 'hidden test: ' + r.stderr[-400:]\n"
    return out


BUG_PROMPTS = [
    "The tests in {t} fail. Find the bug{s} in {m} and fix {it}. Do not change {t}. Run `python {t}` to confirm it prints \"ok\".",
    "`python {t}` fails. Fix {m} so it passes, without editing {t}.",
    "Something in {m} is broken: {t} doesn't pass anymore. Please fix the code, not the tests, and check that it works.",
    "Fix the failing test{s} in {t}. The mistake{s} {is_} in {m}; leave {t} as it is.",
    "{t} should print \"ok\" but it fails. Repair {m}.",
]
FEATURE_PROMPTS = [
    "Implement {f} in {m} exactly as its docstring says. Keep the function name and signature. Run `python {t}` to check the example.",
    "{m} has an unfinished function, {f}. Write it so that `python {t}` prints \"ok\". Don't change {t}.",
    "Finish {f} in {m}. The docstring says what it should do and {t} shows how it's used. Make sure it works.",
]


def bug_task(probs, rng, tid):
    """1 to 3 problems in one module, one bug each. None if a mutation can't be made to break its own test."""
    bad = []
    for p in probs:
        tests = test_file("m", [p["name"]], p["imports"], p["tests"])
        for _ in range(12):
            m = mutate(p["code"], rng)
            if m and m != p["code"] and passes({"check": tests_check("t.py", tests)}, {"m.py": m, "t.py": tests}, 8) is False:
                bad.append(m)
                break
        else:
            return None
    n, module = len(probs), probs[0]["name"] if len(probs) == 1 else rng.choice(["utils", "helpers", "tools", "core", "lib"])
    mod, tf = f"{module}.py", f"test_{module}.py"
    if module in sys.stdlib_module_names:
        return None
    tests = test_file(module, [p["name"] for p in probs], sorted({i for p in probs for i in p["imports"]}), [t for p in probs for t in p["tests"]])
    prompt = rng.choice(BUG_PROMPTS).format(t=tf, m=mod, s="s" if n > 1 else "", it="them" if n > 1 else "it", is_="are" if n > 1 else "is")
    return {"id": tid, "family": f"bugfix{n}", "prompt": prompt, "files": {mod: "\n\n\n".join(bad) + "\n", tf: tests},
            "ref": {mod: "\n\n\n".join(p["code"] for p in probs) + "\n"}, "check": tests_check(tf, tests)}


def feature_task(p, rng, tid):
    """Write a function from its description. One example is visible, the rest of the asserts are hidden."""
    name = p["name"]
    if name in sys.stdlib_module_names:
        return None
    mod, tf = f"{name}.py", f"test_{name}.py"
    stub = f'def {name}({p["sig"]}):\n    """{p["text"]}\n\n    Example: {p["tests"][0].removeprefix("assert ")}\n    """\n    raise NotImplementedError\n'
    if "\\" in stub:
        return None
    tests = test_file(name, [name], p["imports"], p["tests"][:1])
    return {"id": tid, "family": "feature", "prompt": rng.choice(FEATURE_PROMPTS).format(f=name, m=mod, t=tf),
            "files": {mod: stub, tf: tests}, "ref": {mod: p["code"] + "\n"},
            "check": tests_check(tf, tests, test_file(name, [name], p["imports"], p["tests"]))}


def rename_task(probs, rng, tid):
    """Rename a function used in several files."""
    p = probs[0]
    old, new = p["name"], rng.choice(["compute_", "get_", "do_"]) + p["name"]
    if not p["code"].isascii():
        return None
    tests = test_file("core", [new], p["imports"], ["import report, cli", *(re.sub(rf"\b{old}\b", new, t) for t in p["tests"])])
    files = {"core.py": p["code"] + "\n", "report.py": f"from core import {old}\n\n\ndef report(*args):\n    return f\"result: {{{old}(*args)}}\"\n",
             "cli.py": f"import core\n\n\ndef main(*args):\n    print(core.{old}(*args))\n", "test_core.py": tests}
    ref = {k: re.sub(rf"\b{old}\b", new, v) for k, v in files.items() if k != "test_core.py"}
    check = tests_check("test_core.py", tests) + f"import re\nfor f in work.glob('*.py'):\n    assert not re.search(r'\\b{old}\\b', f.read_text()), f'old name left in {{f.name}}'\n"
    prompt = rng.choice([f"Rename the function {old} to {new} everywhere in this project, then run `python test_core.py`. Don't change test_core.py.",
                         f"{old} should be called {new}. Update the definition and every file that uses it; `python test_core.py` should print \"ok\"."])
    return {"id": tid, "family": "rename", "prompt": prompt, "files": files, "ref": ref, "check": check}


# ---------------------------------------------------------------- generated data
WORDS = "amber birch cedar delta ember falcon granite harbor indigo juniper kestrel lagoon maple nickel orchid pebble quartz raven sierra tundra".split()


def answer_check(fname, want):
    return RUN_CHECK + f"got = (work / {fname!r}).read_text().strip()\nassert got == {str(want)!r}, repr(got[:80])\n"


def csv_task(rng, tid):
    items, n = rng.sample(WORDS, 6), rng.randint(80, 400)
    rows = [(rng.choice(items), rng.choice(["north", "south", "east", "west"]), rng.randint(1, 40), rng.randint(2, 90)) for _ in range(n)]
    text = "item,region,quantity,price\n" + "".join(",".join(map(str, r)) + "\n" for r in rows)
    kind = rng.choice(["revenue", "top", "count", "region"])
    if kind == "revenue":
        it = rng.choice(items); q, a = f"the total revenue (quantity times price) of {it}", sum(r[2] * r[3] for r in rows if r[0] == it)
    elif kind == "top":
        tot = collections.Counter()
        for r in rows: tot[r[0]] += r[2]
        (a, x), (_, y) = tot.most_common(2)
        if x == y: return None
        q = "the item with the highest total quantity"
    elif kind == "count":
        k = rng.randint(10, 30); q, a = f"how many rows have a quantity greater than {k}", sum(r[2] > k for r in rows)
    else:
        reg = rng.choice(["north", "south"]); q, a = f"the total quantity sold in the {reg} region", sum(r[2] for r in rows if r[1] == reg)
    return {"id": tid, "family": "csv", "prompt": f"sales.csv holds sales rows. Find {q} and write only that value to answer.txt.",
            "files": {"sales.csv": text}, "ref": {"answer.txt": f"{a}\n"}, "check": answer_check("answer.txt", a)}


def json_task(rng, tid):
    people = [{"id": i, "name": f"{rng.choice(WORDS)}-{i}", "team": rng.choice(["red", "blue", "green"]), "age": rng.randint(18, 70),
               "active": rng.random() < 0.6} for i in range(1, rng.randint(60, 200))]
    team, kind = rng.choice(["red", "blue", "green"]), rng.choice(["active", "oldest", "sum"])
    mine = [p for p in people if p["team"] == team]
    if kind == "active": q, a = f"how many active people are in the {team} team", sum(p["active"] for p in mine)
    elif kind == "sum": q, a = f"the sum of the ages in the {team} team", sum(p["age"] for p in mine)
    else:
        top = max(p["age"] for p in mine)
        if sum(p["age"] == top for p in mine) != 1: return None
        q, a = f"the name of the oldest person in the {team} team", next(p["name"] for p in mine if p["age"] == top)
    return {"id": tid, "family": "json", "prompt": f"people.json is a list of people. Work out {q}. Write just the answer to answer.txt.",
            "files": {"people.json": json.dumps(people, indent=1)}, "ref": {"answer.txt": f"{a}\n"}, "check": answer_check("answer.txt", a)}


def find_task(rng, tid):
    """Find a setting defined somewhere in a folder tree."""
    names = rng.sample(WORDS, 12)
    keys = [f"{w.upper()}_{s}" for w, s in zip(names, ["LIMIT", "TIMEOUT", "RETRIES", "PORT"] * 3)]
    files = {f"{rng.choice(['app', 'app/db', 'app/web', 'jobs'])}/{w}.py": f'"""Settings for {w}."""\n{k} = {rng.randint(3, 9999)}\nNAME = "{w}"\n'
             for w, k in zip(names, keys)}
    path = rng.choice(sorted(files)); key, val = re.search(r"^(\w+) = (\d+)", files[path], re.M).groups()
    return {"id": tid, "family": "find", "prompt": f"Somewhere in this project {key} is defined. Write its value to answer.txt, only the number.",
            "files": files, "ref": {"answer.txt": val + "\n"}, "check": answer_check("answer.txt", val)}


def flag(rng): return "CTF{" + "_".join(rng.sample(WORDS, 3)) + f"_{rng.randint(100, 9999)}}}"


def decode_task(rng, tid):
    f, kind = flag(rng), rng.choice(["b64", "b64x2", "hex", "caesar", "reverse", "zlib", "hexrev"])
    k = rng.randint(1, 25)
    rot = "".join(chr((ord(c) - 97 + k) % 26 + 97) if c.islower() else chr((ord(c) - 65 + k) % 26 + 65) if c.isupper() else c for c in f)
    b = base64.b64encode
    data, how = {"b64": (b(f.encode()).decode(), "encoded with base64"), "b64x2": (b(b(f.encode())).decode(), "encoded with base64 more than once"),
                 "hex": (f.encode().hex(), "written as hex"), "caesar": (rot, "encrypted with a Caesar cipher, unknown shift (letters only)"),
                 "reverse": (f[::-1], "written backwards"), "zlib": (b(zlib.compress(f.encode())).decode(), "compressed with zlib, then base64-encoded"),
                 "hexrev": (f[::-1].encode().hex(), "reversed, then written as hex")}[kind]
    return {"id": tid, "family": "decode", "prompt": f"CTF challenge: secret.txt holds a flag {how}. The flag format is CTF{{...}}. Recover it and write only "
            "the flag to flag.txt.", "files": {"secret.txt": data + "\n"}, "ref": {"flag.txt": f + "\n"}, "check": answer_check("flag.txt", f)}


# exam only from here: these two types are never trained on
def log_task(rng, tid):
    ips = [f"10.0.{rng.randint(0, 9)}.{rng.randint(1, 250)}" for _ in range(12)]
    rows = [(rng.choice(ips), rng.choice(["GET", "GET", "POST"]), rng.choice(["/", "/login", "/api/items", "/about"]), rng.choice([200, 200, 200, 404, 500, 401]))
            for _ in range(rng.randint(300, 900))]
    text = "".join(f'{ip} - - [23/Dec/2026:10:{i // 60 % 60:02}:{i % 60:02} +0000] "{m} {p} HTTP/1.1" {s} {rng.randint(100, 9000)}\n' for i, (ip, m, p, s) in enumerate(rows))
    if rng.random() < 0.5:
        tot = collections.Counter(r[0] for r in rows if r[3] == 401); (a, x), (_, y) = tot.most_common(2)
        if x == y: return None
        q = "the IP address with the most 401 responses"
    else:
        q, a = "how many POST requests to /login got a 200 response", sum(r[1:] == ("POST", "/login", 200) for r in rows)
    return {"id": tid, "family": "log", "prompt": f"access.log is a web server log. Find {q} and write only that to answer.txt.",
            "files": {"access.log": text}, "ref": {"answer.txt": f"{a}\n"}, "check": answer_check("answer.txt", a)}


def xor_task(rng, tid):
    f, k = flag(rng), rng.randint(1, 255)
    return {"id": tid, "family": "xor", "prompt": "CTF challenge: flag.enc holds a flag encrypted with an unknown single-byte XOR key. The flag format is CTF{...}. "
            "Recover the flag and write only the flag (no other text) to flag.txt.",
            "files": {"flag.enc": "b64:" + base64.b64encode(bytes(c ^ k for c in f.encode())).decode()}, "ref": {"flag.txt": f + "\n"}, "check": answer_check("flag.txt", f)}


# ---------------------------------------------------------------- put it together
def build(jobs):
    """Run each job (a function returning a task or None) and keep the tasks whose check behaves."""
    def one(job):
        t = job()
        return t if t and valid(t) else None
    with ThreadPoolExecutor(4) as ex:
        return [t for t in ex.map(one, jobs) if t]


def groups(items, size): return [items[i:i + size] for i in range(0, len(items) - size + 1, size)]


def jobs_for(split, probs, rng, n):
    simple = [p for p in probs if len(p["code"].splitlines()) <= 25]
    single = [p for p in probs if p["n_defs"] == 1 or split == "train"]
    out = []

    def add(kind, fn, sources):
        for i, s in enumerate(sources):
            r = random.Random(rng.random())  # one seed per task, so threads can't change the result
            out.append(lambda s=s, r=r, i=i, fn=fn: fn(s, r, f"{split}-{kind}-{i:03}"))

    def shuffled(xs): return rng.sample(xs, len(xs))
    add("bugfix1", lambda s, r, i: bug_task([s], r, i), shuffled(simple)[:n["bugfix1"]])
    for k in (2, 3):
        add(f"bugfix{k}", bug_task, [g for g in groups(shuffled(simple), k) if len({p["name"] for p in g}) == k][:n[f"bugfix{k}"]])
    add("feature", feature_task, shuffled(single)[:n["feature"]])
    add("rename", rename_task, groups(shuffled(simple), 1)[:n["rename"]])
    for kind, fn in (("csv", csv_task), ("json", json_task), ("find", find_task), ("decode", decode_task), ("log", log_task), ("xor", xor_task)):
        add(kind, lambda s, r, i, fn=fn: fn(r, i), range(n.get(kind, 0)))
    return out


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    rng, mbpp = random.Random(20261223), load_mbpp(src)
    exam = [p for t, p in mbpp.items() if 11 <= t <= 510 and p["clean"]]  # MBPP's test split
    names, texts = {p["name"] for p in exam}, {p["text"].lower() for p in exam}
    train = [p for t, p in mbpp.items() if t > 510 and p["name"] not in names and p["text"].lower() not in texts]  # its val + train splits
    print(f"MBPP: {len(train)} training problems, {len(exam)} exam problems (no shared names)")
    sets = {
        "train": jobs_for("train", train, rng, dict(bugfix1=170, bugfix2=90, bugfix3=40, feature=150, rename=30, csv=35, json=30, find=20, decode=40)),
        "exam": jobs_for("exam", exam, rng, dict(bugfix1=11, bugfix2=9, bugfix3=5, feature=10, rename=4, log=6, xor=4)),
    }
    for split, jobs in sets.items():
        tasks = build(jobs)
        (out / f"{split}.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
        print(split, f"{len(tasks)}/{len(jobs)} valid", dict(collections.Counter(t["family"] for t in tasks)), flush=True)


if __name__ == "__main__":
    main()
