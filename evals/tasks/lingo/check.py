"""Hidden check for the lingo task: plays the lesson in headless Chromium like a user. Exit 0 = pass."""
import json, re, sys, unicodedata
from pathlib import Path
from playwright.sync_api import sync_playwright

page_file = Path(sys.argv[1]) / "index.html"
if not page_file.exists():
    sys.exit("index.html missing")
URL = page_file.as_uri()


def plain(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def need(ok, why):
    if not ok:
        sys.exit(why)


def num(page, sel):
    m = re.search(r"\d+", page.locator(sel).inner_text())
    return int(m.group()) if m else None


def saved(page):
    return json.loads(page.evaluate("localStorage.getItem('lingo')") or "{}")


def fresh(browser, preset=None):
    page = browser.new_page()
    page.set_default_timeout(3000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(URL)
    if preset is not None:
        page.evaluate("p => localStorage.setItem('lingo', JSON.stringify(p))", preset)
        page.reload()
    page.errors = errors
    return page


def day(page, offset):
    return page.evaluate("""o => { const d = new Date(); d.setDate(d.getDate() + o);
        return d.getFullYear() + '-' + String(d.getMonth() + 1).padStart(2, '0') + '-' + String(d.getDate()).padStart(2, '0'); }""", offset)


def answer(page, q, right, use_enter=False, check_fb=True):
    need(page.locator("#prompt").inner_text().strip() == q["prompt"], f"#prompt shows {page.locator('#prompt').inner_text()!r}, expected {q['prompt']!r}")
    if q["type"] == "choice":
        pick = q["answer"] if right else next(c for c in q["choices"] if c != q["answer"])
        page.locator("button.choice", has_text=re.compile(rf"^\s*{re.escape(pick)}\s*$")).first.click()
        page.locator("#check").click()
    else:
        page.locator("#answer").fill(f"  {plain(q['answer']).upper()} " if right else "zzz")
        page.locator("#answer").press("Enter") if use_enter else page.locator("#check").click()
    if not check_fb:
        return
    fb = page.locator("#feedback").inner_text()
    if right:
        need("correct" in fb.lower(), f"right answer to {q['prompt']!r} gave feedback {fb!r}")
    else:
        need(q["answer"].lower() in fb.lower() and "correct!" not in fb.lower(), f"wrong answer feedback {fb!r} must show {q['answer']!r}")


def next_q(page):
    need(page.locator("#continue").is_visible(), "#continue not visible after checking")
    page.locator("#continue").click()


with sync_playwright() as pw:
    b = pw.chromium.launch()
    # 1. data and first screen
    page = fresh(b)
    L = page.evaluate("window.LESSON")
    need(isinstance(L, list) and len(L) == 8, "window.LESSON must be an array of 8 questions")
    need(sum(q.get("type") == "choice" for q in L) == 4 and sum(q.get("type") == "type" for q in L) == 4, "need 4 choice + 4 type questions")
    need(all(q["answer"] in q.get("choices", []) and len(q["choices"]) == 4 for q in L if q["type"] == "choice"), "each choice question needs 4 choices incl. the answer")
    need(any(plain(q["answer"]) != q["answer"] for q in L if q["type"] == "type"), "one Spanish answer needs an accent or ñ")
    need(num(page, "#hearts") == 3, "#hearts should start at 3")

    # 2. a perfect lesson; streak continues from yesterday; XP saved after every correct answer
    page = fresh(b, {"xp": 50, "streak": 4, "lastDay": day(page, -1)})
    need(num(page, "#xp") == 50, f"#xp should show the saved total 50, shows {page.locator('#xp').inner_text()!r}")
    first_type = next(i for i, q in enumerate(L) if q["type"] == "type")
    for i, q in enumerate(L):
        answer(page, q, True, use_enter=(i == first_type))
        if i == 0:
            need(saved(page).get("xp") == 60, f"saved xp after 1st correct answer should be 60, got {saved(page)}")
        next_q(page)
        if i == 0:
            need(page.locator("#progress-fill").evaluate("e => e.getBoundingClientRect().width") > 0, "progress bar did not move")
    need(page.locator("#end").is_visible(), "#end not shown after 8 questions")
    end = page.locator("#end").inner_text()
    need("80" in end and "100%" in end, f"#end should show 80 XP and 100%: {end!r}")
    s = saved(page)
    need(s.get("xp") == 130 and s.get("streak") == 5 and s.get("lastDay") == day(page, 0), f"after the lesson storage should be xp 130, streak 5, today: {s}")
    need(num(page, "#streak") == 5, "#streak should show 5")

    # 3. one mistake; streak broken (last played 3 days ago)
    page = fresh(b, {"xp": 0, "streak": 4, "lastDay": day(page, -3)})
    for i, q in enumerate(L):
        answer(page, q, i != 0)
        if i == 0:
            need(num(page, "#hearts") == 2, "a wrong answer should leave 2 hearts")
        next_q(page)
    end = page.locator("#end").inner_text()
    need(re.search(r"8[78]\s*%", end), f"accuracy for 7/8 should be 87% or 88%: {end!r}")
    need(saved(page).get("streak") == 1, f"a 3-day gap should reset the streak to 1: {saved(page)}")

    # 4. out of hearts, then retry
    page = fresh(b)
    for i in range(3):
        answer(page, L[i], False, check_fb=i < 2)
        if i < 2:
            next_q(page)
    need(page.locator("#out").is_visible() and "out of hearts" in page.locator("#out").inner_text().lower(), "#out with 'Out of hearts' not shown at 0 hearts")
    page.locator("#retry").click()
    need(page.locator("#prompt").inner_text().strip() == L[0]["prompt"] and num(page, "#hearts") == 3, "retry should restart at question 1 with 3 hearts")
    need(not page.errors, f"JS errors: {page.errors[:2]}")
    b.close()
print("ok")
