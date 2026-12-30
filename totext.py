"""Turn any document or picture into Markdown on this computer, so a local model can read it.

    totext FILE [--pages 1-5] [--pictures]

PDF, Word, PowerPoint, Excel, Outlook mail, EPUB, HTML, CSV, ZIP: converted by code, no model involved.
Photos and scanned PDF pages: read by the local Qwen4 server. --pictures also reads pictures inside Office files.
Not read: audio and video (the usual library sends sound to Google), and old .doc/.ppt files.
The text is saved in ~/.zerovram/text, never next to the original: that folder might be synced somewhere.
"""
import argparse, base64, hashlib, io, json, sys, urllib.error, urllib.request, zipfile
from pathlib import Path

import qwen4

OUT = qwen4.HOME / "text"
IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
OFFICE = {".docx", ".pptx", ".xlsx", ".xls", ".msg", ".epub", ".html", ".htm", ".zip"}
REFUSE = {**dict.fromkeys((".mp3", ".wav", ".m4a", ".ogg", ".flac", ".mp4", ".mov", ".mkv", ".avi", ".webm"), "Sound and video are not supported yet."),
          **dict.fromkeys((".doc", ".ppt"), "Old Office format: open it and save it as .docx, .pptx or .pdf first.")}
MAX_SCANS = 10  # pictures per run, each can take minutes on an iGPU
ASK = ("Copy out all the text in this picture exactly, as Markdown, keeping tables as tables. Write [unclear] for anything you can't read, never guess. "
       "If it is a photo, chart or drawing, then also describe what it shows in a few sentences.")


def look(img):
    """Ask the local model what is in a picture."""
    from PIL import ImageOps
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((1600, 1600))
    b = io.BytesIO(); img.save(b, "PNG")
    body = {"max_tokens": 3000, "temperature": 0, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}, {"type": "text", "text": ASK}]}]}
    r = urllib.request.Request(qwen4.URL + "/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json", "Authorization": "Bearer " + qwen4.key()})
    try:
        c = json.load(urllib.request.urlopen(r, timeout=1800))["choices"][0]
    except urllib.error.HTTPError as e:
        sys.exit(f"The model could not read the picture ({e.code}): {e.read()[:300].decode(errors='replace')}")
    except OSError:
        sys.exit("Pictures need the local model running: python qwen4.py serve")
    return c["message"]["content"].strip() + ("\n\n[cut off here, the page was too long]" if c.get("finish_reason") == "length" else "")


def pick(spec, n):
    if not spec:
        return list(range(n))
    a, _, b = spec.partition("-")
    try:
        a, b = int(a), int(b or a)
    except ValueError:
        sys.exit("--pages looks like 3 or 1-5")
    if not 1 <= a <= b or a > n:
        sys.exit(f"This file has {n} pages")
    return list(range(a - 1, min(b, n)))


def pdf(path, pages):
    import pdfplumber
    parts, scans, skipped = [], 0, []
    with pdfplumber.open(path) as d:
        for i in pick(pages, len(d.pages)):
            p = d.pages[i]
            text, how = (p.extract_text() or "").strip(), ""
            if len(text) < 40 and p.images or not text and (p.curves or p.rects or p.lines):  # a scan or a drawing
                if scans == MAX_SCANS:
                    skipped.append(i + 1); continue
                scans += 1
                print(f"Reading page {i + 1} as a picture...", file=sys.stderr, flush=True)
                text, how = look(p.to_image(resolution=150).original), " (read from a picture, may have mistakes)"
            parts.append(f"## Page {i + 1}{how}\n\n{text or '[empty page]'}")
            p.close()
    return "\n\n".join(parts), [f"Pages {skipped[0]}-{skipped[-1]} include scans that were NOT read. Run again with --pages {skipped[0]}-{skipped[-1]}."] if skipped else []


def office(path, pictures):
    from markitdown import MarkItDown
    from PIL import Image
    text, notes = MarkItDown(enable_plugins=False).convert_local(str(path)).text_content, []
    if path.suffix.lower() in (".docx", ".pptx", ".xlsx"):
        with zipfile.ZipFile(path) as z:
            media = [n for n in z.namelist() if "/media/" in n and Path(n).suffix.lower() in IMAGES]
            for n in media[:MAX_SCANS] if pictures else []:
                print(f"Reading {n}...", file=sys.stderr, flush=True)
                text += f"\n\n## Picture {Path(n).name} (read from a picture, may have mistakes)\n\n{look(Image.open(io.BytesIO(z.read(n))))}"
        left = len(media) - (min(len(media), MAX_SCANS) if pictures else 0)
        if left:
            notes.append(f"{left} pictures inside were NOT read." + ("" if pictures else " Add --pictures to read them."))
    return text, notes


def convert(path, pages=None, pictures=False):
    """(markdown, notes about anything left out)"""
    kind = path.suffix.lower()
    if kind in REFUSE:
        sys.exit(REFUSE[kind])
    if kind == ".pdf":
        return pdf(path, pages)
    if kind in IMAGES:
        from PIL import Image
        if kind in (".heic", ".heif"):
            import pillow_heif; pillow_heif.register_heif_opener()
        return look(Image.open(path)), ["Read from a picture, may have mistakes."]
    if kind in OFFICE:
        return office(path, pictures)
    raw = path.read_bytes()
    for enc in ("utf-16",) if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp1252"):
        try:
            text = raw.decode(enc)
            if "\0" not in text:
                return text, []
        except UnicodeDecodeError:
            pass
    sys.exit(f"Don't know how to read {kind or 'this kind of'} files.")


def main():
    ap = argparse.ArgumentParser(prog="totext", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path); ap.add_argument("--pages"); ap.add_argument("--pictures", action="store_true")
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    if not a.file.is_file():
        sys.exit(f"No such file: {a.file}")
    src = a.file.resolve()
    tag = hashlib.sha256(f"{src}|{src.stat().st_mtime_ns}|{a.pages}|{a.pictures}".encode()).hexdigest()[:8]
    out = OUT / f"{src.stem}-{tag}.md"
    if not out.exists():  # same file and options: keep the earlier result
        text, notes = convert(src, a.pages, a.pictures)
        OUT.mkdir(parents=True, exist_ok=True, mode=0o700)
        out.write_text("".join(f"> NOTE: {n}\n" for n in notes) + ("\n" if notes else "") + text + "\n", encoding="utf-8")
    text = out.read_text(encoding="utf-8")
    print(f"Saved to: {out.as_posix()}\n{len(text.splitlines())} lines, {len(text)} characters")
    print("\n".join(l[2:] for l in text.splitlines()[:3] if l.startswith("> NOTE: ")))


if __name__ == "__main__":
    main()
