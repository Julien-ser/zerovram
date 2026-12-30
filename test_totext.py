"""Run with the readers' Python: ~/.zerovram/readers/bin/python test_totext.py  (Windows: Scripts\\python.exe). No model needed."""
import io, os, sys, tempfile, zipfile
from pathlib import Path

T = Path(tempfile.mkdtemp()); os.environ["ZEROVRAM_HOME"] = str(T / "home")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import totext as t
from PIL import Image, ImageDraw

real, seen = t.look, []
t.look = lambda img: seen.append(img.size) or "PICTURE TEXT"


def refused(f, word):
    try:
        t.convert(f)
    except SystemExit as e:
        assert word in str(e), e
    else:
        raise AssertionError(f"{f} was accepted")


def text_pdf(lines):
    """A one-page PDF with real text, written by hand."""
    body = "BT /F1 12 Tf 50 700 Td " + " ".join(f"({l}) Tj 0 -20 Td" for l in lines) + " ET"
    objs = ["<</Type/Catalog/Pages 2 0 R>>", "<</Type/Pages/Kids[3 0 R]/Count 1>>",
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
            f"<</Length {len(body)}>>\nstream\n{body}\nendstream", "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    out, at = "%PDF-1.4\n", []
    for i, o in enumerate(objs):
        at.append(len(out)); out += f"{i + 1} 0 obj\n{o}\nendobj\n"
    x = len(out)
    return (out + f"xref\n0 6\n0000000000 65535 f \n" + "".join(f"{a:010} 00000 n \n" for a in at) + f"trailer<</Size 6/Root 1 0 R>>\nstartxref\n{x}\n%%EOF").encode()


page = Image.new("RGB", (800, 1000), "white"); ImageDraw.Draw(page).text((50, 50), "scan", fill="black")
png = io.BytesIO(); page.save(png, "PNG")

# a PDF with text never goes to the model, a scanned one does, and pages past the limit are reported
(T / "a.pdf").write_bytes(text_pdf(["Invoice number 4471 for the test company", "Total due 312.48"]))
text, notes = t.convert(T / "a.pdf"); assert "312.48" in text and not seen and not notes
page.save(T / "scan.pdf", save_all=True, append_images=[page] * 11)
text, notes = t.convert(T / "scan.pdf"); assert len(seen) == 10 and "Page 10 (read from a picture" in text and "11-12" in notes[0], notes
seen.clear(); text, _ = t.convert(T / "scan.pdf", "11-12"); assert len(seen) == 2 and "Page 12" in text and "Page 10" not in text

# pictures, iPhone ones included
import pillow_heif; pillow_heif.register_heif_opener()
for n in ("p.png", "p.jpg", "p.heic"):
    page.save(T / n); assert t.convert(T / n)[0] == "PICTURE TEXT"

# Office files: words, tables and slides come from code, pictures inside only when asked
import openpyxl, pptx
w = openpyxl.Workbook(); w.active.append(["Fund", "Share"]); w.active.append(["Broad index", 40]); w.save(T / "x.xlsx")
assert "| Broad index | 40 |" in t.convert(T / "x.xlsx")[0]
p = pptx.Presentation(); s = p.slides.add_slide(p.slide_layouts[5]); s.shapes.title.text = "Quarter plan"; png.seek(0); s.shapes.add_picture(png, 0, 0); p.save(T / "s.pptx")
seen.clear(); text, notes = t.convert(T / "s.pptx"); assert "Quarter plan" in text and "1 pictures inside were NOT read" in notes[0] and not seen
text, notes = t.convert(T / "s.pptx", pictures=True); assert "PICTURE TEXT" in text and not notes
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
with zipfile.ZipFile(T / "d.docx", "w") as z:
    z.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
    z.writestr("_rels/.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="r1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
    z.writestr("word/document.xml", f'<w:document xmlns:w="{W}"><w:body><w:p><w:r><w:t>Caf\u00e9 contract ends in May</w:t></w:r></w:p></w:body></w:document>')
assert "Caf\u00e9 contract ends in May" in t.convert(T / "d.docx")[0]

# plain text in the encodings Windows uses, and clear refusals
(T / "n.txt").write_text("d\u00e9j\u00e0", encoding="utf-16"); assert t.convert(T / "n.txt")[0] == "d\u00e9j\u00e0"
(T / "o.txt").write_bytes("d\u00e9j\u00e0".encode("cp1252")); assert t.convert(T / "o.txt")[0] == "d\u00e9j\u00e0"
for n, word in (("v.mp3", "Sound"), ("old.doc", "docx"), ("q.bin", "Don't know")):
    (T / n).write_bytes(b"\0\1\2"); refused(T / n, word)

# nothing that could send sound to Google is installed
import importlib.util
assert not importlib.util.find_spec("speech_recognition")
# with no server running, a picture gives an explanation instead of a crash
t.look = real; t.qwen4.URL = "http://127.0.0.1:1"; refused(T / "p.png", "local model running")
print("ok")
