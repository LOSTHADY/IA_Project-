"""Planche de comparaison photo / rendu pour les quatre vues : python comparaison.py -> renders/comparaison.jpg"""
import os
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = [("vue_3-4", "vue_3_4", "Vue 3/4"), ("vue_dessus", "dessus", "Vue de dessus"),
         ("vue_face", "face", "Vue de face"), ("vue_face_rapprochee", "face_rapprochee", "Vue de face rapprochée")]
H = 470
PAD = 12


def font(size):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


rows = []
for ref, ren, label in PAIRS:
    rp = os.path.join(HERE, "reference", ref + ".jpg")
    pp = os.path.join(HERE, "renders", ren + ".png")
    if not os.path.exists(pp):
        continue
    a = Image.open(rp).convert("RGB")
    b = Image.open(pp).convert("RGB")
    a = a.resize((int(a.width * H / a.height), H), Image.LANCZOS)
    b = b.resize((int(b.width * H / b.height), H), Image.LANCZOS)
    row = Image.new("RGB", (a.width + b.width + PAD, H + 40), (24, 24, 24))
    row.paste(a, (0, 40))
    row.paste(b, (a.width + PAD, 40))
    d = ImageDraw.Draw(row)
    d.text((10, 8), f"{label} : photo de référence", fill=(235, 235, 235), font=font(22))
    d.text((a.width + PAD + 10, 8), f"{label} : rendu 3D (Blender Cycles)", fill=(235, 235, 235), font=font(22))
    rows.append(row)

W = max(r.width for r in rows)
sheet = Image.new("RGB", (W, sum(r.height for r in rows) + PAD * (len(rows) - 1)), (24, 24, 24))
y = 0
for r in rows:
    sheet.paste(r, (0, y))
    y += r.height + PAD
out = os.path.join(HERE, "renders", "comparaison.jpg")
sheet.save(out, quality=90)
print(out, sheet.size)
