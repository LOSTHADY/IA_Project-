"""Annote les deux moitiés de la coupe du modèle dans le plan de jeu (rendues par le script de contrôle) :
trajet des véhicules, échelles, porche, trou, baie, porte, cale, trappes, passerelle sous le quai."""
import math
import sys
from PIL import Image, ImageDraw, ImageFont

ZD, PLAN, TILT = 7.5, 12.55, math.radians(6)
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
ORANGE, BLEU = (232, 110, 20), (30, 110, 200)


def proj(view, x, z, W, H):
    xa, xb, z0, z1 = view
    k = W / (xb - xa)
    return (x - xa) * k, H / 2 - (z - (z0 + z1) / 2) * math.cos(TILT) * k


def annoter(path, view, labels, route, out):
    im = Image.open(path).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im, "RGBA")
    f = ImageFont.truetype(F, 21)
    pts = [proj(view, x, z, W, H) for x, z in route]
    d.line(pts, fill=ORANGE + (230,), width=7, joint="curve")
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):                    # flèches le long du trajet
        L = math.hypot(bx - ax, by - ay)
        n = int(L // 260)
        for i in range(1, n + 1):
            t = i / (n + 1)
            cx, cy = ax + (bx - ax) * t, ay + (by - ay) * t
            ux, uy = (bx - ax) / L, (by - ay) / L
            d.polygon([(cx + ux * 14, cy + uy * 14), (cx - ux * 10 - uy * 11, cy - uy * 10 + ux * 11),
                       (cx - ux * 10 + uy * 11, cy - uy * 10 - ux * 11)], fill=ORANGE)
    for x, z, txt, (dx, dy), col in labels:
        px, py = proj(view, x, z, W, H)
        tx, ty = px + dx, py + dy
        bb = d.multiline_textbbox((tx, ty), txt, font=f, anchor="mm", align="center")
        d.line([(px, py), (tx, ty)], fill=col + (255,), width=3)
        d.ellipse([px - 6, py - 6, px + 6, py + 6], fill=col)
        d.rounded_rectangle([bb[0] - 9, bb[1] - 6, bb[2] + 9, bb[3] + 6], 8, fill=(255, 255, 255, 235),
                            outline=col + (255,), width=3)
        d.multiline_text((tx, ty), txt, font=f, fill=(25, 25, 25), anchor="mm", align="center")
    im.save(out)
    return im


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "/tmp/v5"
    dst = sys.argv[2] if len(sys.argv) > 2 else "coupe_plan_de_jeu.jpg"
    vo, ve = (-62.0, 14.0, -1.5, 22.0), (12.0, 88.0, -1.5, 22.0)
    zv = ZD + 0.9
    B, O = BLEU, ORANGE
    lo = [(-50, ZD + 0.3, "Pont sur chevalets\n(à plat, 4,4 m de large)", (-90, 165), O),
          (-37.06, ZD + 2.5, "Échelle de bois\nquai → porche", (-230, -20), B),
          (-36.0, ZD + 5.45, "Porche +5,4 m", (-260, -40), B),
          (-35.85, ZD + 9.0, "Échelle de fer\nporche → faîtage", (-250, -60), B),
          (-35.1, ZD + 3.4, "Grande porte\n4 × 4,8 m", (150, 30), O),
          (-20.0, ZD + 11.4, "Toit des halles : on marche sur le faîtage (+11,4 m)", (0, -40), B),
          (-3.64, ZD + 8.5, "Trou du toit + échelle clouée\nsur la ferme (sol → faîtage)", (-260, 30), B),
          (-38.5, ZD, "Trappe", (-110, 110), B),
          (-20.0, 4.0, "Passerelle sous le quai (+4 m)", (0, 70), B),
          (-40.7, 2.8, "Échelle\nde la plage", (-60, 85), B)]
    le = [(28.2, ZD + 3.5, "Baie 4 × 4 m\n(cloison halle B / chaufferie)", (-200, -60), O),
          (33.0, ZD + 10.8, "Toit de la chaufferie", (-60, -60), B),
          (37.8, ZD + 1.6, "Porte coulissante\n4 × 2,8 m", (-210, 40), O),
          (38.3, ZD + 3.1, "Auvent +3,1 m\n(on y saute)", (170, -40), B),
          (38.4, ZD + 7.0, "Échelle à crinoline\nauvent → toit", (190, -60), B),
          (39.3, ZD, "Trappe", (110, 110), B),
          (62.0, ZD - 0.15 * 21.5, "Cale de halage 15 %\njusqu'au banc de sable (+1 m)", (60, -150), O),
          (24.0, 4.0, "Passerelle sous le quai (+4 m)", (0, 70), B)]
    ro = [(-60.0, zv), (14.0, zv)]
    re = [(12.0, zv), (40.5, zv), (83.8, 1.0 + 0.9)]
    a = annoter(f"{src}/o2.png", vo, lo, ro, f"{src}/o2_annot.png")
    b = annoter(f"{src}/e2.png", ve, le, re, f"{src}/e2_annot.png")
    W = a.size[0]
    ft = ImageFont.truetype(FB, 34)
    fs = ImageFont.truetype(F, 22)
    head = 120
    out = Image.new("RGB", (W, a.size[1] + b.size[1] + head + 20), (245, 245, 242))
    d = ImageDraw.Draw(out)
    d.text((30, 18), "Conserverie — coupe du modèle dans le plan de jeu (y = 12,55 m, l'axe des halles)", font=ft,
           fill=(20, 20, 20))
    d.line([(30, 84), (90, 84)], fill=ORANGE, width=7)
    t1 = "trajet des véhicules (ouest → est)"
    d.text((100, 72), t1, font=fs, fill=(40, 40, 40))
    x2 = 100 + d.textlength(t1, font=fs) + 40
    d.ellipse([x2, 76, x2 + 16, 92], fill=BLEU)
    d.text((x2 + 26, 72), "échelles et chemins secondaires (toutes les échelles sont de profil)", font=fs,
           fill=(40, 40, 40))
    out.paste(a, (0, head))
    out.paste(b, (0, head + a.size[1] + 20))
    out.save(dst)
    print(dst, out.size)
