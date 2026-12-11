"""
Gabarits d'élévation de la halle A (le hangar à porte de grange) pour faire peindre les textures par une IA.

    python textures_ia/gabarits.py      ->  textures_ia/gabarit_*.png  +  textures_ia/projection.json

Chaque gabarit est une vue strictement orthogonale d'une face, aux cotes exactes du modèle :
la zone grise est la face à peindre, les ouvertures sont à leur place réelle. projection.json donne,
pour chaque gabarit, le rectangle en pixels et les coordonnées monde correspondantes, ce qui permet de
reprojeter l'image peinte sur la face (les fenêtres peintes tombent sur les fenêtres du modèle).
"""
import json
import os
import cairocffi as cairo

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1536, 1024
MARGIN = 40

# cotes de la halle A (identiques à build_conserverie.py)
XA0, XA1, Y0, Y1 = -35.1, -7.6, 5.1, 20.0
EAVE, RIDGE = 7.0, 11.4
OV = 0.5


def xm(zx):
    return (zx / 1.6 - 597) / 13.2


LO, UP = (0.95, 2.6), (5.0, 6.6)
FRONT = ([(xm(a), xm(b), *LO, "win", 2, 3) for a, b in ((318, 350), (388, 420), (447, 480), (560, 590), (593, 625), (628, 655))]
         + [(xm(482), xm(505), *LO, "board", 0, 0), (xm(722), xm(775), 0.02, 2.3, "door", 0, 0)]
         + [(xm(a), xm(b), *UP, "win", 2, 3) for a, b in ((445, 475), (480, 510), (515, 545), (650, 680), (683, 713), (716, 746),
                                                         (749, 775))])
BACK = [(XA0 + 3 + k * 4.2, XA0 + 4.4 + k * 4.2, 5.0, 6.4, "win", 3, 4) for k in range(6)]
GABLE = [(10.5, 14.5, 0.0, 4.8, "barn", 0, 0), (12.1, 13.1, 9.0, 10.0, "win", 2, 2),
         (6.6, 10.4, 0.0, 4.9, "leaf", 0, 0), (14.6, 18.4, 0.0, 4.9, "leaf", 0, 0)]

WALL = (0.81, 0.81, 0.81)
BATTEN = (0.69, 0.69, 0.69)
GLASS = (0.23, 0.23, 0.23)
FRAME = (0.97, 0.97, 0.97)
WOOD = (0.62, 0.6, 0.57)
INK = (0.08, 0.08, 0.08)


class Sheet:
    """Une face : u (gauche -> droite) et v (bas -> haut) en mètres, placés au mieux dans le canevas."""

    def __init__(self, name, u0, u1, v0, v1):
        self.name, self.u0, self.u1, self.v0, self.v1 = name, u0, u1, v0, v1
        s = min((W - 2 * MARGIN) / abs(u1 - u0), (H - 2 * MARGIN) / (v1 - v0))
        self.s = s
        self.px0 = (W - abs(u1 - u0) * s) / 2
        self.py1 = (H + (v1 - v0) * s) / 2
        self.ouv = []
        self.surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
        self.c = cairo.Context(self.surf)
        self.c.set_source_rgb(1, 1, 1)
        self.c.paint()

    def P(self, u, v):
        k = (u - self.u0) / (self.u1 - self.u0)
        return self.px0 + k * abs(self.u1 - self.u0) * self.s, self.py1 - (v - self.v0) * self.s

    def rect(self, u0, u1, v0, v1, fill=None, stroke=None, lw=1.0):
        (x0, y0), (x1, y1) = self.P(u0, v1), self.P(u1, v0)
        self.c.rectangle(min(x0, x1), y0, abs(x1 - x0), y1 - y0)
        self._paint(fill, stroke, lw)

    def poly(self, pts, fill=None, stroke=None, lw=1.0):
        self.c.move_to(*self.P(*pts[0]))
        for p in pts[1:]:
            self.c.line_to(*self.P(*p))
        self.c.close_path()
        self._paint(fill, stroke, lw)

    def line(self, a, b, col, lw=1.0):
        self.c.move_to(*self.P(*a))
        self.c.line_to(*self.P(*b))
        self.c.set_source_rgb(*col)
        self.c.set_line_width(lw)
        self.c.stroke()

    def _paint(self, fill, stroke, lw):
        if fill:
            self.c.set_source_rgb(*fill)
            self.c.fill_preserve() if stroke else self.c.fill()
        if stroke:
            self.c.set_source_rgb(*stroke)
            self.c.set_line_width(lw)
            self.c.stroke()

    def battens(self, u0, u1, v0, v1_of_u, step=0.28):
        u = min(u0, u1) + step
        while u < max(u0, u1) - 0.05:
            self.line((u, v0), (u, v1_of_u(u)), BATTEN, max(1.0, 0.05 * self.s))
            u += step

    def opening(self, o):
        u0, u1, v0, v1, kind, nx, ny = o
        (a0, b0), (a1, b1) = self.P(u0, v1), self.P(u1, v0)
        self.ouv.append([round(min(a0, a1), 1), round(b0, 1), round(max(a0, a1), 1), round(b1, 1), kind])
        if kind in ("win",):
            self.rect(u0 - 0.07, u1 + 0.07, v0 - 0.07, v1 + 0.07, fill=FRAME)
            self.rect(u0, u1, v0, v1, fill=GLASS)
            for i in range(1, nx):
                uu = u0 + (u1 - u0) * i / nx
                self.line((uu, v0), (uu, v1), FRAME, max(1.5, 0.04 * self.s))
            for j in range(1, ny):
                vv = v0 + (v1 - v0) * j / ny
                self.line((u0, vv), (u1, vv), FRAME, max(1.5, 0.04 * self.s))
        elif kind == "board":
            self.rect(u0 - 0.07, u1 + 0.07, v0 - 0.07, v1 + 0.07, fill=FRAME)
            self.rect(u0, u1, v0, v1, fill=WOOD)
            u = u0 + 0.18
            while u < u1:
                self.line((u, v0), (u, v1), (0.45, 0.43, 0.4), 1.5)
                u += 0.18
        elif kind in ("door", "leaf"):
            self.rect(u0, u1, v0, v1, fill=WOOD, stroke=INK, lw=2)
            n = 2 if kind == "door" and (u1 - u0) > 1.4 else 1
            for k in range(n):
                a = u0 + (u1 - u0) * k / n
                b = a + (u1 - u0) / n
                u = a + 0.2
                while u < b - 0.05:
                    self.line((u, v0), (u, v1), (0.5, 0.48, 0.45), 1.2)
                    u += 0.2
                for vv in (v0 + 0.3, v1 - 0.3):
                    self.line((a, vv), (b, vv), INK, 2)
                self.line((a, v0 + 0.3), (b, v1 - 0.3), INK, 2)       # écharpe en Z
            if n == 2:
                self.line(((u0 + u1) / 2, v0), ((u0 + u1) / 2, v1), INK, 2)
        elif kind == "barn":
            self.rect(u0, u1, v0, v1, fill=(0.12, 0.12, 0.12), stroke=INK, lw=2)

    def save(self):
        path = os.path.join(HERE, f"gabarit_{self.name}.png")
        self.surf.write_to_png(path)
        (x0, y0), (x1, y1) = self.P(self.u0, self.v1), self.P(self.u1, self.v0)
        return {"image": os.path.basename(path), "taille": [W, H],
                "rect_px": [round(min(x0, x1), 1), round(y0, 1), round(max(x0, x1), 1), round(y1, 1)],
                "u": [self.u0, self.u1], "v": [self.v0, self.v1], "ouvertures_px": self.ouv}


def wall_face(name, u0, u1, openings):
    sh = Sheet(name, u0, u1, 0.0, EAVE)
    sh.rect(min(u0, u1), max(u0, u1), 0.0, EAVE, fill=WALL)
    sh.battens(u0, u1, 0.0, lambda u: EAVE)
    for o in openings:
        sh.opening(o)
    sh.rect(min(u0, u1), max(u0, u1), 0.0, EAVE, stroke=INK, lw=3)
    return sh


mapping = {}
# 1. façade sud (côté eau) : x de gauche à droite
sh = wall_face("facade_sud", XA0, XA1, FRONT)
mapping["facade_sud"] = dict(sh.save(), face="mur y = 5,1 (sud)", axe_u="x monde", axe_v="z au-dessus du quai")
# 2. façade nord (vue de l'arrière) : x de droite à gauche
sh = wall_face("facade_nord", XA1, XA0, BACK)
mapping["facade_nord"] = dict(sh.save(), face="mur y = 20 (nord)", axe_u="x monde (inversé)", axe_v="z au-dessus du quai")
# 3. pignon ouest (vu de l'ouest : le nord à gauche, le sud à droite)
sh = Sheet("pignon_ouest", Y1, Y0, 0.0, RIDGE)
ym = (Y0 + Y1) / 2
outline = [(Y1, 0.0), (Y0, 0.0), (Y0, EAVE), (ym, RIDGE), (Y1, EAVE)]
sh.poly(outline, fill=WALL)


def gable_top(u):
    return EAVE + (RIDGE - EAVE) * (1 - abs(u - ym) / ((Y1 - Y0) / 2))


sh.battens(Y1, Y0, 0.0, gable_top)
sh.line((Y1, EAVE), (Y0, EAVE), (0.55, 0.55, 0.55), 3)          # bandeau à hauteur de gouttière
for o in GABLE:
    sh.opening(o)
sh.poly(outline, stroke=INK, lw=3)
mapping["pignon_ouest"] = dict(sh.save(), face="pignon x = -35,1 (ouest)", axe_u="y monde (inversé : nord à gauche)",
                               axe_v="z au-dessus du quai")
# 4. toiture vue de dessus : x de gauche à droite, nord en haut
sh = Sheet("toiture", XA0 - OV, XA1 + OV, Y0 - OV, Y1 + OV)
sh.rect(XA0 - OV, XA1 + OV, Y0 - OV, Y1 + OV, fill=(0.74, 0.74, 0.74))
u = XA0 - OV + 0.85
while u < XA1 + OV:
    sh.line((u, Y0 - OV), (u, Y1 + OV), (0.62, 0.62, 0.62), 1.5)
    u += 0.85
for vv in (Y0 - OV + 4.3, Y1 + OV - 4.3):
    sh.line((XA0 - OV, vv), (XA1 + OV, vv), (0.66, 0.66, 0.66), 1.0)
sh.line((XA0 - OV, ym), (XA1 + OV, ym), INK, 4)                  # faîtage
sh.rect(XA0 - OV, XA1 + OV, Y0 - OV, Y1 + OV, stroke=INK, lw=3)
mapping["toiture"] = dict(sh.save(), face="toit de la halle A, vu de dessus", axe_u="x monde", axe_v="y monde (nord en haut)",
                          faitage_y=ym)
with open(os.path.join(HERE, "projection.json"), "w", encoding="utf-8") as f:
    json.dump(mapping, f, ensure_ascii=False, indent=2)
print(json.dumps({k: v["rect_px"] for k, v in mapping.items()}))
