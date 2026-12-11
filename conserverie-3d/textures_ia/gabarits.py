"""
Gabarits d'élévation de la halle A (le hangar à porte de grange) pour faire peindre les textures par une IA.

    python textures_ia/gabarits.py      ->  textures_ia/gabarit_*.png  +  textures_ia/projection.json

Chaque gabarit est une vue strictement orthogonale d'une face, aux cotes exactes du modèle :
la zone grise est la face à peindre, les ouvertures sont à leur place réelle. projection.json donne,
pour chaque gabarit, le rectangle en pixels et les coordonnées monde correspondantes, ce qui permet de
reprojeter l'image peinte sur la face (les fenêtres peintes tombent sur les fenêtres du modèle).
"""
import json
import math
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

    def __init__(self, name, u0, u1, v0, v1, size=(W, H)):
        self.name, self.u0, self.u1, self.v0, self.v1 = name, u0, u1, v0, v1
        self.W, self.H = size
        s = min((self.W - 2 * MARGIN) / abs(u1 - u0), (self.H - 2 * MARGIN) / (v1 - v0))
        self.s = s
        self.px0 = (self.W - abs(u1 - u0) * s) / 2
        self.py1 = (self.H + (v1 - v0) * s) / 2
        self.ouv = []
        self.surf = cairo.ImageSurface(cairo.FORMAT_RGB24, self.W, self.H)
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
        elif kind == "lightwin":                                  # fenêtre vue de l'intérieur (lumière du jour)
            self.rect(u0, u1, v0, v1, fill=(0.93, 0.95, 0.97), stroke=INK, lw=2)
            for i in range(1, nx):
                uu = u0 + (u1 - u0) * i / nx
                self.line((uu, v0), (uu, v1), INK, 1.5)
            for j in range(1, ny):
                vv = v0 + (v1 - v0) * j / ny
                self.line((u0, vv), (u1, vv), INK, 1.5)
        elif kind == "barn":
            self.rect(u0, u1, v0, v1, fill=(0.12, 0.12, 0.12), stroke=INK, lw=2)

    def circle(self, u, v, r, fill=None, stroke=None, lw=1.0):
        x, y = self.P(u, v)
        self.c.arc(x, y, r * self.s, 0, 2 * math.pi)
        self._paint(fill, stroke, lw)

    def save(self):
        path = os.path.join(HERE, f"gabarit_{self.name}.png")
        self.surf.write_to_png(path)
        (x0, y0), (x1, y1) = self.P(self.u0, self.v1), self.P(self.u1, self.v0)
        return {"image": os.path.basename(path), "taille": [self.W, self.H],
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


ZD = 7.5
XB0, XB1, RIDGE_B = 1.1, 28.2, RIDGE + 0.1
XR0, XR1, YR1, EAVE_R, RIDGE_R = 28.2, 37.7, 17.0, 9.0, 10.8
PX0, PX1, PY0, PY1, ST = -41.5, -15.9, 27.1, 34.4, 2.85
P_EAVE, P_RIDGE, YG0 = 2 * ST + 0.3, 2 * ST + 3.4, 24.8
mapping = {}


def put(sh, groupe, face, axes, **kw):
    d = dict(sh.save(), groupe=groupe, face=face, axe_u=axes[0], axe_v=axes[1], ref_v=axes[2])
    d.update(kw)
    mapping[sh.name] = d


def gable_face(name, ua, ub, eave, ridge, openings, battens=True, fill=WALL, trim=True):
    um = (ua + ub) / 2
    sh = Sheet(name, ua, ub, 0.0, ridge)
    outline = [(ua, 0.0), (ub, 0.0), (ub, eave), (um, ridge), (ua, eave)]
    sh.poly(outline, fill=fill)
    if battens:
        sh.battens(ua, ub, 0.0, lambda u: eave + (ridge - eave) * (1 - abs(u - um) / (abs(ub - ua) / 2)))
    if trim:
        sh.line((ua, eave), (ub, eave), (0.55, 0.55, 0.55), 3)
    for o in openings:
        sh.opening(o)
    sh.poly(outline, stroke=INK, lw=3)
    return sh


def roof_top(name, x0, x1, y0, y1, ridge, along="x", chimneys=(), flip_u=False):
    """Toit vu de dessus (ou de dessous si flip_u) ; ridge : position du faîtage ; along : direction du faîtage."""
    ua, ub = (x1, x0) if flip_u else (x0, x1)
    sh = Sheet(name, ua, ub, y0, y1)
    sh.rect(x0, x1, y0, y1, fill=(0.74, 0.74, 0.74))
    if along == "x":
        u = x0 + 0.85
        while u < x1:
            sh.line((u, y0), (u, y1), (0.62, 0.62, 0.62), 1.5)
            u += 0.85
        sh.line((x0, ridge), (x1, ridge), INK, 4)
    else:
        v = y0 + 0.85
        while v < y1:
            sh.line((x0, v), (x1, v), (0.62, 0.62, 0.62), 1.5)
            v += 0.85
        sh.line((ridge, y0), (ridge, y1), INK, 4)
    for (cx, cy) in chimneys:
        sh.rect(cx - 0.4, cx + 0.4, cy - 0.46, cy + 0.46, fill=(0.45, 0.25, 0.2), stroke=INK, lw=2)
    sh.rect(x0, x1, y0, y1, stroke=INK, lw=3)
    return sh


# ---------------- halle A (hangar), extérieur : identique au premier essai ----------------
sh = wall_face("facade_sud", XA0, XA1, FRONT)
put(sh, "hangar", "mur y = 5,1 (sud)", ("x", "z", "quai"), cote="ext", normale="-y")
sh = wall_face("facade_nord", XA1, XA0, BACK)
put(sh, "hangar", "mur y = 20 (nord)", ("x", "z", "quai"), cote="ext", normale="+y")
ym = (Y0 + Y1) / 2
sh = gable_face("pignon_ouest", Y1, Y0, EAVE, RIDGE, GABLE)
put(sh, "hangar", "pignon x = -35,1 (ouest)", ("y", "z", "quai"), cote="ext", normale="-x")
sh = roof_top("toiture", XA0 - OV, XA1 + OV, Y0 - OV, Y1 + OV, ym)
put(sh, "hangar", "toit de la halle A, vu de dessus", ("x", "y", "abs"), cote="ext", normale="+z")

# ---------------- halle A, intérieur vide ----------------
LIGHT_FRONT = [(a, b, c, d, {"win": "lightwin"}.get(k, k), nx, ny) for (a, b, c, d, k, nx, ny) in FRONT]
LIGHT_BACK = [(a, b, c, d, "lightwin", nx, ny) for (a, b, c, d, k, nx, ny) in BACK]


def inner_wall(name, ua, ub, openings, height=EAVE, top=None):
    sh = Sheet(name, ua, ub, 0.0, top or height)
    outline = [(ua, 0.0), (ub, 0.0), (ub, height), (ua, height)]
    sh.poly(outline, fill=WALL)
    u = min(ua, ub) + 3.4
    while u < max(ua, ub) - 0.5:                               # poteaux
        sh.line((u, 0.0), (u, height), (0.5, 0.5, 0.5), max(2.0, 0.18 * sh.s))
        u += 3.4
    for zg in (2.3, 4.6):                                       # lisses horizontales
        sh.line((ua, zg), (ub, zg), (0.55, 0.55, 0.55), max(2.0, 0.12 * sh.s))
    for o in openings:
        sh.opening(o)
    sh.poly(outline, stroke=INK, lw=3)
    return sh


sh = inner_wall("int_mur_sud", XA1, XA0, LIGHT_FRONT)
put(sh, "hangar_interieur", "face intérieure du mur sud", ("x", "z", "quai"), cote="int", normale="+y")
sh = inner_wall("int_mur_nord", XA0, XA1, LIGHT_BACK)
put(sh, "hangar_interieur", "face intérieure du mur nord", ("x", "z", "quai"), cote="int", normale="-y")
sh = gable_face("int_pignon_ouest", Y0, Y1, EAVE, RIDGE,
                [(10.5, 14.5, 0.0, 4.8, "barn", 0, 0), (12.1, 13.1, 9.0, 10.0, "lightwin", 2, 2)], battens=False, trim=False)
for u in (Y0 + 3.7, Y0 + 7.4, Y1 - 3.7):
    sh.line((u, 0.0), (u, 4.9 if 10.4 < u < 14.6 else EAVE), (0.5, 0.5, 0.5), max(2.0, 0.18 * sh.s))
sh.line((Y0, EAVE), (Y1, EAVE), (0.5, 0.5, 0.5), max(2.0, 0.2 * sh.s))
put(sh, "hangar_interieur", "face intérieure du pignon ouest", ("y", "z", "quai"), cote="int", normale="+x")
sh = Sheet("int_sol", XA0, XA1, Y0, Y1)
sh.rect(XA0, XA1, Y0, Y1, fill=(0.7, 0.68, 0.64))
u = XA0 + 0.2
while u < XA1:
    sh.line((u, Y0), (u, Y1), (0.58, 0.56, 0.52), 1.0)
    u += 0.2
sh.rect(XA0, XA1, Y0, Y1, stroke=INK, lw=3)
put(sh, "hangar_interieur", "plancher de la halle A, vu de dessus", ("x", "y", "abs"), cote="ext", normale="+z")
sh = Sheet("int_sous_toiture", XA1 + OV, XA0 - OV, Y0 - OV, Y1 + OV)
sh.rect(XA0 - OV, XA1 + OV, Y0 - OV, Y1 + OV, fill=(0.66, 0.66, 0.66))
u = XA0 - OV + 0.6
while u < XA1 + OV:                                            # chevrons
    sh.line((u, Y0 - OV), (u, Y1 + OV), (0.45, 0.45, 0.45), max(2.0, 0.1 * sh.s))
    u += 0.6
for vv in (Y0 + 1.5, Y0 + 4.0, Y1 - 4.0, Y1 - 1.5):            # pannes
    sh.line((XA0 - OV, vv), (XA1 + OV, vv), (0.35, 0.35, 0.35), max(2.0, 0.16 * sh.s))
sh.line((XA0 - OV, ym), (XA1 + OV, ym), INK, max(3.0, 0.25 * sh.s))
sh.rect(XA0 - OV, XA1 + OV, Y0 - OV, Y1 + OV, stroke=INK, lw=3)
put(sh, "hangar_interieur", "dessous du toit de la halle A, vu d'en bas (sud en bas)", ("x", "y", "abs"), cote="int", normale="-z")

# ---------------- halle B ----------------


def xm2(zx):
    return (zx / 1.6 - 597) / 13.2


FB = ([(xm2(993), xm2(1063), 0.02, 2.4, "door", 0, 0), (xm2(1097), xm2(1115), *LO, "win", 1, 3),
       (xm2(1140), xm2(1163), *LO, "win", 2, 3), (xm2(1210), xm2(1228), *LO, "win", 1, 3), (17.5, 19.0, *LO, "win", 2, 3),
       (21.5, 23.0, *LO, "board", 0, 0)]
      + [(xm2(a), xm2(b), *UP, "win", 2, 3) for a, b in ((1005, 1035), (1035, 1065), (1065, 1095), (1160, 1188), (1188, 1216),
                                                          (1216, 1245), (1285, 1313), (1313, 1340), (1340, 1368), (1420, 1447),
                                                          (1447, 1474), (1474, 1500))])
BB = [(XB0 + 2 + k * 4.0, XB0 + 3.4 + k * 4.0, 5.0, 6.4, "win", 3, 4) for k in range(6)]
sh = wall_face("b_facade_sud", XB0, XB1, FB)
put(sh, "halle_b", "mur sud de la halle B", ("x", "z", "quai"), cote="ext", normale="-y")
sh = wall_face("b_facade_nord", XB1, XB0, BB)
put(sh, "halle_b", "mur nord de la halle B", ("x", "z", "quai"), cote="ext", normale="+y")
sh = roof_top("b_toiture", XB0 - OV, XB1 + OV, Y0 - OV, Y1 + OV, ym)
put(sh, "halle_b", "toit de la halle B, vu de dessus", ("x", "y", "abs"), cote="ext", normale="+z")

# ---------------- bâtiment de la cheminée ----------------
RS = [(31.9, 36.2, 4.0, 7.05, "win", 6, 4), (32.6, 33.3, 9.25, 9.95, "win", 2, 2), (32.2, 33.6, 0.02, 2.1, "barn", 0, 0),
      (34.6, 35.8, 0.02, 2.0, "door", 0, 0)]
sh = gable_face("r_pignon_sud", XR0, XR1, EAVE_R, RIDGE_R, RS, trim=False)
put(sh, "batiment_cheminee", "pignon sud (face à l'eau)", ("x", "z", "quai"), cote="ext", normale="-y")
RE = [(7.6, 10.0, 3.0, 5.6, "win", 4, 4), (11.6, 14.0, 3.0, 5.6, "win", 4, 4), (9.0, 10.4, 0.02, 2.2, "door", 0, 0)]
sh = Sheet("r_facade_est", Y0, YR1, 0.0, EAVE_R)
sh.rect(Y0, YR1, 0.0, EAVE_R, fill=WALL)
sh.battens(Y0, YR1, 0.0, lambda u: EAVE_R)
for o in RE:
    sh.opening(o)
sh.rect(Y0, YR1, 0.0, EAVE_R, stroke=INK, lw=3)
put(sh, "batiment_cheminee", "façade est", ("y", "z", "quai"), cote="ext", normale="+x")
sh = roof_top("r_toiture", XR0 - 0.45, XR1 + 0.45, Y0 - 0.45, YR1 + 0.45, (XR0 + XR1) / 2, along="y")
put(sh, "batiment_cheminee", "toit gris-bleu, vu de dessus (faîtage nord-sud)", ("x", "y", "abs"), cote="ext", normale="+z")

# ---------------- pension ----------------
bw = (PX1 - PX0) / 8
PS, PN = [], []
for k in range(8):
    uc = PX0 + (k + 0.5) * bw
    for lv in (0, 1):
        z0 = lv * ST
        if k % 2 == 0:
            PS.append((uc - 0.48, uc + 0.48, z0 + 0.02, z0 + 2.12, "door", 0, 0))
            PS.append((uc - 0.34, uc + 0.34, z0 + 1.17, z0 + 1.92, "win", 2, 2))
        else:
            PS.append((uc - 0.52, uc + 0.52, z0 + 0.85, z0 + 2.3, "win", 3, 4))
            PN.append((uc - 0.5, uc + 0.5, lv * ST + 0.85, lv * ST + 2.3, "win", 3, 4))
CLAP = (0.86, 0.86, 0.85)


def clap_wall(name, ua, ub, openings, height, top=None, gable=None):
    sh = Sheet(name, ua, ub, 0.0, top or height)
    if gable:
        um = (ua + ub) / 2
        outline = [(ua, 0.0), (ub, 0.0), (ub, height), (um, top), (ua, height)]
    else:
        outline = [(ua, 0.0), (ub, 0.0), (ub, height), (ua, height)]
    sh.poly(outline, fill=CLAP)
    v = 0.16
    while v < (top or height):
        if gable:
            half = abs(ub - ua) / 2 * (1 - max(0.0, v - height) / (top - height))
            um = (ua + ub) / 2
            sh.line((um - half, v), (um + half, v), (0.72, 0.72, 0.71), 1.0)
        else:
            sh.line((ua, v), (ub, v), (0.72, 0.72, 0.71), 1.0)
        v += 0.16
    sh.line((ua, ST), (ub, ST), (0.6, 0.6, 0.6), 3)
    for o in openings:
        sh.opening(o)
    sh.poly(outline, stroke=INK, lw=3)
    return sh


sh = clap_wall("p_facade_sud", PX0, PX1, PS, P_EAVE)
put(sh, "pension", "façade sud (derrière les galeries)", ("x", "z", "pension"), cote="ext", normale="-y")
sh = clap_wall("p_facade_nord", PX1, PX0, PN, P_EAVE)
put(sh, "pension", "façade nord", ("x", "z", "pension"), cote="ext", normale="+y")
PG = [(PY0 + 1.3, PY0 + 2.3, 0.85, 2.3, "win", 3, 4), (PY1 - 2.3, PY1 - 1.3, 0.85, 2.3, "win", 3, 4),
      (PY0 + 1.3, PY0 + 2.3, ST + 0.85, ST + 2.3, "win", 3, 4), (PY1 - 2.3, PY1 - 1.3, ST + 0.85, ST + 2.3, "win", 3, 4)]
sh = clap_wall("p_pignon_ouest", PY1, PY0, PG, P_EAVE, P_RIDGE, gable=True)
put(sh, "pension", "pignon ouest", ("y", "z", "pension"), cote="ext", normale="-x")
sh = clap_wall("p_pignon_est", PY0, PY1, PG, P_EAVE, P_RIDGE, gable=True)
put(sh, "pension", "pignon est", ("y", "z", "pension"), cote="ext", normale="+x")
pym = (PY0 + PY1) / 2
sh = roof_top("p_toiture", PX0 - 0.4, PX1 + 0.4, PY0 - 0.4, PY1 + 0.4, pym,
              chimneys=[(x, pym) for x in (-40.2, -33.0, -27.0, -21.2)])
put(sh, "pension", "toit, vu de dessus (4 souches)", ("x", "y", "abs"), cote="ext", normale="+z")

# ---------------- cuves ----------------
R_T, H_T = 2.0, 4.2
CIRC = 2 * math.pi * R_T
sh = Sheet("cuve_corps", 0.0, CIRC, 0.0, H_T)
sh.rect(0.0, CIRC, 0.0, H_T, fill=(0.78, 0.78, 0.78))
for k in range(12):                                            # couvre-joints verticaux
    a = 2 * math.pi * (k + 0.5) / 12
    u = ((a + math.pi) / (2 * math.pi) % 1.0) * CIRC
    sh.line((u, 0.0), (u, H_T), INK, max(2.0, 0.07 * sh.s))
for zb_ in (0.06, 1.42, 2.82, 4.14):                            # ceintures rivetées
    sh.line((0.0, zb_), (CIRC, zb_), INK, max(2.0, 0.12 * sh.s))
uh = 0.25 * CIRC                                               # trappe de visite (côté eau)
sh.rect(uh - 0.31, uh + 0.31, 0.37, 1.07, fill=(0.6, 0.6, 0.6), stroke=INK, lw=2)
sh.rect(0.0, CIRC, 0.0, H_T, stroke=INK, lw=3)
put(sh, "cuves", "corps de cuve déroulé (tour complet, ouest à gauche)", ("angle", "z", "cuve"), cote="ext", normale="radial",
    rayon=R_T)
sh = Sheet("cuve_toit", -2.15, 2.15, -2.15, 2.15, size=(1024, 1024))
sh.circle(0, 0, 2.07, fill=(0.76, 0.76, 0.76))
for k in range(16):
    a = 2 * math.pi * k / 16
    sh.line((0.44 * math.cos(a), 0.44 * math.sin(a)), (2.05 * math.cos(a), 2.05 * math.sin(a)), INK, max(2.0, 0.045 * sh.s))
sh.circle(0, 0, 0.43, fill=(0.6, 0.6, 0.6), stroke=INK, lw=2)
sh.circle(0, 0, 2.07, stroke=INK, lw=3)
put(sh, "cuves", "toit conique vu de dessus", ("x", "y", "cuve_local"), cote="ext", normale="+z")

# ---------------- pieux (bande de texture) ----------------
sh = Sheet("pieux", 0.0, 2.6, -2.0, 7.5, size=(1024, 1536))
sh.rect(0.0, 2.6, -2.0, 7.5, fill=(0.72, 0.72, 0.72))
u = 0.37
while u < 2.6:
    sh.line((u, -2.0), (u, 7.5), (0.55, 0.55, 0.55), 2)
    u += 0.37
sh.line((0.0, 0.0), (2.6, 0.0), (0.35, 0.45, 0.6), 3)          # niveau de l'eau
sh.rect(0.0, 2.6, -2.0, 7.5, stroke=INK, lw=3)
put(sh, "pieux", "bande de texture des pieux : 7 faces de 0,37 m, du fond (-2 m) jusque sous le platelage (+7,5 m)",
    ("tour", "z", "abs"), cote="ext", normale="toutes")

# ---------------- plancher du quai (texture répétable) ----------------
sh = Sheet("plancher_quai", 0.0, 6.0, 0.0, 4.0)
sh.rect(0.0, 6.0, 0.0, 4.0, fill=(0.7, 0.68, 0.64))
import random as _r
_rr = _r.Random(5)
u = 0.0
while u < 6.0 - 0.1:
    w = _rr.uniform(0.2, 0.28)
    u += w
    if u < 5.98:
        sh.line((u, 0.0), (u, 4.0), (0.45, 0.43, 0.4), 2)
for k in range(10):                                            # joints de bout de planche
    uu = _rr.uniform(0.2, 5.8)
    vv = _rr.uniform(0.3, 3.7)
    sh.line((uu - 0.1, vv), (uu + 0.1, vv), (0.45, 0.43, 0.4), 2)
sh.rect(0.0, 6.0, 0.0, 4.0, stroke=INK, lw=3)
put(sh, "planchers", "platelage du quai et des passerelles, vu de dessus, répétable (planches dans le sens y)",
    ("x_rep", "y_rep", "abs"), cote="ext", normale="+z", repetable=True)

with open(os.path.join(HERE, "projection.json"), "w", encoding="utf-8") as f:
    json.dump(mapping, f, ensure_ascii=False, indent=2)
print(len(mapping), "gabarits :", ", ".join(mapping))
