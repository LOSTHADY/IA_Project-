"""
Coupes du niveau pour le jeu 2.5D : tout se joue dans un seul plan vertical, le long de la conserverie
(d'ouest en est), qui passe dans les halles à y = 11 m (porte de grange, baie de la cloison).

    python level/coupes.py        -> level/coupe_A_*.png ... coupe_E_*.png

Échelle identique en largeur et en hauteur (pour juger la verticalité). Hauteurs en mètres au-dessus de l'eau.
Le personnage franchit 3,4 m sans échelle ; véhicules : moto, quad, voiture, 4x4.
"""
import math
import os

import cairocffi as cairo

HERE = os.path.dirname(os.path.abspath(__file__))
W = 1500
ROWS = ((-80.0, 3.0), (2.0, 85.0))          # la coupe est coupée en deux lignes (ouest, est)
S = (W - 64) / (ROWS[0][1] - ROWS[0][0])   # px par mètre (même échelle en x et en z)
ZMIN, ZMAX = -3.0, 26.0
ROW_H = (ZMAX - ZMIN) * S
TOP = 96
GAP = 40
ROWS_END = TOP + 2 * ROW_H + GAP
NOTES_TOP = ROWS_END + 44
H_IMG = int(NOTES_TOP + 215)

DECK = 7.5
ROOF = 18.0          # toit des halles dans le plan de jeu (y = 11)
TIE = 14.3           # dessus des entraits des fermes

ORANGE, CYAN, NEUF = "f07d1a", "1597bb", "f4d03f"


def hexc(h, a=1.0):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (a,)


class Coupe:
    def __init__(self, out, title, subtitle, h_img=None):
        self.out = out
        self.h = h_img or H_IMG
        self.surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, self.h)
        self.c = cairo.Context(self.surf)
        self.c.set_source_rgb(1, 1, 1)
        self.c.paint()
        self.title, self.subtitle = title, subtitle
        self.row = 0

    # ------------------------------------------------------------- repères
    def P(self, x, z):
        x0, _ = ROWS[self.row]
        oy = TOP + self.row * (ROW_H + GAP)
        return 32 + (x - x0) * S, oy + (ZMAX - z) * S

    def clip_row(self):
        x0, x1 = ROWS[self.row]
        a = self.P(x0, ZMAX)
        b = self.P(x1, ZMIN)
        self.c.save()
        self.c.rectangle(a[0], a[1], b[0] - a[0], b[1] - a[1])
        self.c.clip()

    def path(self, pts, close=False):
        c = self.c
        c.new_path()
        for k, (x, z) in enumerate(pts):
            (c.move_to if k == 0 else c.line_to)(*self.P(x, z))
        if close:
            c.close_path()

    def fill(self, pts, color, alpha=1.0, stroke=None, lw=1.2):
        self.path(pts, close=True)
        self.c.set_source_rgba(*hexc(color, alpha))
        if stroke:
            self.c.fill_preserve()
            self.c.set_source_rgba(*hexc(stroke))
            self.c.set_line_width(lw)
            self.c.stroke()
        else:
            self.c.fill()

    def line(self, pts, color, w=2.0, dash=None, alpha=1.0, cap=cairo.LINE_CAP_ROUND):
        self.path(pts)
        c = self.c
        c.set_source_rgba(*hexc(color, alpha))
        c.set_line_width(w)
        c.set_line_cap(cap)
        c.set_line_join(cairo.LINE_JOIN_ROUND)
        c.set_dash(dash or [])
        c.stroke()
        c.set_dash([])

    def rect(self, x0, x1, z0, z1, color, alpha=1.0, stroke=None):
        self.fill([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], color, alpha, stroke)

    def hatch(self, pts, color, step=8):
        c = self.c
        c.save()
        self.path(pts, close=True)
        c.clip()
        c.set_source_rgba(*hexc(color, 0.55))
        c.set_line_width(1.2)
        for k in range(-2 * W, 2 * W, step):
            c.move_to(k, 0)
            c.line_to(k + 1600, 1600)
        c.stroke()
        c.restore()

    def text(self, px, py, s, size=13, color="222222", bold=False, anchor="l", bg=None):
        c = self.c
        c.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL,
                           cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
        c.set_font_size(size)
        tw = c.text_extents(s)[4]
        ox = {"l": 0, "c": -tw / 2, "r": -tw}[anchor]
        if bg:
            c.set_source_rgba(*hexc(*bg) if isinstance(bg, tuple) else hexc(bg))
            c.rectangle(px + ox - 4, py - size * 0.95, tw + 8, size * 1.3)
            c.fill()
        c.set_source_rgba(*hexc(color))
        c.move_to(px + ox, py)
        c.show_text(s)

    def label(self, x, z, s, color="23313a", size=13, bold=True, bg=("ffffff", 0.88), anchor="c"):
        px, py = self.P(x, z)
        self.text(px, py, s, size=size, color=color, bold=bold, anchor=anchor, bg=bg)

    # ------------------------------------------------------------- éléments de dessin
    def ladder(self, x, z0, z1, color=CYAN):
        self.line([(x - 0.25, z0), (x - 0.25, z1)], color, 2.4)
        self.line([(x + 0.25, z0), (x + 0.25, z1)], color, 2.4)
        z = z0 + 0.3
        while z < z1:
            self.line([(x - 0.25, z), (x + 0.25, z)], color, 1.8)
            z += 0.45

    def stairs(self, x0, z0, x1, z1, color=CYAN, step=0.3):
        n = max(2, int(abs(z1 - z0) / step))
        pts = []
        for k in range(n):
            xa = x0 + (x1 - x0) * k / n
            za = z0 + (z1 - z0) * k / n
            pts += [(xa, za), (xa, za + (z1 - z0) / n)]
        pts.append((x1, z1))
        self.line(pts, color, 2.4)

    def jump(self, a, b, color=CYAN):
        (x0, z0), (x1, z1) = a, b
        top = max(z0, z1) + 0.9
        pts = []
        for k in range(21):
            t = k / 20
            x = x0 + (x1 - x0) * t
            z = (1 - t) ** 2 * z0 + 2 * (1 - t) * t * top + t ** 2 * z1
            pts.append((x, z))
        self.line(pts, color, 2.2, dash=[3, 4])
        self.arrowhead(pts[-2], pts[-1], color)

    def arrowhead(self, a, b, color, size=0.7):
        (x0, z0), (x1, z1) = a, b
        L = math.hypot(x1 - x0, z1 - z0) or 1
        ux, uz = (x1 - x0) / L, (z1 - z0) / L
        p1 = (x1 - ux * size - uz * size * 0.6, z1 - uz * size + ux * size * 0.6)
        p2 = (x1 - ux * size + uz * size * 0.6, z1 - uz * size - ux * size * 0.6)
        self.fill([p1, (x1, z1), p2], color)

    def drive(self, pts):
        """Trajet véhicule : bande orange posée sur la surface roulante, chevrons de sens."""
        lifted = [(x, z + 0.25) for x, z in pts]
        self.line(lifted, "7a3a00", 0.75 * S, alpha=0.5)
        self.line(lifted, ORANGE, 0.5 * S)
        acc = 3.0
        for (xa, za), (xb, zb) in zip(lifted, lifted[1:]):
            L = math.hypot(xb - xa, zb - za)
            if L < 1e-6:
                continue
            ux, uz = (xb - xa) / L, (zb - za) / L
            s = acc
            while s < L:
                x, z = xa + ux * s, za + uz * s
                self.line([(x - ux * 0.5 - uz * 0.25, z - uz * 0.5 + ux * 0.25), (x, z),
                           (x - ux * 0.5 + uz * 0.25, z - uz * 0.5 - ux * 0.25)], "ffffff", 2.2)
                s += 7.0
            acc = s - L

    def walk(self, pts):
        self.line(pts, CYAN, 3.0, dash=[9, 6])

    def car(self, x, z, kind="4x4"):
        L, H = (4.5, 1.9) if kind == "4x4" else (2.1, 1.3)
        zz = z + 0.25
        self.fill([(x - L / 2, zz + 0.45), (x + L / 2, zz + 0.45), (x + L / 2, zz + H * 0.62),
                   (x + L * 0.18, zz + H * 0.62), (x + L * 0.05, zz + H), (x - L * 0.38, zz + H),
                   (x - L / 2, zz + H * 0.62)], "33424c")
        for dx in (-L * 0.3, L * 0.3):
            px, py = self.P(x + dx, zz + 0.4)
            self.c.new_path()
            self.c.arc(px, py, 0.4 * S, 0, 2 * math.pi)
            self.c.set_source_rgba(*hexc("111111"))
            self.c.fill()

    def person(self, x, z, color="1a1a1a"):
        self.line([(x, z), (x, z + 1.0)], color, 2.6)
        self.line([(x - 0.3, z), (x, z + 0.7), (x + 0.3, z)], color, 2.4)
        self.line([(x - 0.35, z + 1.05), (x, z + 1.25), (x + 0.35, z + 1.05)], color, 2.2)
        px, py = self.P(x, z + 1.55)
        self.c.new_path()
        self.c.arc(px, py, 0.27 * S, 0, 2 * math.pi)
        self.c.set_source_rgba(*hexc(color))
        self.c.fill()

    def neuf(self, pts):
        self.fill(pts, NEUF, 0.9, stroke="9a7d0a")
        self.hatch(pts, "9a7d0a")

    # ------------------------------------------------------------- décor commun
    def ground(self, terrain):
        """terrain : liste (x, z) d'ouest en est ; l'eau est au niveau 0."""
        x0, x1 = ROWS[self.row]
        self.rect(x0 - 5, x1 + 5, 0, ZMAX, "eef3f6")
        self.rect(x0 - 5, x1 + 5, ZMIN, 0, "a9cde0")
        pts = [(terrain[0][0], ZMIN - 1)] + terrain + [(terrain[-1][0], ZMIN - 1)]
        self.fill(pts, "c8b88f", stroke="8a7a52", lw=1.5)
        for k in range(len(terrain) - 1):           # herbe sur le plateau
            (xa, za), (xb, zb) = terrain[k], terrain[k + 1]
            if za > 2.0 and zb > 2.0:
                self.line([(xa, za), (xb, zb)], "7f9b4a", 4)

    def grid(self):
        for z in range(0, 26, 5):
            self.line([(ROWS[self.row][0], z), (ROWS[self.row][1], z)], "b8c4ca", 1.0, dash=[2, 6])
            px, py = self.P(ROWS[self.row][1], z)
            self.text(px - 4, py - 3, f"+{z} m" if z else "eau 0", size=11, color="6f7f88", anchor="r")

    def piles(self, bed, x0=-40.5, x1=40.5, z_top=DECK - 0.15, faded=False, skip=()):
        x = x0 + 0.3
        k = 0
        while x < x1:
            if not any(a <= x <= b for a, b in skip):
                zb = bed(x)
                self.line([(x, zb), (x, z_top)], "6d5a40", 0.32 * S, alpha=0.35 if faded else 1.0, cap=cairo.LINE_CAP_BUTT)
                if k % 2 == 0 and x + 2.4 < x1 and not faded:
                    self.line([(x, zb + 1.0), (x + 2.4, z_top - 0.6)], "8a7350", 1.4, alpha=0.8)
                    self.line([(x + 2.4, zb + 1.0), (x, z_top - 0.6)], "8a7350", 1.4, alpha=0.8)
            x += 2.4
            k += 1

    def deck(self, x0, x1, z=DECK, new=False):
        if new:
            self.neuf([(x0, z - 0.35), (x1, z - 0.35), (x1, z), (x0, z)])
        else:
            self.rect(x0, x1, z - 0.3, z, "9b7d55", stroke="5e4a30")

    def buildings(self, floors=None, roof_a=ROOF, hole=(-6.0, -1.6), r_door=True, a_shift=0.0, mezz=None):
        """Halles A, C, B et bâtiment de la cheminée, coupés dans le plan de jeu."""
        fa = floors or {}
        za = fa.get("A", DECK)
        inside = "e9dcc4"
        wall = "5e3328"
        # volumes intérieurs
        self.rect(-35.1, -7.6, za, roof_a - 0.15, inside)
        self.rect(-7.6, 28.2, DECK, ROOF - 0.15, inside)
        self.fill([(28.2, DECK), (37.7, DECK), (37.7, 16.3), (32.95, 18.15), (28.2, 16.3)], inside)
        # mur du fond (nord) suggéré par ses fenêtres
        for x in (-31, -24, -17, 5, 12, 19, 25):
            z0 = (za if x < -7.6 else DECK) + 3.6
            self.rect(x, x + 2.2, z0, z0 + 1.6, "b9c7cc", 0.8)
        # toits
        self.rect(-35.6, -7.6, roof_a - 0.15, roof_a + 0.1, "9c5a4b", stroke=wall)
        self.rect(-7.6, hole[0], ROOF - 0.15, ROOF + 0.1, "9c5a4b", stroke=wall)
        self.rect(hole[1], 28.7, ROOF - 0.15, ROOF + 0.1, "9c5a4b", stroke=wall)
        if roof_a > ROOF + 0.5:
            self.rect(-7.6, -7.4, ROOF, roof_a, "9c5a4b", stroke=wall)
        self.fill([(27.75, 16.3), (32.95, 18.3), (38.15, 16.3), (38.15, 16.05), (32.95, 18.05), (27.75, 16.05)],
                  "8e4d40", stroke=wall)
        # charpente : entraits (en coupe), et la ferme cassée sous le trou
        for x in [-33, -28, -23, -18, -13, -9.5, -1.0, 4, 9, 14, 19, 24]:
            zt = TIE + (za - DECK if x < -7.6 else 0)
            self.rect(x - 0.12, x + 0.12, zt - 0.25, zt, "6b4a33")
        self.line([(-7.6, TIE - 0.1), (-3.8, TIE - 0.15)], "6b4a33", 0.22 * S)
        self.line([(-6.0, ROOF - 0.3), (-4.6, 15.6), (-4.2, 14.9)], "6b4a33", 0.15 * S)      # arbalétrier rompu
        self.line([(-1.6, ROOF - 0.3), (-3.0, 16.9)], "6b4a33", 0.13 * S)                     # panne qui pend
        for k, x in enumerate((-5.6, -4.4, -3.1, -2.2)):                                     # tôles tombées
            self.rect(x, x + 0.9, DECK, DECK + 0.08 + 0.06 * (k % 2), "8b4a2a")
        # murs dans le plan : pignon ouest avec la porte de grange, cloison B/chaufferie, mur est
        self.rect(-35.2, -35.0, za + 4.8, roof_a - 0.1, wall)
        self.rect(28.05, 28.25, DECK + 3.2, ROOF - 0.1, wall)
        self.rect(37.6, 37.8, DECK + (3.0 if r_door else 0.0), 16.3, wall)
        self.label(-21.5, roof_a + 1.2, "HALLE A", size=13)
        self.label(-3.8, ROOF + 1.9, "trou du toit", size=11, bold=False)
        self.label(14.5, ROOF + 1.2, "HALLE B", size=13)
        self.label(33.0, 19.3, "CHAUFFERIE", size=12)

    # ------------------------------------------------------------- mise en page
    def frame(self):
        c = self.c
        c.rectangle(0, 0, W, TOP - 12)
        c.set_source_rgba(*hexc("23313a"))
        c.fill()
        self.text(32, 38, self.title, size=25, color="ffffff", bold=True)
        self.text(32, 68, self.subtitle, size=15, color="c9d6dc")
        # mini-plan : où passe le plan de jeu
        ox, oy, k = 1230, 10, 1.45
        def mp(x, y):
            return ox + (x + 45) * k, oy + (38 - y) * k
        for x0, x1, y0, y1, col in ((-35.1, -7.6, 5.1, 20, "9c5a4b"), (-7.6, 1.1, 5.1, 20, "b07a5e"),
                                    (1.1, 28.2, 5.1, 20, "9c5a4b"), (28.2, 37.7, 5.1, 17, "8e4d40"),
                                    (-41.5, -15.9, 27.1, 34.4, "a8a59a"), (-40.5, 40.5, 0, 5.1, "b89a72")):
            a, b = mp(x0, y1), mp(x1, y0)
            c.rectangle(a[0], a[1], b[0] - a[0], b[1] - a[1])
            c.set_source_rgba(*hexc(col))
            c.fill()
        a, b = mp(-45, 11), mp(45, 11)
        c.move_to(*a)
        c.line_to(*b)
        c.set_source_rgba(*hexc("ff5a5a"))
        c.set_line_width(2.5)
        c.stroke()
        self.text(ox, oy + 68, "plan de jeu (y = 11 m)", size=11, color="ffb3b3")
        for r in (0, 1):
            self.row = r
            px, py = self.P(ROWS[r][0], ZMAX)
            self.text(px + 8, py + 20, "OUEST  ·  plateau → halle A" if r == 0 else "suite  ·  halle B → banc de sable  ·  EST",
                      size=14, color="23313a", bold=True, bg=("ffffff", 0.85))
        # légende
        y = ROWS_END + 24
        items = [(ORANGE, "trajet véhicule (continu, sans marche)"), (CYAN, "chemins à pied, échelles de profil (saut ≤ 3,4 m)"),
                 (NEUF, "ouvrage neuf ou modifié")]
        x = 32
        for col, lab in items:
            c.rectangle(x, y - 10, 28, 10)
            c.set_source_rgba(*hexc(col))
            c.fill()
            self.text(x + 36, y, lab, size=13)
            x += 36 + c.text_extents(lab)[4] + 40

    def notes(self, cols):
        c = self.c
        top = NOTES_TOP + 8
        c.rectangle(0, top - 6, W, self.h - top + 6)
        c.set_source_rgba(*hexc("f3f1ec"))
        c.fill()
        w = (W - 64 - 40) / len(cols)
        for k, (head, body) in enumerate(cols):
            x = 32 + k * (w + 20)
            self.text(x, top + 22, head, size=18, bold=True, color="23313a")
            yy = top + 50
            c.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
            c.set_font_size(15.5)
            for para in body.split("\n"):
                line, first = "", True
                ind = 14 if para.startswith("• ") else 0
                for wd in para.split(" "):
                    t = (line + " " + wd).strip()
                    if c.text_extents(t)[4] > w - (0 if first else ind):
                        self.text(x + (0 if first else ind), yy, line, size=15.5)
                        yy += 21
                        line, first = wd, False
                    else:
                        line = t
                self.text(x + (0 if first else ind), yy, line, size=15.5)
                yy += 21

    def save(self):
        self.surf.write_to_png(self.out)


def draw(fn_rows, path, title, subtitle, notes, h_img=None, notes_fn=None):
    k = Coupe(path, title, subtitle, h_img)
    for r in (0, 1):
        k.row = r
        k.clip_row()
        fn_rows(k)
        k.grid()
        k.c.restore()
    k.frame()
    if notes_fn:
        notes_fn(k)
    else:
        k.notes(notes)
    k.save()


def bed_flat(z):
    return lambda x: z


# ===================================================================================================== variantes
def var_A(k):
    terr = [(-85, 11), (-62, 11), (-58, 8.5), (-54, 3), (-50, -0.8), (46, -0.8), (56, 0.4), (62, 1.2), (90, 1.2)]
    k.ground(terr)
    k.piles(bed_flat(-0.8))
    k.deck(-40.5, 40.5)
    k.neuf([(-62, 10.6), (-44, 7.15), (-40.5, 7.15), (-40.5, 7.5), (-44, 7.5), (-62, 11)])
    k.neuf([(40.5, 7.15), (70, 0.85), (70, 1.2), (40.5, 7.5)])
    k.neuf([(38.4, 11.7), (44.5, 11.7), (44.5, 12.1), (38.4, 12.1)])               # auvent
    k.neuf([(-40, 4.0), (40, 4.0), (40, 4.3), (-40, 4.3)])                          # passerelle sous le quai
    k.neuf([(-28.6, TIE), (-6.6, TIE), (-6.6, TIE + 0.25), (-28.6, TIE + 0.25)])    # passerelle sur les entraits
    k.buildings()
    k.drive([(-85, 11), (-62, 11), (-44, 7.5), (40.5, 7.5), (70, 1.2), (90, 1.2)])
    k.label(-53, 10.6, "pente 19 %", size=12)
    k.label(55, 5.6, "rampe 22 %", size=12)
    k.label(-35.1, 12.9, "grange 4,8 m", size=11, bold=False)
    k.label(28.1, 11.3, "baie 3,2 m", size=11, bold=False)
    k.label(37.7, 11.0, "porte 3 m", size=11, bold=False)
    # en haut : caisses, échelle, passerelle sur les entraits, sortie par le trou, toits, auvent
    k.rect(-31.4, -30.0, DECK, DECK + 1.2, "a5774a", stroke="5e4a30")
    k.ladder(-28.8, DECK + 1.2, TIE + 0.25)
    k.walk([(-31, DECK + 1.25), (-28.8, DECK + 1.25)])
    k.walk([(-28.6, TIE + 0.3), (-6.8, TIE + 0.3)])
    k.jump((-6.8, TIE + 0.3), (-4.6, 15.9))
    k.jump((-4.6, 15.9), (-1.4, ROOF + 0.1))
    k.walk([(-1.4, ROOF + 0.15), (28.6, ROOF + 0.15)])
    k.jump((28.6, ROOF + 0.15), (29.5, 16.75))
    k.walk([(29.5, 16.75), (32.95, 18.35), (38.1, 16.35)])
    k.jump((38.1, 16.35), (41, 12.15))
    k.jump((44.4, 12.15), (46.5, 5.4))
    # en bas : escalier sous le quai, passerelle, échelle de retour
    k.stairs(-40.3, DECK, -36.8, 4.3)
    k.walk([(-36.8, 4.35), (38.5, 4.35)])
    k.ladder(39.2, 4.3, DECK)
    k.car(-20, DECK)
    k.car(60, 3.2, "moto")
    k.person(-13, TIE + 0.3)
    k.person(10, ROOF + 0.15)
    k.person(0, 4.35)
    k.label(-17.5, TIE + 1.6, "+14,3", size=11)
    k.label(8.0, ROOF + 2.1, "+18", size=11)
    k.label(-16, 5.2, "+4,3", size=11)


def var_B(k):
    terr = [(-85, 4.0), (-64, 4.0), (-50, 0.6), (45, 0.6), (55, 1.5), (90, 1.5)]
    k.ground(terr)
    k.piles(bed_flat(0.6), faded=True)
    for x in range(-38, 40, 9):                                                    # portiques
        k.neuf([(x - 0.2, 0.6), (x + 0.2, 0.6), (x + 0.2, 6.9), (x - 0.2, 6.9)])
    k.neuf([(-40, 6.6), (40, 6.6), (40, 7.0), (-40, 7.0)])
    k.deck(-40.5, 40.5)
    k.neuf([(-42.5, 3.8), (-36.5, 3.8), (-36.5, 4.1), (-42.5, 4.1)])
    k.buildings()
    k.drive([(-85, 4.0), (-64, 4.0), (-50, 0.6), (45, 0.6), (55, 1.5), (90, 1.5)])
    k.label(-57, 4.3, "pente 24 %", size=12)
    if k.row == 0:
        k.label(-22, 2.7, "couloir dégagé sous le quai : 6 m de haut", size=12)
    # monter au quai : escalier en deux volées à l'ouest, trappe dans la partie C, échelle à l'est
    k.stairs(-46.5, 0.6, -42.5, 4.1)
    k.stairs(-42.5, 4.1, -38.5, DECK)
    k.ladder(-4.6, 0.6, DECK)
    k.label(-4.6, DECK + 0.8, "trappe", size=11, bold=False)
    k.ladder(39.5, 0.6, DECK)
    k.walk([(-38.5, DECK + 0.05), (-35.1, DECK + 0.05), (28.0, DECK + 0.05), (37.7, DECK + 0.05), (39.5, DECK + 0.05)])
    k.rect(-31.4, -30.0, DECK, DECK + 1.2, "a5774a", stroke="5e4a30")
    k.ladder(-28.8, DECK + 1.2, TIE + 0.25)
    k.neuf([(-28.6, TIE), (-6.6, TIE), (-6.6, TIE + 0.25), (-28.6, TIE + 0.25)])
    k.walk([(-28.6, TIE + 0.3), (-6.8, TIE + 0.3)])
    k.jump((-6.8, TIE + 0.3), (-4.6, 15.9))
    k.jump((-4.6, 15.9), (-1.4, ROOF + 0.1))
    k.walk([(-1.4, ROOF + 0.15), (28.6, ROOF + 0.15)])
    k.jump((28.6, ROOF + 0.15), (29.5, 16.75))
    k.walk([(29.5, 16.75), (32.95, 18.35), (38.1, 16.35)])
    k.car(-15, 0.6)
    k.car(22, 0.6, "moto")
    k.person(-20, DECK + 0.05)
    k.person(12, ROOF + 0.15)
    k.label(-25, DECK + 1.9, "+7,5", size=11)
    k.label(8.0, ROOF + 2.1, "+18", size=11)


def var_C(k):
    terr = [(-85, 11), (-62, 11), (-58, 8.5), (-54, 3), (-50, -0.8), (46, -0.8), (56, 0.4), (62, 1.2), (90, 1.2)]
    k.ground(terr)
    k.piles(bed_flat(-0.8))
    k.deck(-40.5, 40.5)
    k.neuf([(-62, 10.6), (-44, 7.15), (-40.5, 7.15), (-40.5, 7.5), (-44, 7.5), (-62, 11)])
    k.neuf([(40.5, 7.15), (70, 0.85), (70, 1.2), (40.5, 7.5)])
    k.buildings()
    E = 11.8                                                                       # étage
    k.neuf([(-35.0, E - 0.3), (-9.5, E - 0.3), (-9.5, E), (-35.0, E)])
    k.neuf([(-7.2, E - 0.3), (-5.7, E - 0.3), (-5.7, E), (-7.2, E)])
    k.neuf([(-3.2, E - 0.3), (-1.8, E - 0.3), (-1.8, E), (-3.2, E)])
    k.neuf([(1.1, E - 0.3), (28.0, E - 0.3), (28.0, E), (1.1, E)])
    k.neuf([(28.3, 12.5), (37.6, 12.5), (37.6, 12.8), (28.3, 12.8)])
    k.neuf([(37.8, 12.4), (43.5, 12.4), (43.5, 12.8), (37.8, 12.8)])
    k.drive([(-85, 11), (-62, 11), (-44, 7.5), (40.5, 7.5), (70, 1.2), (90, 1.2)])
    k.label(-27, 10.4, "rez : véhicules, 4 m sous plafond", size=12)
    k.label(-53, 10.6, "pente 19 %", size=12)
    k.label(55, 5.6, "rampe 22 %", size=12)
    k.stairs(-34.0, DECK, -29.0, E)
    k.walk([(-29.0, E + 0.05), (-9.7, E + 0.05)])
    k.jump((-9.7, E + 0.05), (-6.4, E + 0.05))
    k.jump((-5.9, E + 0.05), (-2.6, E + 0.05))
    k.jump((-2.0, E + 0.05), (1.6, E + 0.05))
    k.walk([(1.6, E + 0.05), (27.9, E + 0.05)])
    k.jump((27.9, E + 0.05), (29.0, 12.85))
    k.walk([(29.0, 12.85), (43.3, 12.85)])
    k.jump((43.3, 12.85), (47.0, 5.0))
    k.jump((-2.6, E + 0.05), (-1.2, TIE + 0.05))
    k.jump((-4.6, 15.9), (-1.4, ROOF + 0.1))
    k.jump((-1.2, TIE + 0.05), (-4.6, 15.9))
    k.walk([(-1.4, ROOF + 0.15), (28.6, ROOF + 0.15)])
    k.label(-3.9, 10.6, "vide sous le trou", size=11, bold=False)
    k.car(-20, DECK)
    k.car(15, DECK, "moto")
    k.person(-20, E + 0.05)
    k.person(10, ROOF + 0.15)
    k.label(-12, E + 1.7, "étage +11,8", size=11)
    k.label(8.0, ROOF + 2.1, "+18", size=11)


def var_D(k):
    terr = [(-85, 19.0), (-52, 19.0), (-49, 14), (-46, 6), (-43, -0.8), (46, -0.8), (56, 0.4), (64, 2.5), (90, 3.0)]
    k.ground(terr)
    k.piles(bed_flat(-0.8))
    k.deck(-40.5, 40.5)
    k.buildings()
    k.neuf([(-52, 18.65), (-35.6, 17.75), (-35.6, 18.1), (-52, 19.0)])             # pont vers le toit de A
    k.neuf([(-6.2, ROOF - 0.05), (-1.4, ROOF - 0.05), (-1.4, ROOF + 0.1), (-6.2, ROOF + 0.1)])
    k.neuf([(28.2, 18.0), (38.2, 18.0), (38.2, 18.35), (28.2, 18.35)])              # platelage sur la chaufferie
    k.neuf([(38.2, 18.0), (84, 2.7), (84, 3.05), (38.2, 18.35)])                   # longue rampe vers le sable
    for x in range(44, 84, 6):
        z = 18.0 - (x - 38.2) * (15.3 / 45.8)
        k.line([(x, -0.8 if x < 56 else 2.0), (x, z)], "9a7d0a", 0.22 * S, cap=cairo.LINE_CAP_BUTT)
    k.drive([(-85, 19.0), (-52, 19.0), (-35.6, ROOF + 0.1), (28.4, ROOF + 0.1), (38.2, 18.35), (84, 3.05), (90, 3.0)])
    k.label(-44, 20.3, "pont", size=12)
    k.label(-14.5, ROOF + 2.9, "plaques sur le trou (ou saut) →", size=11, bold=False)
    k.label(62, 12.4, "rampe 33 % (≈ 18°)", size=12)
    # en bas : à pied, par les halles et sous le quai
    k.stairs(-49.5, 14.0, -45.0, 10.8)
    k.ladder(-44.4, DECK, 10.8)
    k.walk([(-44.4, DECK + 0.05), (-35.1, DECK + 0.05), (37.7, DECK + 0.05), (40.5, DECK + 0.05)])
    k.jump((-1.4, ROOF + 0.1), (-1.0, TIE + 0.05))
    k.jump((-1.0, TIE + 0.05), (-2.6, DECK + 1.3))
    k.rect(-3.4, -2.0, DECK, DECK + 1.2, "a5774a", stroke="5e4a30")
    k.ladder(40.2, 0.0, DECK)
    k.walk([(40.2, 0.05), (52, 0.2)])
    k.car(-10, ROOF + 0.1)
    k.car(60, 10.5, "moto")
    k.person(-25, DECK + 0.05)
    k.person(18, DECK + 0.05)
    k.label(8.0, ROOF + 2.4, "véhicules sur les toits +18", size=11)
    k.label(-15, DECK + 2.0, "à pied dans les halles +7,5", size=11)


def var_E(k):
    ZA = 10.5                                                                      # halle A surélevée
    terr = [(-85, 12.5), (-62, 12.5), (-58, 9.5), (-54, 3), (-50, -0.8), (46, -0.8), (56, 0.4), (62, 1.2), (90, 1.2)]
    k.ground(terr)
    k.piles(bed_flat(-0.8))
    k.deck(-40.5, 40.5)
    k.neuf([(-40.5, ZA - 0.35), (-14.0, ZA - 0.35), (-14.0, ZA), (-40.5, ZA)])     # plancher haut de la halle A
    k.neuf([(-14.0, ZA - 0.35), (1.1, DECK - 0.35), (1.1, DECK), (-14.0, ZA)])     # rampe dans la partie C
    k.neuf([(-62, 12.15), (-44, ZA - 0.35), (-40.5, ZA - 0.35), (-40.5, ZA), (-44, ZA), (-62, 12.5)])
    k.neuf([(40.5, 7.15), (70, 0.85), (70, 1.2), (40.5, 7.5)])
    k.buildings(floors={"A": ZA}, roof_a=ROOF + 3.0)
    k.drive([(-85, 12.5), (-62, 12.5), (-44, ZA), (-14.0, ZA), (1.1, DECK), (40.5, 7.5), (70, 1.2), (90, 1.2)])
    k.label(-53, 12.4, "pente 11 %", size=12)
    k.label(-6.5, 10.2, "rampe 20 %", size=12)
    k.label(55, 5.6, "rampe 22 %", size=12)
    # sous la halle A : un niveau bas (ancien plancher), on y entre par l'ouest
    k.label(-31, 8.6, "niveau bas sous la halle A (3 m)", size=11, bold=False)
    k.stairs(-46.0, 12.5 - 0.0, -42.0, DECK + 0.05)
    k.walk([(-42.0, DECK + 0.05), (-14.5, DECK + 0.05)])
    k.ladder(-14.8, DECK, ZA)
    k.rect(-34, -32.6, ZA, ZA + 1.2, "a5774a", stroke="5e4a30")
    k.ladder(-31.8, ZA + 1.2, TIE + 3.25)
    k.walk([(-31.6, TIE + 3.3), (-8.0, TIE + 3.3)])
    k.jump((-8.0, TIE + 3.3), (-6.4, ROOF + 0.1))
    k.walk([(-1.4, ROOF + 0.15), (28.6, ROOF + 0.15)])
    k.jump((-6.4, ROOF + 0.1), (-1.4, ROOF + 0.15))
    k.jump((28.6, ROOF + 0.15), (29.5, 16.75))
    k.walk([(29.5, 16.75), (32.95, 18.35), (38.1, 16.35)])
    k.car(-25, ZA)
    k.car(20, DECK, "moto")
    k.person(-22, DECK + 0.05)
    k.person(10, ROOF + 0.15)
    k.label(-30, ROOF + 4.1, "toit de A +21", size=11)
    k.label(8.0, ROOF + 2.1, "+18", size=11)


def callout(k, x, z, n):
    px, py = k.P(x, z)
    c = k.c
    c.new_path()
    c.arc(px, py, 12, 0, 2 * math.pi)
    c.set_source_rgba(*hexc("23313a"))
    c.fill()
    k.text(px, py + 5, str(n), size=13, color="ffffff", bold=True, anchor="c")


def var_A2(k):
    """A, version logique : chaque élément a une raison d'être dans une conserverie, rien de solide dans la voie
    des véhicules (seulement des échelles et des planchers à 4 m au moins au-dessus), trois chemins qui se
    rejoignent à des endroits lisibles."""
    terr = [(-85, 11), (-70, 11), (-58, 9.6), (-56, 6.0), (-53, 2.0), (-50, 0.6), (-42, 0.6), (-38, -0.8), (46, -0.8),
            (56, 0.2), (66, 0.8), (80, 1.0), (90, 1.0)]
    k.ground(terr)
    k.piles(lambda x: 0.6 if x < -40 else -0.8)
    k.deck(-40.5, 40.5)
    # 1-2 route d'accès et pont sur chevalets (12 %)
    k.neuf([(-70, 10.75), (-58, 9.35), (-58, 9.6), (-70, 11)])
    k.neuf([(-58, 9.25), (-40.5, 7.15), (-40.5, 7.5), (-58, 9.6)])
    for x in (-54.5, -50.5, -46.5, -43.0):
        z = 9.6 - (x + 58) * (2.1 / 17.5)
        zb = 6.0 if x < -55 else (2.0 if x < -52 else 0.6)
        k.line([(x, zb), (x, z - 0.35)], "9a7d0a", 0.25 * S, cap=cairo.LINE_CAP_BUTT)
    # 12 passerelle de visite sous le quai, trappes et échelles
    k.neuf([(-40.0, 3.75), (39.8, 3.75), (39.8, 4.0), (-40.0, 4.0)])
    for x in range(-36, 39, 6):
        k.line([(x, 4.0), (x, DECK - 0.3)], "9a7d0a", 1.4)
    k.ladder(-38.5, 4.0, DECK)
    k.ladder(39.3, 4.0, DECK)
    k.ladder(-40.6, 0.6, 4.0)
    k.rect(-39.1, -37.9, DECK - 0.02, DECK + 0.06, "3b2a1c")
    k.rect(38.7, 39.9, DECK - 0.02, DECK + 0.06, "3b2a1c")
    # bâtiments, avec les modifications de la cloison et du mur est
    k.buildings(r_door=True)
    k.rect(28.0, 28.3, DECK, DECK + 4.0, "e9dcc4")                    # baie remontée à 4 m
    k.rect(28.0, 28.3, 12.0, 14.5, "e9dcc4")                          # ouverture haute de la passerelle
    k.rect(37.55, 37.85, DECK, DECK + 4.0, "e9dcc4")                  # porte coulissante 4 m
    k.rect(37.55, 37.85, 12.0, 14.5, "e9dcc4")                        # porte de chargement à l'étage
    # 5 passerelle d'entretien suspendue aux fermes (+12), coupée sous le trou (6)
    E = 12.0
    k.neuf([(-33.5, E - 0.25), (-6.0, E - 0.25), (-6.0, E), (-33.5, E)])
    k.neuf([(-3.2, E - 0.25), (28.0, E - 0.25), (28.0, E), (-3.2, E)])
    for x in [-33, -28, -23, -18, -13, -9.5, -1.0, 4, 9, 14, 19, 24]:
        k.line([(x, E), (x, TIE - 0.25)], "6b4a33", 1.6)
    k.line([(-6.0, E), (-5.3, E - 1.6)], "9a7d0a", 0.25 * S)          # bout de passerelle qui pend
    # 8 plateforme de la soute à charbon, 9 plateforme de chargement avec potence
    k.neuf([(28.3, E - 0.25), (37.55, E - 0.25), (37.55, E), (28.3, E)])
    k.neuf([(37.85, E - 0.25), (41.6, E - 0.25), (41.6, E), (37.85, E)])
    k.line([(39.0, E), (39.0, 15.6), (41.9, 15.6)], "5e4a30", 0.22 * S, cap=cairo.LINE_CAP_BUTT)
    k.line([(41.6, 15.6), (41.6, 13.3)], "333333", 1.4)
    k.rect(41.3, 41.9, 12.9, 13.3, "555555")
    # 11 cale de halage vers le banc de sable (15 %)
    k.neuf([(40.5, 7.15), (84, 0.65), (84, 1.0), (40.5, 7.5)])
    for x in range(44, 84, 5):
        z = 7.5 - (x - 40.5) * (6.5 / 43.5)
        k.line([(x, -0.8 if x < 56 else 0.6), (x, z - 0.35)], "9a7d0a", 0.22 * S, cap=cairo.LINE_CAP_BUTT)
    # trajet véhicule
    k.drive([(-85, 11), (-70, 11), (-58, 9.6), (-40.5, 7.5), (40.5, 7.5), (84, 1.0), (90, 1.0)])
    # chemin haut extérieur : échelle du pignon, toits, saut ou descente par le trou, chaufferie, échelle
    k.ladder(-35.7, DECK, ROOF + 0.1)
    k.walk([(-35.5, ROOF + 0.15), (-6.3, ROOF + 0.15)])
    k.jump((-6.3, ROOF + 0.15), (-1.4, ROOF + 0.15))
    k.walk([(-1.4, ROOF + 0.15), (28.6, ROOF + 0.15)])
    k.jump((28.6, ROOF + 0.15), (29.5, 16.75))
    k.walk([(29.5, 16.75), (32.95, 18.35), (38.0, 16.35)])
    k.ladder(38.4, E, 16.35)
    # chemin haut intérieur : échelle, passerelle, saut au-dessus du vide, soute, porte de chargement
    k.ladder(-32.6, DECK, E)
    k.walk([(-32.6, E + 0.05), (-6.2, E + 0.05)])
    k.jump((-6.2, E + 0.05), (-3.0, E + 0.05))
    k.walk([(-3.0, E + 0.05), (41.4, E + 0.05)])
    k.ladder(41.1, 7.5 - (41.1 - 40.5) * 0.15, E)
    # le carrefour du trou : passerelle <-> entrait de la ferme rompue <-> bout d'arbalétrier <-> toit
    k.jump((-3.0, E + 0.05), (-3.9, TIE + 0.05))
    k.jump((-3.9, TIE + 0.05), (-4.7, 16.3))
    k.jump((-4.7, 16.3), (-6.1, ROOF + 0.15))
    # chemin bas
    k.walk([(-38.5, 4.05), (39.3, 4.05)])
    k.walk([(-40.6, 0.65), (-50, 0.65)])
    # repères
    k.car(-20, DECK)
    k.car(62, 4.25, "moto")
    k.person(-22, E + 0.05)
    k.person(12, ROOF + 0.15)
    k.person(10, 4.05)
    for n, (x, z) in enumerate([(-64, 12.4), (-49, 10.4), (-36.9, 15.5), (-35.1, 10.2), (-27, 13.3), (-9.0, 20.0),
                                (28.15, 15.6), (33.0, 13.3), (39.7, 17.0), (37.0, 19.6), (62, 6.6), (-30, 5.2)], 1):
        callout(k, x, z, n)
    k.label(-17.5, E + 1.6, "+12", size=11)
    k.label(8.0, ROOF + 2.1, "+18", size=11)
    k.label(0.0, 4.9, "+4", size=11)
    k.label(-27.5, 9.9, "4,5 m libres sous la passerelle", size=11, bold=False)


def ladder_side(k, x, z0, z1, wall_side=-1):
    """Échelle vue de profil (fixée contre une paroi perpendiculaire à la caméra) : un montant et le bout des
    barreaux. On grimpe dans le plan de jeu ; les véhicules passent au travers."""
    k.line([(x, z0), (x, z1)], CYAN, 0.16 * S, cap=cairo.LINE_CAP_BUTT)
    z = z0 + 0.3
    while z < z1:
        k.line([(x, z), (x - wall_side * 0.3, z)], CYAN, 2.0)
        z += 0.45
    k.line([(x + wall_side * 0.18, z0), (x + wall_side * 0.18, z1)], "3d6f80", 1.2)


def var_A3(k):
    """A, troisième version : les halles restent un seul volume (rien en hauteur à l'intérieur), les échelles
    sont toutes de profil, contre des parois perpendiculaires au plan (pignons, fermes, mur est, trappes)."""
    terr = [(-85, 11), (-70, 11), (-58, 9.6), (-56, 6.0), (-53, 2.0), (-50, 0.6), (-42, 0.6), (-38, -0.8), (46, -0.8),
            (56, 0.2), (66, 0.8), (80, 1.0), (90, 1.0)]
    k.ground(terr)
    k.piles(lambda x: 0.6 if x < -40 else -0.8)
    k.deck(-40.5, 40.5)
    k.neuf([(-70, 10.75), (-58, 9.35), (-58, 9.6), (-70, 11)])
    k.neuf([(-58, 9.25), (-40.5, 7.15), (-40.5, 7.5), (-58, 9.6)])
    for x in (-54.5, -50.5, -46.5, -43.0):
        z = 9.6 - (x + 58) * (2.1 / 17.5)
        zb = 6.0 if x < -55 else (2.0 if x < -52 else 0.6)
        k.line([(x, zb), (x, z - 0.35)], "9a7d0a", 0.25 * S, cap=cairo.LINE_CAP_BUTT)
    k.neuf([(-40.0, 3.75), (39.8, 3.75), (39.8, 4.0), (-40.0, 4.0)])
    for x in range(-36, 39, 6):
        k.line([(x, 4.0), (x, DECK - 0.3)], "9a7d0a", 1.4)
    k.buildings(r_door=True)
    k.rect(28.0, 28.3, DECK, DECK + 4.0, "e9dcc4")                    # baie remontée à 4 m
    k.rect(37.55, 37.85, DECK, DECK + 4.0, "e9dcc4")                  # porte coulissante 4 m
    k.neuf([(40.5, 7.15), (84, 0.65), (84, 1.0), (40.5, 7.5)])
    for x in range(44, 84, 5):
        z = 7.5 - (x - 40.5) * (6.5 / 43.5)
        k.line([(x, -0.8 if x < 56 else 0.6), (x, z - 0.35)], "9a7d0a", 0.22 * S, cap=cairo.LINE_CAP_BUTT)
    # trappes
    k.rect(-39.1, -37.9, DECK - 0.02, DECK + 0.06, "3b2a1c")
    k.rect(38.7, 39.9, DECK - 0.02, DECK + 0.06, "3b2a1c")
    k.drive([(-85, 11), (-70, 11), (-58, 9.6), (-40.5, 7.5), (40.5, 7.5), (84, 1.0), (90, 1.0)])
    # échelles de profil
    ladder_side(k, -35.45, DECK, ROOF + 0.1, wall_side=1)            # contre le pignon ouest
    ladder_side(k, -3.6, DECK, TIE, wall_side=-1)                     # clouée sur la ferme rompue
    ladder_side(k, 38.05, DECK, 16.35, wall_side=-1)                  # contre le mur est de la chaufferie
    ladder_side(k, -38.5, 4.0, DECK, wall_side=1)                     # trappe ouest
    ladder_side(k, 39.3, 4.0, DECK, wall_side=1)                      # trappe est
    ladder_side(k, -40.6, 0.6, 4.0, wall_side=1)                      # vers la plage
    # chemin haut : toits, trou du toit dans les deux sens
    k.walk([(-35.3, ROOF + 0.15), (-6.3, ROOF + 0.15)])
    k.jump((-6.3, ROOF + 0.15), (-1.4, ROOF + 0.15))
    k.walk([(-1.4, ROOF + 0.15), (28.6, ROOF + 0.15)])
    k.jump((28.6, ROOF + 0.15), (29.5, 16.75))
    k.walk([(29.5, 16.75), (32.95, 18.35), (37.9, 16.4)])
    k.jump((-3.6, TIE + 0.05), (-4.7, 16.3))
    k.jump((-4.7, 16.3), (-6.1, ROOF + 0.15))
    k.line([(-6.4, ROOF), (-6.6, DECK + 0.4)], CYAN, 2.0, dash=[2, 5])
    k.arrowhead((-6.58, DECK + 1.0), (-6.6, DECK + 0.4), CYAN)
    k.label(-9.6, 12.6, "on peut aussi", size=11, bold=False)
    k.label(-9.6, 11.6, "se laisser tomber", size=11, bold=False)
    # chemin bas
    k.walk([(-38.5, 4.05), (39.3, 4.05)])
    k.walk([(-40.6, 0.65), (-50, 0.65)])
    k.car(-20, DECK)
    k.car(62, 4.25, "moto")
    k.person(-24, DECK)
    k.person(12, ROOF + 0.15)
    k.person(10, 4.05)
    for n, (x, z) in enumerate([(-64, 12.4), (-49, 10.4), (-37.3, 15.5), (-35.1, 10.2), (-21.5, 15.6), (-9.0, 20.0),
                                (28.15, 14.0), (35.6, 10.0), (39.9, 14.6), (62, 6.6), (-30, 5.2)], 1):
        callout(k, x, z, n)
    k.label(8.0, ROOF + 2.1, "+18", size=11)
    k.label(0.0, 4.9, "+4", size=11)
    k.label(-27.0, 12.6, "un seul volume, 10 m sous le toit", size=11, bold=False)


def notes_A3(k):
    c = k.c
    top = NOTES_TOP + 8
    c.rectangle(0, top - 6, W, k.h - top + 6)
    c.set_source_rgba(*hexc("f3f1ec"))
    c.fill()
    items = [
        "Route d'accès taillée dans la pente du plateau (12 %).",
        "Pont sur chevalets jusqu'au quai (12 %).",
        "Échelle de toit contre le pignon ouest.",
        "Porte de grange, 4,8 m : entrée des véhicules.",
        "Halles A et B : un seul volume, sol dégagé, rien en hauteur.",
        "Trou du toit : échelle clouée sur la ferme rompue, puis entrait, bout d'arbalétrier et toit. Du toit, "
        "on peut aussi se laisser tomber dans la halle.",
        "Cloison B / chaufferie : baie de 4 m.",
        "Porte coulissante de 4 m de la chaufferie.",
        "Échelle à crinoline contre le mur est de la chaufferie, du toit au quai.",
        "Cale de halage à 15 % : les véhicules descendent sur le banc de sable.",
        "Trappes de visite, passerelle sous le quai (+4), échelle vers la plage.",
    ]
    k.text(32, top + 24, "Les éléments", size=18, bold=True, color="23313a")
    col_w = 470
    split = 6
    c.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    c.set_font_size(14.5)

    def lines_of(t):
        c.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        c.set_font_size(14.5)
        out, line = [], ""
        for wd in t.split(" "):
            tt = (line + " " + wd).strip()
            if c.text_extents(tt)[4] > col_w - 34:
                out.append(line)
                line = wd
            else:
                line = tt
        return out + [line]

    ys = [top + 52, top + 52]
    for i, t in enumerate(items):
        col = 0 if i < split else 1
        x = 32 + col * (col_w + 20)
        y = ys[col]
        c.new_path()
        c.arc(x + 11, y - 5, 11, 0, 2 * math.pi)
        c.set_source_rgba(*hexc("23313a"))
        c.fill()
        k.text(x + 11, y, str(i + 1), size=12, color="ffffff", bold=True, anchor="c")
        ls = lines_of(t)
        for j, ln in enumerate(ls):
            k.text(x + 30, y + j * 20, ln, size=14.5)
        ys[col] = y + 20 * len(ls) + 7
    x = 32 + 2 * (col_w + 20)
    k.text(x, top + 24, "Les trois chemins", size=18, bold=True, color="23313a")
    body = ("Véhicules (+7,5) : plateau, pont, grange, halles A et B, chaufferie, cale. Aucune marche ; ils "
            "passent au travers des échelles.\n"
            "Haut (+18) : échelle du pignon ouest, toits de A et B, toit de la chaufferie, échelle du mur est. Le "
            "trou du toit relie le haut à la halle, dans les deux sens.\n"
            "Bas (+4) : trappe ouest, sous tout le quai, trappe est ; échelle vers la plage.\n"
            "Échelles toujours de profil, contre une paroi perpendiculaire à la caméra : pas de changement de plan.")
    c.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    c.set_font_size(14.5)
    yy = top + 52
    for para in body.split("\n"):
        line = ""
        for wd in para.split(" "):
            tt = (line + " " + wd).strip()
            if c.text_extents(tt)[4] > W - x - 36:
                k.text(x, yy, line, size=14.5)
                yy += 20
                line = wd
            else:
                line = tt
        k.text(x, yy, line, size=14.5)
        yy += 27


def notes_A2(k):
    c = k.c
    top = NOTES_TOP + 8
    c.rectangle(0, top - 6, W, k.h - top + 6)
    c.set_source_rgba(*hexc("f3f1ec"))
    c.fill()
    items = [
        "Route d'accès taillée dans la pente du plateau (12 %).",
        "Pont sur chevalets jusqu'au quai (12 %).",
        "Échelle de toit fixée au pignon ouest.",
        "Porte de grange, 4,8 m : entrée des véhicules.",
        "Passerelle d'entretien suspendue aux fermes (+12), avec son échelle ; 4,5 m libres dessous.",
        "Trou du toit : la passerelle est coupée (saut de 2,8 m) ; on escalade la ferme rompue jusqu'au toit, "
        "ou on se laisse tomber. C'est là que les chemins se croisent.",
        "Cloison B / chaufferie : baie de 4 m pour les véhicules, ouverture haute pour la passerelle.",
        "Plateforme de la soute à charbon (+12), les chaudières sont hors du plan.",
        "Porte coulissante de 4 m (véhicules) ; à l'étage, porte de chargement, potence et plateforme.",
        "Échelle à crinoline du toit de la chaufferie jusqu'à la plateforme.",
        "Cale de halage à 15 % : les véhicules descendent sur le banc de sable.",
        "Trappes de visite, passerelle sous le quai (+4), échelle vers la plage.",
    ]
    k.text(32, top + 24, "Les éléments", size=18, bold=True, color="23313a")
    col_w = 470
    y0 = top + 52
    for i, t in enumerate(items):
        col = 0 if i < 6 else 1
        x = 32 + col * (col_w + 20)
        y = y0 + sum(26 if len(items[j]) < 62 else 47 if len(items[j]) < 125 else 68 for j in range(col * 6, i))
        c.new_path()
        c.arc(x + 11, y - 5, 11, 0, 2 * math.pi)
        c.set_source_rgba(*hexc("23313a"))
        c.fill()
        k.text(x + 11, y, str(i + 1), size=12, color="ffffff", bold=True, anchor="c")
        c.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        c.set_font_size(14.5)
        line, yy = "", y
        for wd in t.split(" "):
            tt = (line + " " + wd).strip()
            if c.text_extents(tt)[4] > col_w - 34:
                k.text(x + 30, yy, line, size=14.5)
                yy += 20
                line = wd
            else:
                line = tt
        k.text(x + 30, yy, line, size=14.5)
    x = 32 + 2 * (col_w + 20)
    k.text(x, top + 24, "Les trois chemins", size=18, bold=True, color="23313a")
    body = ("Véhicules (+7,5) : plateau, pont, grange, halles A et B, chaufferie, cale. Aucune marche ; "
            "dans la voie, seulement des échelles et des planchers à 4 m ou plus au-dessus.\n"
            "Haut (+12 et +18) : dedans par la passerelle, dehors par les toits. Les deux se croisent au trou et se "
            "rejoignent sur la plateforme de chargement, d'où l'on redescend sur la cale.\n"
            "Bas (+4) : par une trappe à l'ouest, sous tout le quai, ressortie par une trappe à l'est ; "
            "la plage est accessible par une échelle.\n"
            "Sauts : 3,4 m au plus en hauteur.")
    c.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    c.set_font_size(14.5)
    yy = top + 52
    for para in body.split("\n"):
        line = ""
        for wd in para.split(" "):
            tt = (line + " " + wd).strip()
            if c.text_extents(tt)[4] > W - x - 36:
                k.text(x, yy, line, size=14.5)
                yy += 20
                line = wd
            else:
                line = tt
        k.text(x, yy, line, size=14.5)
        yy += 27


VARIANTES = [
    ("coupe_A_tout_droit.png", "A · Tout droit, au niveau du quai",
     "Les véhicules traversent les halles au rez (+7,5). À pied : en haut par les fermes et les toits, en bas sous le quai.",
     var_A,
     [("Principe", "Le plateau descend en pente douce jusqu'au quai. On entre par la grange, on traverse A, la partie "
                   "C sous le trou, B et la chaufferie, puis on sort par une porte à l'est et on descend une rampe "
                   "jusqu'au sable."),
      ("Verticalité", "Haut : caisses, échelle, passerelle sur les fermes (+14,3), on sort par le trou du toit, on "
                      "court sur les toits (+18), puis un auvent pour redescendre.\nBas : un escalier sous le quai "
                      "et une passerelle à +4,3 entre les pieux."),
      ("À savoir", "• Le moins de modifications : deux rampes, une porte est, deux passerelles.\n• Le trou du toit "
                   "devient le passage vers les toits.")]),
    ("coupe_B_route_basse.png", "B · La route basse, sous le quai",
     "Les véhicules roulent sur le sable, sous le quai. La conserverie, au-dessus, se joue à pied sur trois niveaux.",
     var_B,
     [("Principe", "Le plateau est bas et descend vers une plage qui passe sous le quai. Dans le plan de jeu, les "
                   "pieux sont remplacés par des portiques : un couloir de 6 m de haut, d'un bout à l'autre."),
      ("Verticalité", "Sable (0,6) → quai et halles (+7,5) par un escalier, une trappe dans la partie C ou une "
                      "échelle → fermes (+14,3) → toits (+18). Le véhicule passe sous le personnage."),
      ("À savoir", "• Rien à percer dans les halles pour les véhicules.\n• Le hangar n'est traversé qu'à pied.\n"
                   "• Beaucoup de pieux à retirer dans le plan.")]),
    ("coupe_C_halles_a_etage.png", "C · Les halles à étage",
     "Un étage dans les halles : les véhicules roulent au rez, le personnage passe à l'étage et sur les toits.",
     var_C,
     [("Principe", "Comme en A pour les véhicules. On ajoute un étage à +11,8 dans les halles A et B (4 m sous "
                   "plafond au rez). Sous le trou du toit, l'étage est cassé : il reste deux poutres pour sauter."),
      ("Verticalité", "Quatre niveaux : sous le quai, rez (véhicules), étage, toits. On saute de poutre en poutre "
                      "au-dessus du vide, puis on remonte par la charpente jusqu'aux toits."),
      ("À savoir", "• Le plus riche à pied, avec deux chemins hauts.\n• L'étage cache une partie du volume des "
                   "halles.")]),
    ("coupe_D_par_les_toits.png", "D · Par les toits",
     "Le plateau est haut : les véhicules passent sur les toits des halles et redescendent par une longue rampe.",
     var_D,
     [("Principe", "Un pont relie le plateau (+19) au toit de la halle A. Les véhicules roulent sur les toits (+18), "
                   "franchissent le trou (plaques ou saut), traversent un platelage sur la chaufferie et "
                   "redescendent par une longue rampe sur pilotis."),
      ("Verticalité", "Les véhicules sont en haut, et le personnage dessous. On descend du plateau à pied vers le "
                      "quai, puis dans les halles (+7,5), sous le quai et jusqu'au sable. Le trou du toit relie les deux."),
      ("À savoir", "• Le plus spectaculaire.\n• Il faut des toits renforcés (peu réaliste).\n• Rampe raide "
                   "(≈ 18°) à l'est, sinon elle devient très longue.")]),
    ("coupe_E_paliers.png", "E · La descente en paliers",
     "La halle A est remontée de 3 m : les véhicules descendent du plateau en paliers, par une rampe dans la partie C.",
     var_E,
     [("Principe", "Le plateau est un peu plus haut (+12,5). La halle A est posée à +10,5 ; dans la partie C, une "
                   "rampe à 20 % redescend au niveau de la halle B (+7,5), puis on sort par l'est comme en A."),
      ("Verticalité", "Sous la halle A, l'ancien plancher devient un niveau bas de 3 m. Au-dessus, les fermes et "
                      "le toit de A (+21), puis on saute sur le toit de B (+18)."),
      ("À savoir", "• La traversée descend naturellement, d'ouest en est.\n• Il faut remonter la halle A sur ses "
                   "pilotis, ce qui s'éloigne des références.")]),
]


if __name__ == "__main__":
    import sys
    if "--tout" in sys.argv:
        for fname, title, sub, fn, notes in VARIANTES:
            draw(fn, os.path.join(HERE, fname), title, sub, notes)
    if "--a2" in sys.argv:
        draw(var_A2, os.path.join(HERE, "coupe_A2_logique.png"), "A · Tout droit, version cohérente",
             "Chaque élément a une raison d'être dans une conserverie ; rien ne bloque les véhicules ; trois chemins "
             "qui se croisent.", None, h_img=int(NOTES_TOP + 360), notes_fn=notes_A2)
    draw(var_A3, os.path.join(HERE, "coupe_A3_un_seul_volume.png"), "A · Tout droit, halles d'un seul volume",
         "Pas d'étage dans les halles. Toutes les échelles sont de profil, contre des parois perpendiculaires à la "
         "caméra.", None, h_img=int(NOTES_TOP + 330), notes_fn=notes_A3)
    print("ok")
