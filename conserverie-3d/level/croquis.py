"""
Croquis de réorganisation du niveau autour de la conserverie (vues en plan à l'échelle du modèle).

    python level/croquis.py        -> level/croquis_0_etat_actuel.png ... croquis_6_*.png, planche.jpg

Convention : x vers l'est, y vers le nord, en mètres (mêmes coordonnées que build_conserverie.py).
Le terrain autour (plateau, banc de sable, estran) est schématique : celui de la carte d'Elan fait foi.
"""
import math
import os

import cairocffi as cairo

HERE = os.path.dirname(os.path.abspath(__file__))
W, H_IMG = 1500, 1175
PX = 8.2                       # pixels par mètre
MAP_X0, MAP_Y1 = -85.0, 55.0   # coin haut gauche du plan (m)
PLAN_TOP, LEFT = 86, 32
PLAN_H = 820

# ---------------------------------------------------------------- géométrie du modèle (build_conserverie.py)
XA0, XA1, XC0, XC1, XB0, XB1, XR0, XR1 = -35.1, -7.6, -7.6, 1.1, 1.1, 28.2, 28.2, 37.7
Y0, Y1, YR1 = 5.1, 20.0, 17.0
PX0, PX1, PY0, PY1 = -41.5, -15.9, 27.1, 34.4
TANKS = (16.1, 20.9, 25.3)
COLLAPSE_X0 = -10.6


def P(x, y):
    return LEFT + (x - MAP_X0) * PX, PLAN_TOP + (MAP_Y1 - y) * PX


def hexc(h, a=1.0):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (a,)


class Sketch:
    def __init__(self, path):
        self.path = path
        self.s = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H_IMG)
        self.c = cairo.Context(self.s)
        self.c.set_source_rgb(1, 1, 1)
        self.c.paint()
        self.c.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)

    # -- primitives
    def poly(self, pts, fill=None, stroke=None, lw=1.5, dash=None, close=True):
        c = self.c
        c.new_path()
        for k, (x, y) in enumerate(pts):
            (c.move_to if k == 0 else c.line_to)(*P(x, y))
        if close:
            c.close_path()
        if fill:
            c.set_source_rgba(*hexc(*fill) if isinstance(fill, tuple) else hexc(fill))
            c.fill_preserve() if stroke else c.fill()
        if stroke:
            c.set_source_rgba(*hexc(*stroke) if isinstance(stroke, tuple) else hexc(stroke))
            c.set_line_width(lw)
            c.set_dash(dash or [])
            c.stroke()
            c.set_dash([])

    def rect(self, x0, x1, y0, y1, **kw):
        self.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], **kw)

    def hatch(self, pts, color, step=9, angle=45):
        c = self.c
        c.save()
        c.new_path()
        for k, (x, y) in enumerate(pts):
            (c.move_to if k == 0 else c.line_to)(*P(x, y))
        c.close_path()
        c.clip()
        c.set_source_rgba(*hexc(*color) if isinstance(color, tuple) else hexc(color))
        c.set_line_width(1.4)
        for k in range(-W, 2 * W, step):
            c.move_to(k, 0)
            c.line_to(k + H_IMG * math.tan(math.radians(angle)), H_IMG)
        c.stroke()
        c.restore()

    def band(self, pts, width_m, color, alpha=1.0, dash=None, cap=cairo.LINE_CAP_ROUND):
        c = self.c
        c.new_path()
        for k, (x, y) in enumerate(pts):
            (c.move_to if k == 0 else c.line_to)(*P(x, y))
        c.set_source_rgba(*hexc(color, alpha))
        c.set_line_width(width_m * PX)
        c.set_line_cap(cap)
        c.set_line_join(cairo.LINE_JOIN_ROUND)
        c.set_dash(dash or [])
        c.stroke()
        c.set_dash([])

    def text(self, x, y, s, size=13, color="222222", bold=False, anchor="c", bg=None, plan=True):
        c = self.c
        c.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL,
                           cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
        c.set_font_size(size)
        px, py = P(x, y) if plan else (x, y)
        ext = c.text_extents(s)
        tw, th = ext[4], size
        ox = {"c": -tw / 2, "l": 0, "r": -tw}[anchor]
        if bg:
            c.set_source_rgba(*hexc(*bg) if isinstance(bg, tuple) else hexc(bg))
            c.rectangle(px + ox - 4, py - th * 0.85, tw + 8, th * 1.25)
            c.fill()
        c.set_source_rgba(*hexc(color))
        c.move_to(px + ox, py + th * 0.3 - th * 0.15)
        c.show_text(s)

    def wrap(self, x, y, w, s, size=14, color="222222", lh=1.32, bold=False):
        c = self.c
        c.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL,
                           cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
        c.set_font_size(size)
        c.set_source_rgba(*hexc(color))
        for para in s.split("\n"):
            line = ""
            indent = 14 if para.startswith("• ") else 0
            words = para.split(" ")
            first = True
            for wd in words:
                t = (line + " " + wd).strip() if line else wd
                if c.text_extents(t)[4] > w - (0 if first else indent):
                    c.move_to(x + (0 if first else indent), y)
                    c.show_text(line)
                    y += size * lh
                    line, first = wd, False
                else:
                    line = t
            c.move_to(x + (0 if first else indent), y)
            c.show_text(line)
            y += size * lh
        return y

    def arrow_heads(self, pts, color, every=24.0, size=2.6):
        """Chevrons le long d'un trajet (sens de circulation indicatif)."""
        c = self.c
        acc = every / 2
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            L = math.hypot(xb - xa, yb - ya)
            if L < 1e-6:
                continue
            ux, uy = (xb - xa) / L, (yb - ya) / L
            s = acc
            while s < L:
                x, y = xa + ux * s, ya + uy * s
                a = (x - ux * size - uy * size, y - uy * size + ux * size)
                b = (x - ux * size + uy * size, y - uy * size - ux * size)
                c.new_path()
                c.move_to(*P(*a))
                c.line_to(*P(x, y))
                c.line_to(*P(*b))
                c.set_source_rgba(*hexc(color))
                c.set_line_width(3.2)
                c.stroke()
                s += every
            acc = s - L

    def marker(self, x, y, label, color="1597bb"):
        c = self.c
        px, py = P(x, y)
        c.new_path()
        c.arc(px, py, 12, 0, 2 * math.pi)
        c.set_source_rgba(*hexc("ffffff"))
        c.fill_preserve()
        c.set_source_rgba(*hexc(color))
        c.set_line_width(2.5)
        c.stroke()
        self.text(px, py + 1, label, size=11 if len(label) == 1 else 10, color=color, bold=True, plan=False)

    def level(self, x, y, s):
        self.text(x, y, s, size=12, color="333333", bg=("ffffff", 0.85), bold=True)

    def problem(self, x, y, n):
        c = self.c
        px, py = P(x, y)
        c.new_path()
        c.arc(px, py, 13, 0, 2 * math.pi)
        c.set_source_rgba(*hexc("d62828"))
        c.fill()
        self.text(px, py + 1, str(n), size=13, color="ffffff", bold=True, plan=False)

    def cross(self, x0, x1, y0, y1):
        self.rect(x0, x1, y0, y1, stroke="d62828", lw=2.0)
        self.hatch([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], ("d62828", 0.6), step=7, angle=-35)

    # -- fond commun
    def base(self, title, subtitle, land_north=False):
        c = self.c
        x_a, y_a = P(MAP_X0, MAP_Y1)
        c.rectangle(x_a, y_a, (175) * PX, PLAN_H)
        c.set_source_rgba(*hexc("a9cde0"))
        c.fill()
        # terrain schématique : plateau à l'ouest (et au nord si demandé), estran, banc de sable à l'est
        self.poly([(-85, 55), (-56, 55), (-52, 30), (-55, 8), (-62, -12), (-70, -45), (-85, -45)], fill="b7c98f")
        if land_north:
            self.poly([(-56, 55), (90, 55), (90, 44), (40, 40), (0, 41), (-30, 42), (-52, 40)], fill="b7c98f")
        self.poly([(-56, 55), (-52, 30), (-55, 8), (-62, -12), (-48, -10), (-44, 8), (-40, 24), (-46, 40), (-30, 44),
                   (0, 40), (40, 38), (62, 30), (90, 30), (90, 55)], fill=("cfd8b4", 1.0) if not land_north else ("cfd8b4", 0.0))
        self.poly([(-62, -12), (-48, -10), (-44, 8), (-40, 24), (-46, 40), (-30, 44), (0, 40), (40, 38), (62, 30),
                   (90, 30), (90, 20), (45, 22), (42, 8), (30, -4), (-40, -6)], fill=("d8cfae", 0.75))     # estran
        self.poly([(55, 8), (66, -6), (78, -20), (90, -28), (90, 20), (62, 22)], fill="ead9a2")          # banc de sable
        self.poly([(70, -40), (90, -45), (90, -28), (78, -20)], fill="ead9a2")
        self.text(-71, 22, "PLATEAU", size=15, color="4d5d2c", bold=True)
        self.text(-71, 18.5, "(entrée)", size=12, color="4d5d2c")
        self.text(78, -2, "BANC", size=15, color="7d6a37", bold=True)
        self.text(78, -5.5, "DE SABLE", size=15, color="7d6a37", bold=True)
        self.text(78, -9.2, "(sortie)", size=12, color="7d6a37")
        self.text(30, -38, "MER", size=16, color="4f7f97", bold=True)
        # quai et plancher (+7,5 m)
        deck = "b89a72"
        self.rect(-40.5, 40.5, 0.0, Y0, fill=deck)
        self.rect(-40.5, XA0, Y0, 13.6, fill=deck)
        self.rect(XR1, 40.5, Y0, 17.8, fill=deck)
        self.cross(33.0, 40.6, -0.2, 4.4) if False else self.rect(33.0, 40.6, -0.2, 4.4, fill=("8b6b4a", 0.6))
        # passerelles existantes
        for pts, w in (([(-39.0, 13.4), (-39.0, 19.0), (-39.0, 24.8)], 1.8),
                       ([(-41.9, 25.6), (-50.0, 25.4), (-60.0, 24.8)], 1.6),
                       ([(-40.5, 3.8), (-46.0, 2.6), (-52.0, 1.0), (-58.5, -0.6)], 2.2),
                       ([(40.5, 4.4), (56.0, 2.8), (66.0, 1.2)], 2.0),
                       ([(33.6, 2.2), (46.5, 1.0)], 2.0)):
            self.band(pts, w, "8f7350", cap=cairo.LINE_CAP_BUTT)
        # bâtiments
        roof = "9c5a4b"
        self.rect(XA0, COLLAPSE_X0, Y0, Y1, fill=roof, stroke="5e3328", lw=1.2)
        self.rect(COLLAPSE_X0, XB0, Y0, Y1, fill=("c2a07a", 0.9), stroke="5e3328", lw=1.2)
        self.hatch([(COLLAPSE_X0, Y0), (XB0, Y0), (XB0, Y1), (COLLAPSE_X0, Y1)], ("6b4a33", 0.55), step=11, angle=0)
        self.rect(XB0, XB1, Y0, Y1, fill=roof, stroke="5e3328", lw=1.2)
        self.rect(XR0, XR1, Y0, YR1, fill="8e4d40", stroke="5e3328", lw=1.2)
        self.rect(PX0, PX1, PY0, PY1, fill="a8a59a", stroke="5f5d55", lw=1.2)
        self.rect(PX0 - 0.4, PX1 + 0.4, 24.9, PY0, fill="cfcabb", stroke="5f5d55", lw=1.0)
        for x in TANKS:
            c.new_path()
            c.arc(*P(x, 2.2), 2.15 * PX, 0, 2 * math.pi)
            c.set_source_rgba(*hexc("cf8445"))
            c.fill_preserve()
            c.set_source_rgba(*hexc("6e3e1c"))
            c.set_line_width(1.2)
            c.stroke()
        c.new_path()
        c.arc(*P(37.3, 19.2), 1.4 * PX, 0, 2 * math.pi)
        c.set_source_rgba(*hexc("6a3a2e"))
        c.fill()
        self.text((XA0 + COLLAPSE_X0) / 2, 13.5, "HALLE A", size=14, color="ffffff", bold=True)
        self.text((COLLAPSE_X0 + XB0) / 2, 15.5, "toit", size=11, color="3b2a1c", bold=True)
        self.text((COLLAPSE_X0 + XB0) / 2, 12.9, "ouvert", size=11, color="3b2a1c", bold=True)
        self.text((XB0 + XB1) / 2, 13.5, "HALLE B", size=14, color="ffffff", bold=True)
        self.text((XR0 + XR1) / 2, 12.2, "CHAUFF.", size=11, color="ffffff", bold=True)
        self.text((PX0 + PX1) / 2, 31.2, "PENSION", size=13, color="ffffff", bold=True)
        self.text(20.9, -1.6, "cuves", size=11, color="5a3414")
        self.text(37.3, 22.6, "cheminée", size=10, color="4a2a20")
        # nord, échelle
        nx, ny = LEFT + 1405, PLAN_TOP + 40
        c.move_to(nx, ny - 22)
        c.line_to(nx - 9, ny + 6)
        c.line_to(nx + 9, ny + 6)
        c.close_path()
        c.set_source_rgba(*hexc("333333"))
        c.fill()
        self.text(nx, ny + 22, "N", size=13, bold=True, plan=False)
        sx, sy = LEFT + 20, PLAN_TOP + PLAN_H - 22
        c.rectangle(sx, sy, 20 * PX, 6)
        c.set_source_rgba(*hexc("333333"))
        c.fill()
        self.text(sx + 10 * PX, sy - 10, "20 m", size=12, plan=False)
        # titre
        c.rectangle(0, 0, W, PLAN_TOP - 6)
        c.set_source_rgba(*hexc("23313a"))
        c.fill()
        self.text(LEFT, 36, title, size=25, color="ffffff", bold=True, anchor="l", plan=False)
        self.text(LEFT, 66, subtitle, size=15, color="c9d6dc", anchor="l", plan=False)

    def legend(self, items):
        c = self.c
        x, y = LEFT + 1100, PLAN_TOP + 28
        c.rectangle(x - 10, y - 18, 262, 24 * len(items) + 12)
        c.set_source_rgba(1, 1, 1, 0.9)
        c.fill()
        for k, (kind, label) in enumerate(items):
            yy = y + k * 24
            if kind == "route":
                c.rectangle(x, yy - 6, 30, 10)
                c.set_source_rgba(*hexc("f07d1a"))
                c.fill()
            elif kind == "neuf":
                c.rectangle(x, yy - 8, 30, 14)
                c.set_source_rgba(*hexc("f4d03f"))
                c.fill()
            elif kind == "pied":
                c.move_to(x, yy)
                c.line_to(x + 30, yy)
                c.set_source_rgba(*hexc("1597bb"))
                c.set_line_width(3.5)
                c.set_dash([7, 5])
                c.stroke()
                c.set_dash([])
            elif kind == "demol":
                c.rectangle(x, yy - 8, 30, 14)
                c.set_source_rgba(*hexc("d62828", 0.6))
                c.fill()
            elif kind == "actuel":
                c.move_to(x, yy)
                c.line_to(x + 30, yy)
                c.set_source_rgba(*hexc("d62828"))
                c.set_line_width(3.5)
                c.set_dash([7, 5])
                c.stroke()
                c.set_dash([])
            else:
                c.new_path()
                c.arc(x + 15, yy, 10, 0, 2 * math.pi)
                c.set_source_rgba(1, 1, 1)
                c.fill_preserve()
                c.set_source_rgba(*hexc("1597bb"))
                c.set_line_width(2)
                c.stroke()
                self.text(x + 15, yy + 1, kind, size=9, color="1597bb", bold=True, plan=False)
            self.text(x + 40, yy + 1, label, size=12, anchor="l", plan=False)

    def notes(self, cols):
        c = self.c
        top = PLAN_TOP + PLAN_H + 14
        c.rectangle(0, top - 8, W, H_IMG - top + 8)
        c.set_source_rgba(*hexc("f3f1ec"))
        c.fill()
        w = (W - 2 * LEFT - 40) / len(cols)
        for k, (head, body) in enumerate(cols):
            x = LEFT + k * (w + 20)
            self.text(x, top + 20, head, size=18, bold=True, color="23313a", anchor="l", plan=False)
            self.wrap(x, top + 50, w - 6, body, size=16)

    def save(self):
        self.s.write_to_png(self.path)


ROUTE, PIED = "f07d1a", "1597bb"


def route(s, pts, w=6.0):
    s.band(pts, w + 1.2, "7a3a00", alpha=0.55)
    s.band(pts, w, ROUTE, alpha=0.92)
    s.arrow_heads(pts, "ffffff")


def pied(s, pts):
    s.band(pts, 0.55, PIED, dash=[9, 6])


def neuf(s, pts):
    s.poly(pts, fill=("f4d03f", 0.85), stroke="9a7d0a", lw=1.5)
    s.hatch(pts, ("9a7d0a", 0.5), step=10)


LEG = [("route", "trajet véhicule (≥ 6 m de large)"), ("neuf", "ouvrage neuf ou élargi"),
       ("pied", "chemin à pied / verticalité"), ("E", "échelle"), ("Es", "escalier"), ("T", "accès aux toits")]
EAST_RAMP = [(44.0, -3.2), (74.0, -8.5), (83.0, -16.0), (84.0, -40.0)]       # ~75 m à 10 % pour descendre 7,5 m


def east_ramp(s, start=(44.0, -3.2)):
    pts = [start] + EAST_RAMP[1:]
    s.band(pts, 7.5, "f4d03f", alpha=0.85, cap=cairo.LINE_CAP_BUTT)
    return pts


def verticalite_commune(s):
    s.marker(20.9, 2.2, "E")                 # échelle sur les cuves
    s.marker(37.3, 19.2, "E")                # échelle de la cheminée
    s.marker(-4.5, 9.0, "T")                 # charpente ouverte -> toits A et B
    s.marker(-39.0, 21.0, "Es")              # escalier vers la pension
    s.level(-11.5, 33.5, "pension +8,8")
    s.level(-28.0, 22.6, "toits +14 à +19")
    s.level(37.3, 25.6, "+31")


# ---------------------------------------------------------------------------------------------- les croquis
def croquis_0():
    s = Sketch(os.path.join(HERE, "croquis_0_etat_actuel.png"))
    s.base("0 · État actuel : pourquoi ça coince", "Le parcours de test passe par le hangar, mais aucun véhicule ne peut traverser.")
    act = [(-70, 0), (-58.5, -0.6), (-52, 1.0), (-46, 2.6), (-40.5, 3.8), (-38, 12.5), (-35.1, 12.5), (-20, 11), (-4, 7.5),
           (10, 8.5), (28.2, 11), (33, 6), (33, 3), (40, 3), (46.5, 1.0), (60, -6)]
    s.band(act, 0.6, "d62828", dash=[9, 6])
    for n, (x, y) in enumerate([(-50, 5.6), (-39, 17), (20.9, 6.8), (37, -2.5), (-35.1, 16.2), (58, 6.5), (-62, 24.5)], 1):
        s.problem(x, y, n)
    s.level(0, -2.2, "quai +7,5")
    s.level(-62, 31, "terrain ?")
    s.legend([("actuel", "parcours de test actuel")])
    s.notes([("Ce qui bloque", "1 · Passerelle ouest : 2,2 m, trop étroite pour un véhicule.\n"
                               "2 · Liaison vers la pension : 1,8 m.\n3 · Les 3 cuves bouchent le quai (0,7 m de passage).\n"
                               "4 · Bout du quai effondré : pas de descente vers la mer."),
             ("", "5 · Porte de grange (4 m × 4,8 m) : seule entrée de la halle A.\n"
                  "6 · Passerelle est : 2 m, elle finit sur les rochers.\n"
                  "7 · Passerelle de la pension : 1,6 m."),
             ("À retenir pour la suite", "Le quai est à 7,5 m au-dessus du sable : une rampe pour véhicules fait "
                                         "≈ 75 m à 10 % (ou 50 m à 15 %). Il faut ≥ 6 m de large, et des virages "
                                         "d'au moins 7 m de rayon.")])
    s.save()


def croquis_1():
    s = Sketch(os.path.join(HERE, "croquis_1_quai_elargi.png"))
    s.base("A · Le quai élargi", "On double le quai côté mer : une chaussée de 6,5 m passe devant les cuves, d'un bout à l'autre.")
    neuf(s, [(-42, -6.5), (44, -6.5), (44, 0), (-42, 0)])
    neuf(s, [(-84, -11), (-42, -6.5), (-42, 0), (-84, -4.5)])
    east_ramp(s)
    route(s, [(-84, -7.8), (-42, -3.2), (44, -3.2)] + EAST_RAMP[1:])
    pied(s, [(-46, 2.6), (-40, 9), (-35.1, 12.5), (-10, 12), (5, 11), (28.2, 11), (33, 11), (37.7, 10), (39.5, 6), (39, 1)])
    pied(s, [(-39, 13.4), (-39, 24.8), (-28, 25.5)])
    verticalite_commune(s)
    s.level(0, -3.2, "+7,5")
    s.level(82, -30, "0")
    s.legend(LEG)
    s.notes([("Principe", "On ne touche pas aux bâtiments. Une chaussée neuve longe le quai côté mer. À l'ouest, un "
                          "pont la relie au plateau ; à l'est, une longue rampe à 10 % descend au banc de sable."),
             ("Pour", "• Le moins de travaux, lisible en jeu.\n• Le hangar reste le passage à pied du plan "
                      "du jeu, avec les toits, les cuves, la cheminée et la pension pour la verticalité."),
             ("Contre", "• Le véhicule longe le hangar sans y entrer.\n• Rampe est longue (≈ 75 m) ; "
                        "la chaussée masque une partie des pieux depuis la mer.")])
    s.save()


def croquis_2():
    s = Sketch(os.path.join(HERE, "croquis_2_traversee_des_halles.png"))
    s.base("B · La traversée des halles", "Le véhicule entre par la porte de grange et ressort par la chaufferie, "
                                         "en passant sous la charpente ouverte.")
    neuf(s, [(-84, -2), (-52, 2), (-48, 14), (-40.5, 14), (-40.5, 5.1), (-48, 5.1), (-52, -5), (-84, -9)])
    neuf(s, [(37.7, 0), (47, 0), (47, 17.8), (37.7, 17.8)])
    east_ramp(s, start=(45, -1.0))
    s.cross(-35.6, -34.6, 9.5, 15.5)
    s.cross(27.7, 28.7, 8.5, 14.5)
    s.cross(37.2, 38.2, 8.5, 14.5)
    route(s, [(-84, -5.5), (-50, -1.5), (-44, 9.5), (-35.1, 12.0), (-10, 12.0), (1.1, 12.0), (28.2, 11.5), (37.7, 11.5),
              (42.5, 9.5), (43.0, 3.0), (45, -1.0)] + EAST_RAMP[1:])
    pied(s, [(-40.5, 2.5), (33, 2.5)])
    pied(s, [(-39, 13.4), (-39, 24.8), (-28, 25.5)])
    pied(s, [(5, 7.0), (26, 7.0)])
    s.marker(15.5, 7.0, "P")
    verticalite_commune(s)
    s.level(-20, 9.0, "+7,5 dedans")
    s.level(82, -30, "0")
    s.legend(LEG + [("P", "passerelle haute dans la halle B")])
    s.notes([("Principe", "Le trajet principal passe vraiment dans le hangar. On élargit la grange à 6 m, on dégage "
                          "une allée sous la charpente ouverte, puis on perce de grandes portes dans la cloison B / "
                          "chaufferie et dans le mur est. Rampe neuve à chaque bout."),
             ("Pour", "• Le plan du jeu passe par le hangar, pour les véhicules aussi.\n• Mise en scène forte : la grange, "
                      "le passage sous la charpente ouverte, la sortie par la chaufferie.\n• Le quai reste un chemin "
                      "à pied parallèle."),
             ("Contre", "• Gros travaux dans les bâtiments (portes de 6 m, plancher, cloison).\n• L'intérieur "
                        "doit rester dégagé ; on ne peut pas y mettre grand-chose.")])
    s.save()


def croquis_3():
    s = Sketch(os.path.join(HERE, "croquis_3_route_basse.png"))
    s.base("C · La route basse, sous le quai", "Les véhicules roulent sur l'estran, entre les pieux ; la conserverie "
                                               "au-dessus se joue à pied, sur trois niveaux.")
    neuf(s, [(-44, -1.5), (44, -1.5), (44, 6.5), (-44, 6.5)])
    route(s, [(-84, -10), (-60, -6), (-44, 2.5)])
    s.band([(-44, 2.5), (44, 2.5)], 6.0, ROUTE, alpha=0.45, cap=cairo.LINE_CAP_BUTT)
    s.band([(-44, 2.5), (44, 2.5)], 0.5, "7a3a00", dash=[14, 8])
    s.arrow_heads([(-44, 2.5), (44, 2.5)], "ffffff")
    route(s, [(44, 2.5), (60, -4), (84, -30)])
    s.text(-25, 0.0, "sous le quai", size=12, color="5a2a00", bold=True, bg=("ffffff", 0.8))
    for x, lab in ((-36, "Es"), (-12, "E"), (5, "Es"), (12, "H"), (30, "E")):
        s.marker(x, -4.2, lab)
    pied(s, [(-40.5, 3.8), (-35.1, 12.5), (28.2, 11), (37.7, 10)])
    pied(s, [(-39, 13.4), (-39, 24.8), (-28, 25.5)])
    verticalite_commune(s)
    s.level(-62, -10.5, "sable +0,5 (marée basse)")
    s.level(0, -7.5, "quai +7,5")
    s.legend(LEG + [("H", "monte-charge")])
    s.notes([("Principe", "On dégage un couloir de 8 m sous le quai : une rangée de pieux est remplacée par des "
                          "portiques. Une plage praticable court le long de la côte, du plateau au banc de sable. "
                          "Escaliers, échelles et un monte-charge relient le sable au quai."),
             ("Pour", "• Aucune démolition dans les bâtiments.\n• Verticalité naturelle sur 3 niveaux : sable, "
                      "quai, toits (et la cheminée à +31).\n• Ambiance forte, sous la forêt de pieux."),
             ("Contre", "• Il faut une plage praticable sur toute la longueur (terrain de la carte).\n• Le véhicule "
                        "ne passe pas dans le hangar ; on y monte à pied.")])
    s.save()


def croquis_4():
    s = Sketch(os.path.join(HERE, "croquis_4_rue_de_l_effondrement.png"))
    s.base("D · La rue de l'effondrement", "La partie au toit ouvert devient un carrefour : on la traverse du nord au "
                                           "sud, puis on suit le quai élargi.", land_north=True)
    neuf(s, [(-8, 22), (2, 22), (4, 41), (-10, 41)])
    neuf(s, [(-8, -6.5), (44, -6.5), (44, 0), (-8, 0)])
    east_ramp(s)
    s.cross(XC0 + 0.2, XC1 - 0.2, Y1 - 0.6, Y1 + 0.4)
    s.cross(XC0 + 0.2, XC1 - 0.2, Y0 - 0.4, Y0 + 0.6)
    route(s, [(-84, 47), (-20, 46.5), (-3.2, 41), (-3.2, 20.5), (-3.2, 5.0), (-3.2, -1.5), (5, -3.2), (44, -3.2)] + EAST_RAMP[1:])
    pied(s, [(-46, 2.6), (-40, 9), (-35.1, 12.5), (-11.5, 12.5)])
    pied(s, [(1.6, 12.5), (28.2, 11), (37.7, 10), (39.5, 4)])
    pied(s, [(-39, 13.4), (-39, 24.8), (-28, 25.5)])
    verticalite_commune(s)
    s.level(6.5, 36.5, "rampe ≈ 10 %")
    s.level(82, -30, "0")
    s.legend(LEG)
    s.notes([("Principe", "La route arrive du plateau par l'arrière, descend une rampe entre la pension et la halle B, "
                          "traverse la partie au toit ouvert (on retire ses murs bas nord et sud), puis tourne sur le "
                          "quai élargi devant les cuves jusqu'à la rampe est."),
             ("Pour", "• Le véhicule passe au cœur du hangar, sous la charpente ouverte.\n• Les halles A et B "
                      "restent des intérieurs à pied de chaque côté du carrefour.\n• Travaux concentrés au milieu."),
             ("Contre", "• Il faut que le plateau soit aussi au nord (route par l'arrière).\n• Deux virages "
                        "serrés, à l'entrée et à la sortie de la rue.")])
    s.save()


def croquis_5():
    s = Sketch(os.path.join(HERE, "croquis_5_boucle.png"))
    s.base("E · La boucle à deux voies", "Deux chaussées parallèles, côté terre et côté mer, reliées aux deux bouts "
                                         "et au milieu, par la partie au toit ouvert.")
    neuf(s, [(-48, 20.2), (40.5, 20.2), (40.5, 25.0), (-48, 25.0)])
    neuf(s, [(-42, -6.5), (44, -6.5), (44, 0), (-42, 0)])
    neuf(s, [(-84, -11), (-42, -6.5), (-42, 0), (-48, 25.0), (-60, 25), (-84, 4)])
    east_ramp(s)
    s.cross(XC0 + 0.2, XC1 - 0.2, Y1 - 0.6, Y1 + 0.4)
    s.cross(XC0 + 0.2, XC1 - 0.2, Y0 - 0.4, Y0 + 0.6)
    s.cross(PX0, PX1, PY0 - 2.2, PY0)
    route(s, [(-84, -7.8), (-42, -3.2), (44, -3.2)] + EAST_RAMP[1:])
    route(s, [(-74, 4), (-50, 22.6), (38, 22.6), (42.5, 18), (43, 2), (44, -3.2)])
    route(s, [(-3.2, 22.6), (-3.2, -3.2)], w=6.0)
    pied(s, [(-46, 2.6), (-40, 9), (-35.1, 12.5), (-11.5, 12.5)])
    pied(s, [(1.6, 12.5), (28.2, 11)])
    verticalite_commune(s)
    s.level(14, 22.6, "voie nord +7,5")
    s.level(-30, -3.2, "voie sud +7,5")
    s.legend(LEG)
    s.notes([("Principe", "Une chaussée nord entre les halles et la pension (la pension recule de 2 m) et une "
                          "chaussée sud devant les cuves. Elles se rejoignent à l'ouest, à l'est et au milieu, à "
                          "travers la partie au toit ouvert."),
             ("Pour", "• Deux trajets possibles : poursuites, contournements, embuscades.\n• Le carrefour au "
                      "cœur du hangar.\n• Beaucoup de lignes de vue entre les toits et les deux voies."),
             ("Contre", "• Le plus de travaux : deux chaussées, la pension à reculer.\n• Risque de rendre "
                        "l'intérieur du hangar secondaire.")])
    s.save()


def croquis_6():
    s = Sketch(os.path.join(HERE, "croquis_6_jetee_parallele.png"))
    s.base("F · La jetée parallèle", "Une digue basse (+3 m) longe la conserverie côté mer ; deux rampes y montent. "
                                     "Le complexe reste un terrain de jeu à pied.")
    neuf(s, [(-84, -20), (-40, -16), (40, -16), (84, -26), (84, -34), (40, -23), (-40, -23), (-84, -27)])
    neuf(s, [(-38, -16), (-26, -16), (-14, 0), (-24, 0)])
    neuf(s, [(24, -16), (36, -16), (40, 0), (31, 0)])
    route(s, [(-84, -23.5), (-40, -19.5), (40, -19.5), (84, -30)])
    s.band([(-31, -19.5), (-19, 0)], 4.5, "f07d1a", alpha=0.6)
    s.band([(30, -19.5), (35.5, 0)], 4.5, "f07d1a", alpha=0.6)
    s.marker(2, -9, "Es")
    pied(s, [(-46, 2.6), (-40, 9), (-35.1, 12.5), (28.2, 11), (37.7, 10), (39.5, 4)])
    pied(s, [(2, -16), (2, 0)])
    pied(s, [(-39, 13.4), (-39, 24.8), (-28, 25.5)])
    verticalite_commune(s)
    s.level(0, -21.5, "digue +3")
    s.level(-24, -6, "rampe ≈ 10 %")
    s.legend(LEG)
    s.notes([("Principe", "Une digue en enrochement (ou un platelage lourd) à +3 m relie directement le plateau au "
                          "banc de sable, à 15 m du quai. Deux rampes montent au quai, plus un escalier au milieu."),
             ("Pour", "• Traversée en véhicule garantie et rapide.\n• Aucun bâtiment à modifier ; tout le hangar "
                      "reste au plan du jeu, à pied.\n• On choisit où les véhicules accèdent au quai."),
             ("Contre", "• Grand ouvrage neuf dans l'eau, à caler sur le terrain d'Elan.\n• Le véhicule longe "
                        "la conserverie au lieu de la traverser.")])
    s.save()


if __name__ == "__main__":
    for f in (croquis_0, croquis_1, croquis_2, croquis_3, croquis_4, croquis_5, croquis_6):
        f()
    print("ok")
