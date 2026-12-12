"""
Bâtiment de rue ouest-africain : modélisation procédurale fidèle aux 4 vues de référence.

Utilisation (Blender 4.2+ / 5.x) :
    blender --background --python build_batiment.py -- --view all --samples 128
ou avec le module pip `bpy` :
    python build_batiment.py --view front --samples 64 --res 1600

Options :
    --view    front | side | three_quarter | top | all | none (none = juste le .blend)
    --samples nombre d'échantillons Cycles (64 = test, 256+ = final)
    --res     largeur de l'image en pixels
    --out     dossier de sortie (renders/ par défaut)
    --blend   chemin du .blend à enregistrer (optionnel)
    --gpu     utiliser le GPU (CUDA/OptiX/HIP/Metal) si disponible

Repère : x = largeur de la façade (0 à gauche, 19,7 m à droite),
         y = profondeur (0 = façade, négatif = côté rue), z = hauteur.
Toutes les cotes sont en mètres, déduites des vues de référence (~81 px/m).
"""
import bpy, bmesh, math, random, sys, os, argparse
from mathutils import Vector, Matrix, Euler

random.seed(7)

# ----------------------------------------------------------------------------
# Arguments
# ----------------------------------------------------------------------------
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
ap = argparse.ArgumentParser()
ap.add_argument("--view", default="all")
ap.add_argument("--samples", type=int, default=64)
ap.add_argument("--res", type=int, default=1400)
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "renders"))
ap.add_argument("--blend", default="")
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--suffix", default="")
ap.add_argument("--textures", default="", help="dossier créé par textures.py (textures scannées)")
ap.add_argument("--sans-interieur", dest="no_interior", action="store_true", help="façades seules (plus rapide)")
ap.add_argument("--export-jeu", dest="export_game", default="", help="dossier d'export GLB (Godot/Unity) + FBX (Unreal)")
ARGS = ap.parse_args(argv)

# ----------------------------------------------------------------------------
# Scène vide
# ----------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
SCENE = bpy.context.scene


def srgb(h):
    """Couleur hexadécimale sRGB -> RGBA linéaire."""
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return (*lin, 1.0)


# ----------------------------------------------------------------------------
# Matériaux procéduraux
# ----------------------------------------------------------------------------
class N:
    """Petit utilitaire pour écrire des arbres de nœuds."""

    def __init__(self, mat):
        self.nt = mat.node_tree
        self.nt.nodes.clear()

    def n(self, kind, **kw):
        node = self.nt.nodes.new(kind)
        for k, v in kw.items():
            if hasattr(node, k) and not k[0].isupper():
                setattr(node, k, v)
            else:
                self.set(node, k, v)
        return node

    @staticmethod
    def sock(node, key, out=False):
        coll = node.outputs if out else node.inputs
        for s in coll:
            if s.identifier == key and s.enabled:
                return s
        for s in coll:
            if s.name == key and s.enabled:
                return s
        for s in coll:
            if s.name == key:
                return s
        raise KeyError(f"{node.bl_idname}: {key}")

    def set(self, node, key, v):
        s = self.sock(node, key.replace("_", " ") if key not in ("A_Color", "B_Color", "Factor_Float", "A_Float", "B_Float") else key)
        if isinstance(v, bpy.types.NodeSocket):
            self.nt.links.new(v, s)
        else:
            s.default_value = v

    def o(self, node, key=None):
        if key is None:
            return [s for s in node.outputs if s.enabled][0]
        return self.sock(node, key, out=True)

    def link(self, a, b):
        self.nt.links.new(a, b)

    # --- briques ---
    def coord(self, scale=(1, 1, 1)):
        tc = self.n("ShaderNodeTexCoord")
        mp = self.n("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = scale
        self.link(tc.outputs["Object"], mp.inputs["Vector"])
        return self.o(mp)

    def noise(self, scale=5.0, detail=6.0, rough=0.55, vec=None, out="Fac", dims="3D"):
        nz = self.n("ShaderNodeTexNoise")
        nz.noise_dimensions = dims
        nz.inputs["Scale"].default_value = scale
        nz.inputs["Detail"].default_value = detail
        nz.inputs["Roughness"].default_value = rough
        if vec is not None:
            self.link(vec, nz.inputs["Vector"])
        return self.o(nz, out)

    def ramp(self, fac, stops):
        r = self.n("ShaderNodeValToRGB")
        cr = r.color_ramp
        while len(cr.elements) > 1:
            cr.elements.remove(cr.elements[-1])
        for i, (p, c) in enumerate(stops):
            e = cr.elements[0] if i == 0 else cr.elements.new(p)
            e.position = p
            e.color = c if len(c) == 4 else (*c, 1.0)
        self.link(fac, r.inputs["Fac"])
        return r.outputs["Color"]

    def math(self, op, a, b=0.0, clamp=False):
        m = self.n("ShaderNodeMath", operation=op)
        m.use_clamp = clamp
        for i, v in enumerate((a, b)):
            if isinstance(v, bpy.types.NodeSocket):
                self.link(v, m.inputs[i])
            else:
                m.inputs[i].default_value = v
        return m.outputs[0]

    def mix(self, fac, a, b, blend="MIX"):
        m = self.n("ShaderNodeMix")
        m.data_type = "RGBA"
        m.blend_type = blend
        for key, v in (("Factor_Float", fac), ("A_Color", a), ("B_Color", b)):
            s = self.sock(m, key)
            if isinstance(v, bpy.types.NodeSocket):
                self.link(v, s)
            else:
                s.default_value = v
        return self.sock(m, "Result_Color", out=True)

    def maprange(self, v, a, b, c=0.0, d=1.0):
        m = self.n("ShaderNodeMapRange")
        self.link(v, m.inputs[0])
        m.inputs[1].default_value = a
        m.inputs[2].default_value = b
        m.inputs[3].default_value = c
        m.inputs[4].default_value = d
        return m.outputs[0]

    def sep(self, vec):
        s = self.n("ShaderNodeSeparateXYZ")
        self.link(vec, s.inputs[0])
        return s

    def ao(self, dist=0.4):
        a = self.n("ShaderNodeAmbientOcclusion")
        a.inputs["Distance"].default_value = dist
        a.samples = 8
        return a.outputs["AO"]

    def island(self):
        g = self.n("ShaderNodeNewGeometry")
        return g.outputs["Random Per Island"]

    def objrand(self):
        g = self.n("ShaderNodeObjectInfo")
        return g.outputs["Random"]

    def bump(self, h, strength=0.3, dist=0.01, normal=None):
        b = self.n("ShaderNodeBump")
        b.inputs["Strength"].default_value = strength
        b.inputs["Distance"].default_value = dist
        self.link(h, b.inputs["Height"])
        if normal is not None:
            self.link(normal, b.inputs["Normal"])
        return b.outputs["Normal"]

    def bsdf(self, color, rough=0.8, metal=0.0, normal=None, spec=0.4):
        p = self.n("ShaderNodeBsdfPrincipled")
        for k, v in (("Base Color", color), ("Roughness", rough), ("Metallic", metal)):
            s = p.inputs[k]
            if isinstance(v, bpy.types.NodeSocket):
                self.link(v, s)
            else:
                s.default_value = v
        if "Specular IOR Level" in p.inputs:
            p.inputs["Specular IOR Level"].default_value = spec
        if normal is not None:
            self.link(normal, p.inputs["Normal"])
        return p

    def out(self, shader_socket):
        o = self.n("ShaderNodeOutputMaterial")
        self.link(shader_socket, o.inputs["Surface"])


MATS = {}
REF = {}      # couleur de référence de chaque matériau (export moteur de jeu)


def new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    MATS[name] = m
    return m, N(m)


def lum(t, c):
    g = t.n("ShaderNodeRGBToBW")
    t.link(c, g.inputs[0])
    return g.outputs[0]


def weather(t, col, ao_dist=0.5, ground=1.3, strength=0.6, dust=0.55, edges=0.35, edge_col="c9b8a0",
            dust_col="b9a385", streaks=0.25):
    """Vieillissement générique : crasse dans les creux, remontées au sol, coulures,
    poussière sur les faces tournées vers le ciel, usure claire des arêtes saillantes."""
    # crasse d'occlusion
    ao = lum(t, t.ao(ao_dist * 1.5))
    c = t.mix(1.0, col, t.maprange(ao, 0.2, 1.0, 1 - strength, 1.0), "MULTIPLY")
    ao2 = lum(t, t.ao(0.06))
    c = t.mix(1.0, c, t.maprange(ao2, 0.3, 1.0, 0.35, 1.0), "MULTIPLY")
    # remontées terreuses au pied
    z = t.sep(t.coord()).outputs[2]
    foot = t.math("MULTIPLY", t.maprange(z, 0.0, ground, 1.0, 0.0),
                  t.maprange(t.noise(3.0, 6.0, 0.6, t.coord((2, 2, 6))), 0.3, 0.7, 0.55, 1.0))
    c = t.mix(t.math("MULTIPLY", foot, 1.2), c, srgb("5e4836"))
    # taches d'eau / crasse par grandes plaques
    blot = t.noise(0.9, 10.0, 0.66, t.coord((1, 1, 0.5)))
    c = t.mix(t.maprange(blot, 0.58, 0.75, 0.0, 0.45), c, srgb("2e241b"))
    # coulures verticales (sombres) et coulures de rouille
    st = t.noise(2.5, 5.0, 0.6, t.coord((16, 16, 0.5)))
    c = t.mix(1.0, c, t.maprange(st, 0.42, 0.8, 1.0, 1.0 - streaks), "MULTIPLY")
    rs = t.noise(4.0, 4.0, 0.6, t.coord((22, 22, 0.35)))
    c = t.mix(t.maprange(rs, 0.62, 0.8, 0.0, streaks * 1.2), c, srgb("6a4026"))
    # usure des arêtes (occlusion "intérieure" = arêtes convexes)
    if edges:
        e = t.n("ShaderNodeAmbientOcclusion")
        e.inside = True
        e.samples = 6
        e.inputs["Distance"].default_value = 0.025
        em = t.maprange(lum(t, e.outputs["AO"]), 0.55, 0.95, 1.0, 0.0)
        em = t.math("MULTIPLY", em, t.maprange(t.noise(12.0, 6.0, 0.6, t.coord()), 0.4, 0.65, 0.0, 1.0))
        c = t.mix(t.math("MULTIPLY", em, edges), c, srgb(edge_col))
    # poussière sur le dessus
    if dust:
        g = t.n("ShaderNodeNewGeometry")
        nz = t.sep(g.outputs["Normal"]).outputs[2]
        dm = t.math("MULTIPLY", t.maprange(nz, 0.35, 0.95, 0.0, 1.0),
                    t.maprange(t.noise(6.0, 8.0, 0.6, t.coord()), 0.3, 0.7, 0.3, 1.0))
        c = t.mix(t.math("MULTIPLY", dm, dust), c, srgb(dust_col))
    return c


def grime(t, col, ao_dist=0.5, ground=1.3, strength=0.6):
    return weather(t, col, ao_dist, ground, strength)


def wood_color(t, base, dark, light):
    """Bois brut patiné : veines étirées + fentes + variation par planche."""
    grain = t.noise(2.5, 12.0, 0.65, t.coord((30, 30, 1.0)))
    c = t.ramp(grain, [(0.28, dark), (0.52, base), (0.78, light)])
    fis = t.noise(1.0, 3.0, 0.5, t.coord((90, 90, 0.8)))
    c = t.mix(t.maprange(fis, 0.62, 0.68, 0.0, 0.8), c, srgb("1d140e"))   # fentes sombres
    isl = t.island()
    var = t.maprange(isl, 0.0, 1.0, 0.5, 1.35)
    c = t.mix(1.0, c, t.math("ADD", var, 0.0), "MULTIPLY")
    gray = t.noise(1.2, 4.0, 0.55, t.coord())
    c = t.mix(t.maprange(gray, 0.3, 0.7, 0.05, 0.5), c, srgb("6f675c"))  # bois grisé par le soleil
    h = t.math("ADD", grain, t.math("MULTIPLY", t.maprange(fis, 0.62, 0.68, 0.0, -1.5), 1.0))
    return c, h


def mat_wood(name, base, dark, light, rough=0.86, grime_s=0.6, dust=0.3):
    m, t = new_mat(name)
    REF[name] = base
    c, grain = wood_color(t, srgb(base), srgb(dark), srgb(light))
    c = weather(t, c, strength=grime_s, dust=dust, edges=0.3, edge_col="b49a7c")
    fine = t.noise(40.0, 6.0, 0.7, t.coord((3, 3, 0.4)))
    h = t.math("ADD", t.math("MULTIPLY", grain, 0.6), t.math("MULTIPLY", fine, 0.4))
    t.out(t.o(t.bsdf(c, rough, normal=t.bump(h, 0.45, 0.004), spec=0.3)))
    return m


def mat_painted(name, paint, base="6e4a2c", dark="3b2716", light="9a7148", peel=0.42, fade="d8d2c4",
                rough=0.84, grime_s=0.65, scale=3.0, stains=0.75):
    """Peinture ancienne : délavée, farineuse, écaillée par plaques, tachée, coulures."""
    m, t = new_mat(name)
    REF[name] = paint
    wood, grain = wood_color(t, srgb(base), srgb(dark), srgb(light))
    pv = t.noise(0.7, 4.0, 0.55, t.coord())
    pcol = t.mix(t.maprange(pv, 0.3, 0.75, 0.0, 0.6), srgb(paint), srgb(fade))
    isl = t.island()
    pcol = t.mix(t.maprange(isl, 0.0, 1.0, 0.0, 0.3), pcol, srgb(fade))
    # anciennes couches de peinture sous la couche actuelle
    under = t.mix(0.6, srgb("8f8a7a"), wood)
    pn = t.noise(scale * 2.2, 12.0, 0.68, t.coord())
    big = t.noise(scale * 0.4, 3.0, 0.5, t.coord())
    pm = t.math("ADD", pn, t.math("MULTIPLY", t.math("SUBTRACT", big, 0.5), 0.4))
    m1 = t.maprange(pm, peel - 0.06, peel - 0.03, 0.0, 1.0)  # sous-couche
    m2 = t.maprange(pm, peel, peel + 0.03, 0.0, 1.0)         # couche de surface
    c = t.mix(m1, wood, under)
    c = t.mix(m2, c, pcol)
    band = t.math("MULTIPLY", t.math("MULTIPLY", m2, t.math("SUBTRACT", 1.0, m2)), 4.0)
    c = t.mix(t.math("MULTIPLY", band, 0.7), c, srgb("24190f"))   # liseré sombre des écaillures
    # grandes taches brunes (rouille, eau) et salissures
    st = t.noise(1.0, 9.0, 0.62, t.coord((1, 1, 0.6)))
    c = t.mix(t.maprange(st, 0.55, 0.7, 0.0, stains), c, srgb("6b4b2e"))
    st2 = t.noise(4.5, 7.0, 0.62, t.coord())
    c = t.mix(t.maprange(st2, 0.6, 0.72, 0.0, 0.55), c, srgb("3a2a1d"))
    c = weather(t, c, strength=grime_s, dust=0.3, edges=0.4, edge_col="a08a6c", streaks=0.32)
    fine = t.noise(30.0, 6.0, 0.7, t.coord((4, 4, 0.5)))
    h = t.math("ADD", t.math("MULTIPLY", m2, 0.6), t.math("MULTIPLY", m1, 0.3))
    h = t.math("ADD", h, t.math("MULTIPLY", grain, 0.25))
    h = t.math("ADD", h, t.math("MULTIPLY", fine, 0.25))
    r = t.maprange(m2, 0.0, 1.0, 0.92, rough)
    t.out(t.o(t.bsdf(c, r, normal=t.bump(h, 0.55, 0.003), spec=0.3)))
    return m


def mat_metal(name, galv="8d9aa3", rust="623a22", rust2="85502e", amount=0.5, painted=None, dark_roof=False):
    """Tôle ondulée : galvanisé terni, rouille par plaques + coulures dans le sens de la pente,
    rouille concentrée sur les bords des feuilles (UV), mousse et crasse pour les vieux toits."""
    m, t = new_mat(name)
    REF[name] = painted or galv
    rnd = t.objrand()
    gv = t.noise(1.5, 5.0, 0.55, t.coord())
    base = t.mix(t.maprange(gv, 0.25, 0.75, 0.0, 1.0), srgb(galv), srgb("6a6e70"))
    vo = t.n("ShaderNodeTexVoronoi")
    vo.inputs["Scale"].default_value = 30.0
    t.link(t.coord(), vo.inputs["Vector"])
    base = t.mix(0.18, base, t.o(vo, "Color"), "OVERLAY")   # paillettes de galvanisation
    if painted:
        base = t.mix(0.85, base, srgb(painted))
    rv = t.noise(6.0, 8.0, 0.6, t.coord())
    rcol = t.ramp(rv, [(0.25, srgb("2e1c10")), (0.5, srgb(rust)), (0.78, srgb(rust2))])
    # coulures dans le sens de la pente (axe y pour tous nos toits, x pour l'appentis)
    streak = t.noise(3.0, 6.0, 0.6, t.coord((14.0, 0.7, 2.0)))
    n2 = t.noise(2.2, 10.0, 0.66, t.coord())
    # bords des feuilles
    uv = t.sep(t.o(t.n("ShaderNodeTexCoord"), "UV"))
    v = uv.outputs[1]
    u = uv.outputs[0]
    edge = t.math("MAXIMUM", t.maprange(v, 0.0, 0.12, 1.0, 0.0), t.maprange(v, 0.88, 1.0, 0.0, 1.0))
    edge = t.math("MAXIMUM", edge, t.math("MAXIMUM", t.maprange(u, 0.0, 0.06, 0.8, 0.0), t.maprange(u, 0.94, 1.0, 0.0, 0.8)))
    thr = t.math("ADD", t.math("MULTIPLY", rnd, 0.25), 1.0 - amount - 0.12)
    rm = t.math("SUBTRACT", t.math("ADD", t.math("ADD", n2, t.math("MULTIPLY", streak, 0.35)),
                                   t.math("MULTIPLY", edge, 0.35)), thr)
    rmask = t.maprange(rm, -0.1, 0.08, 0.0, 1.0)
    c = t.mix(rmask, base, rcol)
    sl = t.maprange(streak, 0.5, 0.75, 0.0, 0.45)
    c = t.mix(sl, c, srgb("4a3020"))
    if dark_roof:
        moss = t.noise(3.0, 8.0, 0.62, t.coord())
        c = t.mix(t.maprange(moss, 0.55, 0.72, 0.0, 0.65), c, srgb("2c281b"))
        c = t.mix(t.maprange(t.noise(8.0, 6.0, 0.6, t.coord()), 0.6, 0.75, 0.0, 0.5), c, srgb("4a5230"))
        c = t.mix(0.3, c, srgb("6b5844"), "MULTIPLY")
    c = weather(t, c, ao_dist=0.3, ground=0.0001, strength=0.55, dust=0.12, edges=0.0, streaks=0.25)
    metal = t.maprange(rmask, 0.0, 1.0, 0.5 if not painted else 0.1, 0.0)
    rough = t.maprange(rmask, 0.0, 1.0, 0.55, 0.93)
    fine = t.noise(25.0, 8.0, 0.7, t.coord())
    h = t.math("ADD", t.math("MULTIPLY", rmask, 0.5), t.math("MULTIPLY", fine, 0.3))
    t.out(t.o(t.bsdf(c, rough, metal, normal=t.bump(h, 0.35, 0.002))))
    return m


def mat_stucco(name, col="c9b58f", grime_s=0.7):
    m, t = new_mat(name)
    REF[name] = col
    v = t.noise(1.5, 6.0, 0.6, t.coord())
    c = t.ramp(v, [(0.3, srgb("9c805c")), (0.55, srgb(col)), (0.8, srgb("dcc6a0"))])
    patch = t.noise(3.0, 8.0, 0.62, t.coord())
    c = t.mix(t.maprange(patch, 0.56, 0.62, 0.0, 0.7), c, srgb("8a7253"))   # enduit tombé
    cr = t.noise(2.0, 2.0, 0.5, t.coord((1, 1, 1)), out="Fac")
    crack = t.n("ShaderNodeTexVoronoi")
    crack.feature = "DISTANCE_TO_EDGE"
    crack.inputs["Scale"].default_value = 3.0
    t.link(t.coord(), crack.inputs["Vector"])
    cm = t.maprange(crack.outputs["Distance"], 0.0, 0.015, 1.0, 0.0)
    cm = t.math("MULTIPLY", cm, t.maprange(cr, 0.45, 0.6, 0.0, 1.0))
    c = t.mix(t.math("MULTIPLY", cm, 0.7), c, srgb("3b2e22"))
    c = weather(t, c, ground=1.6, strength=grime_s, dust=0.2, edges=0.3, edge_col="e2d3b4", streaks=0.35)
    fine = t.noise(60.0, 8.0, 0.7, t.coord())
    h = t.math("ADD", t.math("MULTIPLY", fine, 0.5), t.math("MULTIPLY", patch, 0.5))
    h = t.math("SUBTRACT", h, cm)
    t.out(t.o(t.bsdf(c, 0.95, normal=t.bump(h, 0.4, 0.004), spec=0.25)))
    return m


def mat_concrete(name, col="9a978f", tiles=False, paint=None, sand=False):
    m, t = new_mat(name)
    REF[name] = paint or col
    v = t.noise(2.0, 8.0, 0.6, t.coord())
    c = t.ramp(v, [(0.25, srgb("6f665d")), (0.55, srgb(col)), (0.8, srgb("b8ab9c"))])
    if paint:
        pn = t.noise(4.0, 10.0, 0.6, t.coord())
        c = t.mix(t.maprange(pn, 0.38, 0.42, 0.0, 1.0), c, srgb(paint))
    h = t.noise(40.0, 8.0, 0.7, t.coord())
    if tiles:
        b = t.n("ShaderNodeTexBrick")
        t.link(t.coord(), b.inputs["Vector"])
        b.inputs["Scale"].default_value = 1.0
        b.inputs["Brick Width"].default_value = 0.6
        b.inputs["Row Height"].default_value = 0.6
        b.inputs["Mortar Size"].default_value = 0.012
        b.inputs["Bias"].default_value = 0.0
        b.inputs["Color1"].default_value = srgb("a19385")
        b.inputs["Color2"].default_value = srgb("857a6f")
        b.inputs["Mortar"].default_value = srgb("3e3a34")
        b.offset = 0.0
        c = t.mix(0.6, c, b.outputs["Color"], "MULTIPLY")
        c = t.mix(0.45, c, b.outputs["Color"], "OVERLAY")
        h = t.math("ADD", h, t.math("MULTIPLY", t.math("SUBTRACT", 1.0, b.outputs["Fac"]), 2.0))
    if sand:
        y = t.sep(t.coord()).outputs[1]
        drift = t.math("MULTIPLY", t.maprange(y, -1.2, 0.0, 0.0, 0.9),
                       t.maprange(t.noise(2.0, 6.0, 0.6, t.coord()), 0.3, 0.7, 0.3, 1.0))
        c = t.mix(drift, c, srgb("a88f70"))
        sp = t.noise(1.5, 8.0, 0.6, t.coord())
        c = t.mix(t.maprange(sp, 0.6, 0.7, 0.0, 0.6), c, srgb("3d3228"))  # taches
    c = weather(t, c, ao_dist=0.6, ground=0.0001, strength=0.55, dust=0.3, edges=0.3, edge_col="c4b8a6", streaks=0.15)
    t.out(t.o(t.bsdf(c, 0.92, normal=t.bump(h, 0.3, 0.01), spec=0.3)))
    return m


def mat_asphalt(name):
    m, t = new_mat(name)
    REF[name] = "46433f"
    v = t.noise(0.6, 5.0, 0.55, t.coord())
    c = t.ramp(v, [(0.3, srgb("3d3a38")), (0.7, srgb("57524e"))])
    g = t.noise(180.0, 2.0, 0.5, t.coord())
    c = t.mix(t.maprange(g, 0.55, 0.75, 0.0, 0.5), c, srgb("7a736b"))
    # rapiéçages, taches d'huile, poussière latéritique près du trottoir
    patch = t.noise(0.35, 3.0, 0.5, t.coord())
    c = t.mix(t.maprange(patch, 0.6, 0.62, 0.0, 0.5), c, srgb("2a2826"))
    oil = t.noise(1.2, 4.0, 0.6, t.coord())
    c = t.mix(t.maprange(oil, 0.68, 0.75, 0.0, 0.6), c, srgb("1e1c1a"))
    y = t.sep(t.coord()).outputs[1]
    dust = t.math("MULTIPLY", t.maprange(y, -5.5, -3.4, 0.0, 0.55),
                  t.maprange(t.noise(1.5, 6.0, 0.6, t.coord()), 0.3, 0.7, 0.2, 1.0))
    c = t.mix(dust, c, srgb("8e7358"))
    far = t.maprange(t.noise(0.15, 3.0, 0.5, t.coord()), 0.55, 0.7, 0.0, 0.35)
    c = t.mix(far, c, srgb("5e4a38"))
    crack = t.n("ShaderNodeTexVoronoi")
    crack.feature = "DISTANCE_TO_EDGE"
    crack.inputs["Scale"].default_value = 0.35
    t.link(t.coord(), crack.inputs["Vector"])
    cm = t.maprange(crack.outputs["Distance"], 0.0, 0.0025, 1.0, 0.0)
    cm = t.math("MULTIPLY", cm, t.maprange(t.noise(0.8, 4.0, 0.6, t.coord()), 0.5, 0.6, 0.0, 1.0))
    c = t.mix(t.math("MULTIPLY", cm, 0.6), c, srgb("1d1b19"))
    h = t.math("SUBTRACT", g, cm)
    t.out(t.o(t.bsdf(c, 0.93, normal=t.bump(h, 0.35, 0.01), spec=0.25)))
    return m


def mat_plastic(name, col, rough=0.45, dust=0.7):
    m, t = new_mat(name)
    REF[name] = col
    geo = t.n("ShaderNodeNewGeometry")
    nz = t.sep(geo.outputs["Normal"]).outputs[2]
    dm = t.math("MULTIPLY", t.maprange(nz, 0.2, 0.9, 0.0, dust), t.noise(5.0, 6.0, 0.6, t.coord()))
    c = t.mix(dm, srgb(col), srgb("8b7b66"))
    c = t.mix(1.0, c, t.maprange(t.noise(2.0, 5.0, 0.6, t.coord((8, 8, 0.6))), 0.4, 0.8, 1.0, 0.75), "MULTIPLY")
    c = t.mix(1.0, c, t.maprange(lum(t, t.ao(0.3)), 0.3, 1.0, 0.5, 1.0), "MULTIPLY")
    r = t.maprange(dm, 0.0, 0.7, rough, 0.9)
    t.out(t.o(t.bsdf(c, r, spec=0.5)))
    return m


def mat_fabric(name, col, stain="8a6f45"):
    m, t = new_mat(name)
    REF[name] = col
    s = t.noise(3.0, 8.0, 0.6, t.coord())
    c = t.mix(t.maprange(s, 0.45, 0.75, 0.0, 0.8), srgb(col), srgb(stain))
    drip = t.noise(2.5, 5.0, 0.6, t.coord((12, 12, 0.7)))
    c = t.mix(t.maprange(drip, 0.5, 0.75, 0.0, 0.5), c, srgb("4a3a28"))
    c = t.mix(1.0, c, t.maprange(lum(t, t.ao(0.15)), 0.3, 1.0, 0.45, 1.0), "MULTIPLY")
    c = t.mix(1.0, c, t.maprange(t.noise(2.0, 4.0, 0.6, t.coord((10, 10, 0.8))), 0.4, 0.8, 1.0, 0.8), "MULTIPLY")
    weave = t.noise(400.0, 2.0, 0.5, t.coord())
    p = t.bsdf(c, 0.95, spec=0.2, normal=t.bump(weave, 0.15, 0.001))
    if "Sheen Weight" in p.inputs:
        p.inputs["Sheen Weight"].default_value = 0.3
    tr = t.n("ShaderNodeBsdfTranslucent")
    t.link(c, tr.inputs["Color"])
    ms = t.n("ShaderNodeMixShader")
    ms.inputs[0].default_value = 0.3
    t.link(t.o(p), ms.inputs[1])
    t.link(tr.outputs[0], ms.inputs[2])
    t.out(ms.outputs[0])
    return m


def mat_flat(name, col, rough=1.0):
    m, t = new_mat(name)
    REF[name] = col
    t.out(t.o(t.bsdf(srgb(col), rough)))
    return m


def mat_terracotta(name):
    m, t = new_mat(name)
    REF[name] = "8f6a48"
    v = t.noise(4.0, 6.0, 0.6, t.coord())
    c = t.ramp(v, [(0.3, srgb("6e4a32")), (0.7, srgb("a7825c"))])
    c = weather(t, c, ground=0.6, strength=0.5, dust=0.7, edges=0.2)
    t.out(t.o(t.bsdf(c, 0.9, spec=0.3)))
    return m


def mat_leaves(name, a="2d3a17", b="6f7d30"):
    m, t = new_mat(name)
    REF[name] = b
    isl = t.island()
    c = t.ramp(isl, [(0.0, srgb(a)), (0.6, srgb("4b5a22")), (1.0, srgb(b))])
    v = t.noise(0.8, 3.0, 0.5, t.coord())
    c = t.mix(t.maprange(v, 0.4, 0.7, 0.0, 0.5), c, srgb("8a8a3a"))
    p = t.bsdf(c, 0.6, spec=0.4)
    tr = t.n("ShaderNodeBsdfTranslucent")
    t.link(c, tr.inputs["Color"])
    ms = t.n("ShaderNodeMixShader")
    ms.inputs[0].default_value = 0.35
    t.link(t.o(p), ms.inputs[1])
    t.link(tr.outputs[0], ms.inputs[2])
    t.out(ms.outputs[0])
    return m


def mat_rubber(name, col="141414"):
    m, t = new_mat(name)
    REF[name] = col
    t.out(t.o(t.bsdf(srgb(col), 0.6, spec=0.4)))
    return m


def mat_glass(name):
    m, t = new_mat(name)
    REF[name] = "1a1d20"
    dirt = t.noise(3.0, 8.0, 0.6, t.coord())
    streak = t.noise(2.0, 5.0, 0.6, t.coord((14, 14, 0.6)))
    d = t.math("MAXIMUM", t.maprange(dirt, 0.4, 0.75, 0.0, 0.8), t.maprange(streak, 0.55, 0.8, 0.0, 0.5))
    c = t.mix(d, srgb("0d1012"), srgb("7a6a55"))
    r = t.maprange(d, 0.0, 0.8, 0.04, 0.75)
    p = t.bsdf(c, r, spec=0.9)
    t.out(t.o(p))
    return m


def mat_sand(name):
    m, t = new_mat(name)
    REF[name] = "a88f70"
    v = t.noise(3.0, 8.0, 0.6, t.coord())
    c = t.ramp(v, [(0.3, srgb("8b7356")), (0.6, srgb("a88f70")), (0.85, srgb("c2aa88"))])
    g = t.noise(250.0, 2.0, 0.5, t.coord())
    c = t.mix(t.maprange(g, 0.6, 0.8, 0.0, 0.5), c, srgb("5a4a3a"))
    t.out(t.o(t.bsdf(c, 0.97, normal=t.bump(g, 0.4, 0.003), spec=0.2)))
    return m


def build_materials():
    # couleurs calées sur la référence (médianes mesurées sur l'image)
    mat_wood("bois_brun", "765038", "3a281b", "a47c58")
    mat_wood("bois_sombre", "3a2c22", "1b1511", "5e4a38", grime_s=0.5)
    mat_wood("bois_gris", "7a6e60", "443b32", "a39684")
    mat_painted("bleu_mur", "587a7e", fade="a3aea9", peel=0.37, scale=2.5, grime_s=0.75)
    mat_painted("bleu_poteau", "557f85", fade="a9b9b4", peel=0.4, grime_s=0.75)
    mat_painted("turquoise", "3f8f97", fade="9fbcb8", peel=0.37, scale=3.0, grime_s=0.75)
    mat_painted("turquoise_rdc", "37777a", fade="98b2ad", peel=0.38, scale=2.5, grime_s=0.85)
    mat_painted("jaune", "d29a38", fade="dfbf80", peel=0.34, scale=2.4)
    mat_painted("vert_bac", "6a6e2e", base="5a4a2a", fade="9c9c5e", peel=0.38, scale=4.0)
    mat_metal("tole_rouille", galv="a39d98", rust="6e4126", rust2="94603a", amount=0.42)
    mat_metal("tole_bleue", galv="98a3ad", rust="6e4126", rust2="94603a", amount=0.2, painted="8d9caa")
    mat_metal("tole_vieille", galv="7a6a58", rust="4a3424", rust2="6b4a30", amount=0.4, dark_roof=True)
    mat_metal("store_metal", galv="4f8c92", amount=0.22, painted="4c858a")
    mat_metal("bache_verte", galv="6e8a3a", amount=0.15, painted="5f7a33")
    mat_stucco("enduit", "d4b48c")
    mat_concrete("beton", "a89c8c")
    mat_concrete("socle_turquoise", "8a9c98", paint="3f7a7b")
    mat_concrete("trottoir", "9c8e86", tiles=True, sand=True)
    mat_asphalt("asphalte")
    mat_plastic("citerne", "2a2b2f", dust=0.8)
    mat_plastic("plastique_jaune", "c49a2a")
    mat_plastic("plastique_bleu", "2c5a85")
    mat_plastic("plastique_rouge", "8f3326")
    mat_plastic("plastique_blanc", "c8c3b6")
    mat_plastic("plastique_vert", "3b6b3e")
    mat_fabric("toile_beige", "dcb989")
    mat_fabric("toile_blanche", "d9d3c6", stain="a08e70")
    mat_fabric("linge_blanc", "d8d8dc", stain="b8b0a0")
    mat_fabric("linge_mauve", "a993c9", stain="8a78a8")
    mat_fabric("linge_lilas", "c7b6d6", stain="9d8eb0")
    mat_fabric("sac_jute", "9c8056", stain="6a5434")
    mat_flat("interieur", "120e0b")
    mat_terracotta("terre_cuite")
    mat_leaves("feuillage")
    mat_leaves("feuillage_clair", "3a4a1c", "8a9440")
    mat_rubber("cable")
    mat_glass("verre")
    mat_flat("carton", "8a7457", 0.95)
    mat_fabric("rideau_rouge", "8a3a2c", stain="5a2a20")
    mat_fabric("rideau_vert", "4f6b4a", stain="3a4a30")
    mat_sand("sable")
    mat_leaves("herbe", "6b6a3a", "b0a46a")
    mat_concrete("terre", "7d6650")
    build_interior_materials()


# ----------------------------------------------------------------------------
# Textures scannées (optionnel) : superposées aux matériaux procéduraux
# ----------------------------------------------------------------------------
TEX_USE = {
    # matériau : (rôles possibles, taille d'un motif en m, force de superposition, force du relief)
    "bois_brun": (["bois"], 1.2, 1.0, 0.6), "bois_sombre": (["bois"], 1.2, 0.9, 0.6),
    "bois_gris": (["bois"], 1.2, 1.0, 0.6),
    "bleu_mur": (["peinture", "bois"], 1.6, 0.55, 0.5), "bleu_poteau": (["peinture", "bois"], 1.2, 0.5, 0.5),
    "turquoise": (["peinture", "bois"], 1.4, 0.55, 0.5), "turquoise_rdc": (["peinture", "bois"], 1.6, 0.55, 0.5),
    "jaune": (["peinture", "bois"], 1.6, 0.5, 0.5), "vert_bac": (["peinture", "rouille"], 1.0, 0.6, 0.4),
    "tole_rouille": (["tole", "rouille"], 1.6, 0.85, 0.35), "tole_bleue": (["tole", "rouille"], 1.6, 0.7, 0.3),
    "tole_vieille": (["tole", "rouille"], 1.6, 0.9, 0.35), "store_metal": (["rouille", "tole"], 1.2, 0.5, 0.25),
    "enduit": (["enduit", "beton"], 2.0, 1.0, 0.7), "beton": (["beton"], 2.0, 0.9, 0.6),
    "socle_turquoise": (["beton"], 1.5, 0.8, 0.5), "trottoir": (["beton"], 1.5, 0.6, 0.4),
    "asphalte": (["asphalte"], 3.0, 1.0, 0.6), "terre": (["terre", "beton"], 1.0, 0.9, 0.5),
}


def _find_map(folder, short):
    for ext in ("jpg", "png", "exr"):
        f = os.path.join(folder, f"{short}.{ext}")
        if os.path.exists(f):
            return f
    return None


def apply_textures(tex_dir):
    """Insère les textures (box mapping, sans UV) dans les matériaux existants : la couleur
    scannée est superposée (Overlay) à la couleur calibrée, la rugosité est mélangée et la carte
    de hauteur s'ajoute au relief procédural."""
    if not tex_dir or not os.path.isdir(tex_dir):
        return
    used = 0
    for mname, (roles, size, amount, bstr) in TEX_USE.items():
        m = MATS.get(mname)
        role = next((r for r in roles if os.path.isdir(os.path.join(tex_dir, r))), None)
        if m is None or role is None:
            continue
        folder = os.path.join(tex_dir, role)
        nt = m.node_tree
        bsdf = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
        if bsdf is None:
            continue
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1 / size, 1 / size, 1 / size)
        mp.inputs["Location"].default_value = (random.random(), random.random(), random.random())
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

        def img(path, noncolor):
            n = nt.nodes.new("ShaderNodeTexImage")
            n.image = bpy.data.images.load(path, check_existing=True)
            if noncolor:
                n.image.colorspace_settings.name = "Non-Color"
            n.projection = "BOX"
            n.projection_blend = 0.3
            nt.links.new(mp.outputs[0], n.inputs["Vector"])
            return n

        d = _find_map(folder, "diff")
        if d:
            tex = img(d, False)
            sock = bsdf.inputs["Base Color"]
            src = sock.links[0].from_socket if sock.is_linked else None
            mx = nt.nodes.new("ShaderNodeMix")
            mx.data_type = "RGBA"
            mx.blend_type = "OVERLAY"
            N.sock(mx, "Factor_Float").default_value = amount
            if src is not None:
                nt.links.new(src, N.sock(mx, "A_Color"))
            else:
                N.sock(mx, "A_Color").default_value = sock.default_value
            nt.links.new(tex.outputs["Color"], N.sock(mx, "B_Color"))
            nt.links.new(N.sock(mx, "Result_Color", out=True), sock)
        r = _find_map(folder, "rough")
        if r:
            tex = img(r, True)
            sock = bsdf.inputs["Roughness"]
            src = sock.links[0].from_socket if sock.is_linked else None
            mix = nt.nodes.new("ShaderNodeMath")
            mix.operation = "MULTIPLY_ADD"     # 0.5 * texture + 0.5 * procédural
            nt.links.new(tex.outputs["Color"], mix.inputs[0])
            mix.inputs[1].default_value = 0.5
            half = nt.nodes.new("ShaderNodeMath")
            half.operation = "MULTIPLY"
            half.inputs[1].default_value = 0.5
            if src is not None:
                nt.links.new(src, half.inputs[0])
            else:
                half.inputs[0].default_value = sock.default_value
            nt.links.new(half.outputs[0], mix.inputs[2])
            nt.links.new(mix.outputs[0], sock)
        h = _find_map(folder, "disp")
        if h:
            tex = img(h, True)
            sock = bsdf.inputs["Normal"]
            src = sock.links[0].from_socket if sock.is_linked else None
            bp = nt.nodes.new("ShaderNodeBump")
            bp.inputs["Strength"].default_value = bstr
            bp.inputs["Distance"].default_value = 0.02
            nt.links.new(tex.outputs["Color"], bp.inputs["Height"])
            if src is not None:
                nt.links.new(src, bp.inputs["Normal"])
            nt.links.new(bp.outputs["Normal"], sock)
        used += 1
    print(f"TEXTURES appliquées à {used} matériaux depuis {tex_dir}")


# ----------------------------------------------------------------------------
# Constructeur de géométrie : on fusionne les boîtes par matériau
# ----------------------------------------------------------------------------
NIVEAUX = {0: "Niveau_0_RDC", 1: "Niveau_1_Etage", 2: "Niveau_2_Etage_terrasse", 3: "Niveau_3_Toits"}


def level_of(z):
    """Niveau d'un élément d'après la hauteur de son centre."""
    return 0 if z < 3.0 else 1 if z < 5.5 else 2 if z < 8.6 else 3


class Builder:
    """Fusionne les boîtes par (matériau, niveau, façade) : un objet par groupe.
    Le tri par niveau sert aux plans d'étage et aux collections du moteur de jeu ;
    le drapeau façade (centre devant y = 0,2 m) sert à la vue en coupe."""

    def __init__(self):
        self.parts = {}

    def _get(self, mat, c):
        return self.parts.setdefault((mat, level_of(c.z), c.y < 0.2), ([], []))

    def box(self, mat, center, size, rot=None):
        c = Vector(center)
        verts, faces = self._get(mat, c)
        sx, sy, sz = (s / 2 for s in size)
        R = rot if rot is not None else Matrix.Identity(3)
        base = len(verts)
        for dx, dy, dz in ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                           (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)):
            verts.append(c + R @ Vector((dx * sx, dy * sy, dz * sz)))
        for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            faces.append(tuple(base + i for i in f))

    def aabb(self, mat, x0, x1, y0, y1, z0, z1):
        self.box(mat, ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), (abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)))

    def cyl(self, mat, center, r, h, rot=None, seg=10):
        """Prisme à seg côtés (axe local z), centré sur center."""
        c = Vector(center)
        verts, faces = self._get(mat, c)
        R = rot if rot is not None else Matrix.Identity(3)
        base = len(verts)
        for zz in (-h / 2, h / 2):
            for i in range(seg):
                a = 2 * math.pi * i / seg
                verts.append(c + R @ Vector((r * math.cos(a), r * math.sin(a), zz)))
        faces.append(tuple(base + i for i in reversed(range(seg))))
        faces.append(tuple(base + seg + i for i in range(seg)))
        for i in range(seg):
            j = (i + 1) % seg
            faces.append((base + i, base + j, base + seg + j, base + seg + i))

    def finish(self, bevel=0.006, prefix="B"):
        made = []
        for (mat, lvl, front), (verts, faces) in self.parts.items():
            if not verts:
                continue
            me = bpy.data.meshes.new(f"m_{mat}")
            me.from_pydata([tuple(v) for v in verts], [], faces)
            me.update()
            uvl = me.uv_layers.new(name="UVMap")
            uvl.data.foreach_set("uv", [0.5] * (2 * len(uvl.data)))
            ob = bpy.data.objects.new(f"{prefix}_{mat}_N{lvl}{'_fac' if front else ''}", me)
            ob.data.materials.append(MATS[mat])
            ob["niveau"] = lvl
            ob["facade"] = bool(front)
            SCENE.collection.objects.link(ob)
            made.append(ob)
            if bevel and mat not in ("interieur",):
                md = ob.modifiers.new("bevel", "BEVEL")
                md.width = bevel
                md.segments = 1
                md.limit_method = "ANGLE"
                md.angle_limit = math.radians(40)
        self.parts = {}
        return made

    def finish_joined(self, name, pivot, bevel=0.004):
        """Un seul objet (plusieurs matériaux), origine sur le pivot (charnière d'une porte)."""
        pivot = Vector(pivot)
        verts, faces, mats, fm = [], [], [], []
        for (mat, lvl, front), (v, f) in self.parts.items():
            if mat not in mats:
                mats.append(mat)
            mi = mats.index(mat)
            base = len(verts)
            verts += [p - pivot for p in v]
            faces += [tuple(base + i for i in fa) for fa in f]
            fm += [mi] * len(f)
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(v) for v in verts], [], faces)
        for mt in mats:
            me.materials.append(MATS[mt])
        me.polygons.foreach_set("material_index", fm)
        me.update()
        uvl = me.uv_layers.new(name="UVMap")
        uvl.data.foreach_set("uv", [0.5] * (2 * len(uvl.data)))
        ob = bpy.data.objects.new(name, me)
        ob.location = pivot
        ob["niveau"] = level_of(pivot.z + 1.0)
        ob["facade"] = bool(pivot.y < 0.2)
        SCENE.collection.objects.link(ob)
        if bevel:
            md = ob.modifiers.new("bevel", "BEVEL")
            md.width = bevel
            md.segments = 1
            md.limit_method = "ANGLE"
            md.angle_limit = math.radians(40)
        self.parts = {}
        return ob


B = Builder()


def mesh_object(name, verts, faces, mat, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.update()
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    ob.data.materials.append(MATS[mat])
    SCENE.collection.objects.link(ob)
    return ob


# ----------------------------------------------------------------------------
# Murs en planches avec ouvertures
# ----------------------------------------------------------------------------
class Wall:
    """Repère local d'un mur : u le long du mur, d vers l'intérieur, z vertical."""

    def __init__(self, origin, along="x", inward=1):
        self.O = Vector(origin)
        if along == "x":
            self.U = Vector((1, 0, 0))
            self.V = Vector((0, inward, 0))
        else:
            self.U = Vector((0, 1, 0))
            self.V = Vector((-inward, 0, 0))
        self.Z = Vector((0, 0, 1))
        if self.U.cross(self.V).dot(self.Z) < 0:  # repère direct obligatoire
            self.M = Matrix((self.U, -self.V, self.Z)).transposed()
            self.flip = True
        else:
            self.M = Matrix((self.U, self.V, self.Z)).transposed()
            self.flip = False

    def w(self, u, d, z):
        return self.O + self.U * u + self.V * d + self.Z * z

    def box(self, mat, u, d, z, su, sd, sz, tilt=0.0, roll=0.0, yaw=0.0):
        R = self.M
        if tilt:
            R = R @ Matrix.Rotation(tilt if not self.flip else -tilt, 3, "X")
        if roll:
            R = R @ Matrix.Rotation(roll, 3, "Y")
        if yaw:
            R = R @ Matrix.Rotation(yaw, 3, "Z")
        B.box(mat, self.w(u, d, z), (su, sd, sz), R)


def _subtract(z0, z1, holes):
    segs = [(z0, z1)]
    for a, b in holes:
        out = []
        for s0, s1 in segs:
            if b <= s0 or a >= s1:
                out.append((s0, s1))
            else:
                if a > s0:
                    out.append((s0, a))
                if b < s1:
                    out.append((b, s1))
        segs = out
    return [s for s in segs if s[1] - s[0] > 0.01]


def plank_wall(wall, u0, u1, z0, z1, mat, openings=(), plank=0.17, gap=0.011, thick=0.03, jitter=0.007,
               horizontal=False, usure=True):
    """Mur de planches verticales (ou horizontales) en évitant les ouvertures (u0,u1,z0,z1).
    Une planche qui ne mord qu'en partie sur une ouverture est recoupée à sa partie hors de la baie (avant, elle
    sautait sur toute la hauteur de la baie et laissait une fente de jour à côté). usure=False : ni planche
    manquante ni planche raccourcie (parements intérieurs) ; le tirage aléatoire reste le même."""
    if not horizontal:
        u = u0
        while u < u1 - 0.01:
            w = min(plank * random.uniform(0.85, 1.2), u1 - u)
            over = [o for o in openings if o[0] < u + w - 0.005 and o[1] > u + 0.005]
            holes = [(o[2], o[3]) for o in over]
            for o in over:                             # bout de planche à côté de la baie, sur sa hauteur
                for sa, sb in _subtract(u, u + w, [(o[0], o[1])]):
                    if sb - sa < 0.008:
                        continue
                    others = [(q[2], q[3]) for q in openings if q is not o and q[0] < sb and q[1] > sa]
                    for za, zb in _subtract(max(z0, o[2]), min(z1, o[3]), others):
                        if zb - za > 0.005:
                            wall.box(mat, (sa + sb) / 2, thick / 2, (za + zb) / 2, sb - sa - gap * 0.5, thick, zb - za)
            for a, b in _subtract(z0, z1, holes):
                r = random.random()
                if r < 0.015 and b - a > 1.0 and usure:    # planche manquante
                    continue
                if r < 0.06 and b - a > 1.0:       # planche cassée plus courte en bas
                    da = random.uniform(0.1, 0.5)
                    a += da if usure else 0.0
                d = thick / 2 + random.uniform(-jitter, jitter) * 1.6
                pw, rl = w - gap * random.uniform(0.5, 2.2), random.gauss(0, 0.004)
                wall.box(mat, u + w / 2, d, (a + b) / 2, pw, thick, b - a, roll=rl if usure else 0.0)
                if random.random() < 0.12:         # couvre-joint ou rustine
                    hz = random.uniform(0.25, 0.8)
                    zc = random.uniform(a + hz / 2, max(a + hz / 2, b - hz / 2))
                    pw, rl = w * random.uniform(0.6, 1.6), random.gauss(0, 0.03)
                    if b - a > hz + 0.02:          # pas sur un bout de planche sous une porte (elle dépassait dans la baie)
                        wall.box(mat, u + w / 2, d - thick * 0.8, zc, pw, 0.015, hz, roll=rl)
            u += w
    else:
        z = z0
        while z < z1 - 0.01:
            h = min(plank * random.uniform(0.9, 1.15), z1 - z)
            holes = [(o[0], o[1]) for o in openings if o[2] < z + h - 0.005 and o[3] > z + 0.005]
            for a, b in _subtract(u0, u1, holes):
                d = thick / 2 + random.uniform(-jitter, jitter)
                wall.box(mat, (a + b) / 2, d, z + h / 2, b - a, thick, h - gap)
            z += h


def solid_wall(wall, u0, u1, z0, z1, mat, openings=(), thick=0.25):
    cuts = sorted({u0, u1, *[o[0] for o in openings if u0 < o[0] < u1], *[o[1] for o in openings if u0 < o[1] < u1]})
    for a, b in zip(cuts, cuts[1:]):
        holes = [(o[2], o[3]) for o in openings if o[0] < b - 0.001 and o[1] > a + 0.001]
        for za, zb in _subtract(z0, z1, holes):
            wall.box(mat, (a + b) / 2, thick / 2, (za + zb) / 2, b - a, thick, zb - za)


def opening(wall, u0, u1, z0, z1, kind, mat="turquoise", frame="bois_sombre", thick=0.03, fw=0.07):
    """Cadre + remplissage : louvre, shutter, door, roll, bars, window."""
    w, h = u1 - u0, z1 - z0
    uc, zc = (u0 + u1) / 2, (z0 + z1) / 2
    fd = thick + 0.05
    # cadre
    wall.box(frame, u0 - fw / 2, thick / 2 - 0.01, zc, fw, fd, h + 2 * fw)
    wall.box(frame, u1 + fw / 2, thick / 2 - 0.01, zc, fw, fd, h + 2 * fw)
    wall.box(frame, uc, thick / 2 - 0.01, z1 + fw / 2, w + 2 * fw, fd, fw)
    wall.box(frame, uc, thick / 2 - 0.015, z0 - fw / 2, w + 2 * fw + 0.06, fd + 0.03, fw * 0.9)
    din = thick / 2 + 0.03
    if kind == "louvre":
        # deux vantaux à lames inclinées
        for half in ((u0, uc), (uc, u1)):
            a, b = half
            wall.box(mat, a + 0.025, din, zc, 0.05, 0.04, h)
            wall.box(mat, b - 0.025, din, zc, 0.05, 0.04, h)
            wall.box(mat, (a + b) / 2, din, z0 + 0.03, b - a, 0.04, 0.06)
            wall.box(mat, (a + b) / 2, din, z1 - 0.03, b - a, 0.04, 0.06)
            z = z0 + 0.09
            while z < z1 - 0.07:
                wall.box(mat, (a + b) / 2, din, z, b - a - 0.08, 0.075, 0.012, tilt=math.radians(-40))
                z += 0.065
    elif kind == "door":
        n = 2 if w > 0.95 else 1
        for i in range(n):
            a = u0 + i * w / n
            door_leaf(wall, a + 0.004, a + w / n - 0.004, z0 + 0.005, z1 - 0.005, mat, din,
                      hinge="left" if i == 0 else "right")
    elif kind == "shutter":
        n = 2 if w > 0.7 else 1
        open_leaf = not wall.flip and random.random() < 0.4
        if open_leaf:
            # vantail droit ouvert vers l'extérieur, intérieur sombre et rideau visibles
            lw = w / n
            th = math.radians(random.uniform(70, 115))
            for k in range(max(1, int(lw / 0.11))):
                sk = (k + 0.5) * lw / max(1, int(lw / 0.11))
                wall.box(mat, u1 - sk * math.cos(th), din - 0.02 - sk * math.sin(th), zc, lw / max(1, int(lw / 0.11)) - 0.006,
                         0.03, h - 0.02, yaw=math.pi + th)
            curtain(wall, u1 - lw, u1, z0, z1, din + 0.12)
            n_closed = n - 1
        else:
            n_closed = n
        for i in range(n_closed):
            a = u0 + i * w / n
            b = a + w / n
            pu = a
            while pu < b - 0.01:
                pw = min(0.11, b - pu)
                wall.box(mat, pu + pw / 2, din + random.uniform(-0.004, 0.004), zc, pw - 0.006, 0.03, h - 0.01)
                pu += pw
            for zz in (z0 + 0.25, z1 - 0.25):
                wall.box(mat, (a + b) / 2, din - 0.025, zz, b - a - 0.03, 0.025, 0.08)
    elif kind == "roll":
        z = z0
        while z < z1 - 0.005:
            wall.box(mat, uc, din + 0.01, z + 0.025, w - 0.02, 0.025, 0.044)
            z += 0.05
        wall.box(mat, uc, -0.04, z1 + fw + 0.1, w + 0.25, 0.2, 0.2)  # coffre
        wall.box(frame, u0 + 0.02, din, zc, 0.04, 0.05, h)
        wall.box(frame, u1 - 0.02, din, zc, 0.04, 0.05, h)
    elif kind == "bars":
        u = u0 + 0.06
        while u < u1 - 0.04:
            wall.box("bois_sombre", u, din - 0.02, zc, 0.022, 0.022, h)
            u += 0.11
        for zz in (z0 + 0.3, z1 - 0.3):
            wall.box("bois_sombre", uc, din - 0.02, zz, w, 0.02, 0.04)
        # volet intérieur entrouvert
        wall.box("bois_sombre", u0 + w * 0.3, din + 0.25, zc, w * 0.5, 0.03, h * 0.9)
    elif kind == "window":
        curtain(wall, u0, u1, z0, z1, din + 0.1)
        wall.box("verre", uc, din + 0.005, zc, w, 0.006, h)
        wall.box(frame, uc, din, zc, 0.05, 0.04, h)
        wall.box(frame, uc, din, zc + h * 0.1, w, 0.04, 0.05)
        if random.random() < 0.3:   # carreau cassé remplacé par du carton
            wall.box("carton", uc - w / 4, din - 0.002, zc - h / 4, w / 2 - 0.04, 0.004, h / 2 - 0.06)


DOORS = []


def door_leaf(wall, u0, u1, z0, z1, mat, d, hinge="left", name=None, panel=True):
    """Vantail de porte = objet séparé dont l'origine est sur la charnière (axe vertical) :
    il suffit de le tourner autour de Z pour l'ouvrir (Blender ou moteur de jeu)."""
    global B
    saved = B
    B = Builder()
    w, h = u1 - u0, z1 - z0
    zc = (z0 + z1) / 2
    pu = u0
    while pu < u1 - 0.01:
        pw = min(0.11, u1 - pu)
        wall.box(mat, pu + pw / 2, d + random.uniform(-0.003, 0.003), zc, pw - 0.006, 0.03, h - 0.01)
        pu += pw
    for zz in (z0 + 0.25, zc, z1 - 0.25):
        wall.box(mat, (u0 + u1) / 2, d - 0.025, zz, w - 0.03, 0.025, 0.08)
    if panel:
        wall.box("bois_sombre", (u0 + u1) / 2, d - 0.03, (zc + z1 - 0.25) / 2, w * 0.55, 0.02, (z1 - zc) * 0.55)
    hu = u0 if hinge == "left" else u1
    for side in (-1, 1):
        wall.box("metal_alu", (u1 - 0.08) if hinge == "left" else (u0 + 0.08), d + side * 0.04, z0 + 1.0, 0.03, 0.03, 0.12)
    pivot = wall.w(hu, d, z0)
    ob = B.finish_joined(name or f"Porte_{len(DOORS):03d}", pivot)
    B = saved
    leaf = wall.U if hinge == "left" else -wall.U
    s_in = 1 if Vector((0, 0, 1)).cross(leaf).dot(wall.V) > 0 else -1
    ob["porte"] = 1
    ob["axe_rotation"] = "Z"
    ob["angle_ouverture_deg"] = 95 * s_in   # sens d'ouverture vers l'intérieur
    DOORS.append(ob)
    return ob


def curtain(wall, u0, u1, z0, z1, d):
    """Rideau froncé derrière une ouverture (plis = lames décalées)."""
    mat = random.choice(["toile_blanche", "linge_mauve", "toile_beige", "rideau_rouge", "rideau_vert"])
    cover = random.uniform(0.45, 1.0)
    uu, ue = u0, u0 + (u1 - u0) * cover
    k = 0
    while uu < ue - 0.01:
        pw = 0.05
        wall.box(mat, uu + pw / 2, d + 0.025 * math.sin(k * 1.7) + 0.02, (z0 + z1) / 2 - 0.02, pw + 0.01, 0.01,
                 z1 - z0 - 0.04, yaw=0.5 * math.sin(k * 1.7 + 0.8))
        uu += pw
        k += 1


# ----------------------------------------------------------------------------
# Éléments linéaires : garde-corps, poteaux, contreventements
# ----------------------------------------------------------------------------
def railing(p0, p1, z0, height=0.82, mat="bois_brun", spacing=0.15, post_every=1.7, solid=False, bal=0.04):
    p0, p1 = Vector(p0), Vector(p1)
    L = (p1 - p0).length
    d = (p1 - p0).normalized()
    along_x = abs(d.x) > 0.5
    zt = z0 + height

    def seg(a, b, z, h, t):
        c = (a + b) / 2
        size = ((b - a).length, t, h) if along_x else (t, (b - a).length, h)
        B.box(mat, (c.x, c.y, z), size)

    seg(p0, p1, zt - 0.03, 0.06, 0.1)  # main courante
    seg(p0, p1, zt - 0.12, 0.05, 0.05)
    seg(p0, p1, z0 + 0.08, 0.06, 0.07)  # lisse basse
    if solid:
        z = z0 + 0.11
        while z < zt - 0.16:
            hh = min(0.16, zt - 0.15 - z)
            c = (p0 + p1) / 2
            size = (L, 0.03, hh - 0.008) if along_x else (0.03, L, hh - 0.008)
            B.box(mat, (c.x, c.y, z + hh / 2), size)
            z += hh
    else:
        n = int(L / spacing)
        for i in range(1, n):
            if random.random() < 0.045:
                continue
            q = p0 + d * (i * L / n) + d * random.gauss(0, 0.01)
            lean = random.gauss(0, 0.025)
            B.box(mat, (q.x, q.y, (z0 + 0.11 + zt - 0.15) / 2), (bal, bal, zt - 0.26 - z0),
                  Matrix.Rotation(lean, 3, "Y" if along_x else "X"))
    n = max(1, round(L / post_every))
    for i in range(n + 1):
        q = p0 + d * (i * L / n)
        B.box(mat, (q.x, q.y, z0 + height / 2 + 0.05), (0.09, 0.09, height + 0.1))


def post(x, y, z0, z1, mat="bois_brun", s=0.13):
    B.box(mat, (x, y, (z0 + z1) / 2), (s, s, z1 - z0),
          Matrix.Rotation(random.gauss(0, 0.008), 3, "X") @ Matrix.Rotation(random.gauss(0, 0.008), 3, "Y"))


def brace(p_post, p_beam, mat="bois_brun", s=0.08, builder=None):
    a, b = Vector(p_post), Vector(p_beam)
    c = (a + b) / 2
    v = b - a
    R = v.to_track_quat("Z", "Y").to_matrix()
    (builder or B).box(mat, c, (s, s * 0.8, v.length), R)


def arch_brackets(x, y, z_top, mat="bleu_poteau", reach=0.45, drop=0.55):
    """Consoles en arc de part et d'autre d'un poteau (galerie du 1er étage)."""
    for sgn in (-1, 1):
        pts = []
        for i in range(7):
            t = i / 6
            ang = t * math.pi / 2
            pts.append(Vector((x + sgn * reach * (1 - math.cos(ang)), y, z_top - drop * (1 - math.sin(ang)))))
        for a, b in zip(pts, pts[1:]):
            brace(a, b, mat, 0.06)


def beam_x(x0, x1, y, z, mat="bois_brun", h=0.2, t=0.14):
    B.aabb(mat, x0, x1, y - t / 2, y + t / 2, z - h / 2, z + h / 2)


# ----------------------------------------------------------------------------
# Tôle ondulée
# ----------------------------------------------------------------------------
LEGER = os.environ.get("LEGER") == "1"     # géométrie allégée pour le temps réel (tôles, balanes)


def corrugated(name, p00, p10, p01, p11, mat, pitch=0.076, amp=0.014, seg=6, lift=0.0, sag=0.0):
    p00, p10, p01, p11 = map(Vector, (p00, p10, p01, p11))
    Lu = max((p10 - p00).length, (p11 - p01).length)
    Lv = max((p01 - p00).length, (p11 - p10).length)
    if LEGER:                                  # 4 points par onde, une rangée tous les 0,6 m (10 fois moins)
        seg = min(seg, 4)
    nu = max(2, int(Lu / pitch) * seg)
    nv = max(4, int(Lv / (0.6 if LEGER else 0.12)))
    nrm = (p10 - p00).cross(p01 - p00)
    if nrm.length < 1e-6:
        nrm = (p11 - p10).cross(p01 - p10)
    nrm.normalize()
    if nrm.z < 0:
        nrm = -nrm
    verts, faces, uvs = [], [], []
    waves = Lu / pitch
    bumps = [(random.random(), random.random(), random.uniform(-0.025, 0.02), random.uniform(0.08, 0.25))
             for _ in range(random.randint(1, 4))]
    lift0 = random.choice([0, 0, 0, 1]) * random.uniform(0.01, 0.045)
    lift1 = random.choice([0, 0, 0, 1]) * random.uniform(0.01, 0.045)
    for j in range(nv + 1):
        v = j / nv
        for i in range(nu + 1):
            u = i / nu
            p = (p00 * (1 - u) + p10 * u) * (1 - v) + (p01 * (1 - u) + p11 * u) * v
            off = amp * math.sin(2 * math.pi * u * waves) + lift - sag * math.sin(math.pi * v) * math.sin(math.pi * u)
            for bu, bv, ba, br in bumps:
                off += ba * math.exp(-((u - bu) ** 2 + (v - bv) ** 2) / (br * br))
            off += (lift0 * (1 - u) ** 3 + lift1 * u ** 3) * (1 - v) ** 2
            verts.append(p + nrm * off)
            uvs.append((u, v))
    for j in range(nv):
        for i in range(nu):
            a = j * (nu + 1) + i
            faces.append((a, a + 1, a + nu + 2, a + nu + 1))
    ob = mesh_object(name, verts, faces, mat, smooth=True)
    uvl = ob.data.uv_layers.new(name="UVMap")
    for poly in ob.data.polygons:
        for li in poly.loop_indices:
            uvl.data[li].uv = uvs[ob.data.loops[li].vertex_index]
    if not LEGER:                              # en temps réel : face simple, matériau double face
        md = ob.modifiers.new("epaisseur", "SOLIDIFY")
        md.thickness = 0.0015
    return ob


def lerp(a, b, t):
    return Vector(a).lerp(Vector(b), t)


def sheet_roof(name, p00, p10, p01, p11, mats, sheet_w=0.82, sheet_l=2.2, sag=0.01):
    """Toiture en feuilles de tôle se chevauchant, chaque feuille son objet (rouille variable)."""
    p00, p10, p01, p11 = map(Vector, (p00, p10, p01, p11))
    Lu = (p10 - p00).length
    Lv = max((p01 - p00).length, (p11 - p10).length)
    nu = max(1, round(Lu / sheet_w))
    nv = max(1, round(Lv / sheet_l))
    k = 0
    for j in range(nv):
        v0 = max(0.0, j / nv - 0.03)
        v1 = (j + 1) / nv
        for i in range(nu):
            u0 = max(0.0, i / nu - 0.012)
            u1 = min(1.0, (i + 1) / nu + 0.012)

            def P(u, v):
                return lerp(lerp(p00, p10, u), lerp(p01, p11, u), v)
            mat = random.choice(mats)
            corrugated(f"{name}_{k}", P(u0, v0), P(u1, v0), P(u0, v1), P(u1, v1), mat,
                       lift=0.004 * ((i + j) % 2) + 0.006 * j, sag=sag * random.uniform(0.3, 1.0))
            k += 1


# ----------------------------------------------------------------------------
# Objets tournés : citernes, jarres, tuyaux
# ----------------------------------------------------------------------------
def lathe(name, profile, mat, center, segs=48, cap=True):
    cx, cy, cz = center
    verts, faces = [], []
    for r, z in profile:
        for i in range(segs):
            a = 2 * math.pi * i / segs
            verts.append((cx + r * math.cos(a), cy + r * math.sin(a), cz + z))
    n = len(profile)
    for j in range(n - 1):
        for i in range(segs):
            a = j * segs + i
            b = j * segs + (i + 1) % segs
            faces.append((a, b, b + segs, a + segs))
    if cap:
        top = len(verts)
        verts.append((cx, cy, cz + profile[-1][1]))
        for i in range(segs):
            faces.append(((n - 1) * segs + i, (n - 1) * segs + (i + 1) % segs, top))
    return mesh_object(name, verts, faces, mat, smooth=True)


def water_tank(name, x, y, z, R=0.86, H=2.3):
    prof = [(0.0, 0.0), (R - 0.05, 0.0), (R, 0.06)]
    nrib = 8
    for k in range(nrib):
        z0 = 0.1 + k * (H - 0.45) / nrib
        z1 = z0 + (H - 0.45) / nrib
        prof += [(R, z0 + 0.03), (R + 0.035, z0 + 0.08), (R + 0.035, z1 - 0.08), (R, z1 - 0.03)]
    prof += [(R, H - 0.32), (R * 0.95, H - 0.18), (R * 0.75, H - 0.05), (0.3, H), (0.3, H + 0.08), (0.24, H + 0.1)]
    lathe(name, prof, "citerne", (x, y, z), segs=64)
    # tuyauterie
    B.aabb("citerne", x - 0.04, x + 0.04, y - R - 0.15, y - R + 0.05, z + 0.12, z + 0.2)


def jar(name, x, y, z, s=1.0):
    prof = [(0, 0), (0.12 * s, 0), (0.2 * s, 0.08 * s), (0.24 * s, 0.22 * s), (0.22 * s, 0.38 * s),
            (0.13 * s, 0.48 * s), (0.11 * s, 0.53 * s), (0.13 * s, 0.56 * s)]
    lathe(name, prof, "terre_cuite", (x, y, z), segs=24, cap=False)


def pipe(x, y, z0, z1, r=0.035, mat="bleu_poteau"):
    lathe(f"tuyau_{x:.1f}_{y:.1f}", [(r, 0), (r, z1 - z0)], mat, (x, y, z0), segs=12)


def sack(name, x, y, z, s=0.35):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=s, location=(x, y, z + s * 0.6), segments=16, ring_count=10)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = (1.0, 0.8 * random.uniform(0.9, 1.1), 0.75)
    ob.rotation_euler = (random.uniform(-0.2, 0.2), random.uniform(-0.2, 0.2), random.uniform(0, 3))
    for p in ob.data.polygons:
        p.use_smooth = True
    md = ob.modifiers.new("d", "DISPLACE")
    tx = bpy.data.textures.new(f"tx_{name}", "CLOUDS")
    tx.noise_scale = 0.25
    md.texture = tx
    md.strength = 0.06
    ob.data.materials.append(MATS["sac_jute"])


def cloth(name, x0, x1, y, z_top, drop, mat, axis="x", folds=0.04, sag=0.08, nu=None, nv=None):
    """Toile suspendue (store, banderole, linge) : clouée en quelques points, plis qui partent
    des clous, rides aléatoires, ventre vers l'extérieur, bas effiloché."""
    L = abs(x1 - x0)
    nu = nu or max(30, int(L * 45))
    nv = nv or max(12, int(drop * 45))
    pins = max(2, int(L / 0.55) + 1)
    k = folds / 0.04
    waves = [(random.uniform(0.004, 0.014) * k, random.uniform(4, 18), random.uniform(-8, 8), random.uniform(0, 6.3))
             for _ in range(10)]
    verts, faces = [], []
    for j in range(nv + 1):
        v = j / nv
        for i in range(nu + 1):
            u = i / nu
            along = x0 + (x1 - x0) * u
            top_sag = 0.035 * abs(math.sin(math.pi * u * (pins - 1)))
            z = z_top - top_sag * (1 - 0.6 * v) - drop * v - sag * math.sin(math.pi * u) * v * 0.6
            off = 0.018 * k * math.cos(2 * math.pi * u * (pins - 1)) * (1 - v) ** 1.5
            for amp, ku, kv, ph in waves:
                off += amp * math.sin(ku * along + kv * v * drop + ph) * (0.25 + 0.75 * v)
            off += 0.07 * v * v * math.sin(math.pi * u)
            if j == nv:
                z += random.uniform(-0.025, 0.01)
            if axis == "x":
                verts.append((along, y - off, z))
            else:
                verts.append((y + off, along, z))
    for j in range(nv):
        for i in range(nu):
            a = j * (nu + 1) + i
            faces.append((a, a + 1, a + nu + 2, a + nu + 1))
    ob = mesh_object(name, verts, faces, mat, smooth=True)
    md = ob.modifiers.new("epaisseur", "SOLIDIFY")
    md.thickness = 0.003
    return ob


def ridge_cap(x0, x1, yr, rz, slope, mat):
    """Faîtière : tôle pliée en deux pans."""
    for th, dy in ((math.pi + slope, -1), (-slope, 1)):
        d = Vector((0, dy * math.cos(slope), -math.sin(slope)))
        c = Vector(((x0 + x1) / 2, yr, rz + 0.045)) + d * 0.12
        B.box(mat, c, (x1 - x0, 0.25, 0.006), Matrix.Rotation(th, 3, "X"))


def mound(name, p0, p1, width, height, mat="sable", side=1):
    """Bourrelet de sable / poussière le long d'une ligne (pied de mur, bordure)."""
    p0, p1 = Vector(p0), Vector(p1)
    L = (p1 - p0).length
    t = (p1 - p0).normalized()
    nrm = Vector((-t.y, t.x, 0)) * side
    nu, nv = max(8, int(L * 12)), 8
    ph = [random.uniform(0, 6.3) for _ in range(3)]
    verts, faces = [], []
    for i in range(nu + 1):
        u = i / nu
        amp = 0.55 + 0.25 * math.sin(u * L * 1.3 + ph[0]) + 0.2 * math.sin(u * L * 3.7 + ph[1])
        wloc = width * (0.7 + 0.3 * math.sin(u * L * 0.9 + ph[2]))
        for j in range(nv + 1):
            v = j / nv
            p = p0 + t * (u * L) + nrm * (v * wloc)
            z = p0.z + height * amp * (1 - v) ** 2 * (0.9 + 0.2 * random.random())
            verts.append((p.x, p.y, z))
    for i in range(nu):
        for j in range(nv):
            a = i * (nv + 1) + j
            faces.append((a, a + 1, a + nv + 2, a + nv + 1))
    return mesh_object(name, verts, faces, mat, smooth=True)


def grass(name, spots, mat="herbe", n=14, hmax=0.3):
    """Touffes d'herbes sèches : lames fines légèrement courbées."""
    verts, faces = [], []
    for (x, y, z) in spots:
        for _ in range(n):
            a = random.uniform(0, 6.3)
            r = random.uniform(0, 0.08)
            bx, by = x + math.cos(a) * r, y + math.sin(a) * r
            h = random.uniform(0.3, 1.0) * hmax
            lean = Vector((math.cos(a), math.sin(a), 0)) * random.uniform(0.02, 0.12)
            side = Vector((-math.sin(a), math.cos(a), 0)) * 0.006
            base = len(verts)
            pts = [Vector((bx, by, z)) + lean * (k / 3) ** 2 + Vector((0, 0, h * k / 3)) for k in range(4)]
            for k, p in enumerate(pts):
                w = (1 - k / 3)
                verts += [p - side * w, p + side * w]
            for k in range(3):
                faces.append((base + 2 * k, base + 2 * k + 1, base + 2 * k + 3, base + 2 * k + 2))
    return mesh_object(name, verts, faces, mat)


# ----------------------------------------------------------------------------
# LE BÂTIMENT
# ----------------------------------------------------------------------------
X0, XL, XM, X1 = 0.0, 6.6, 12.1, 19.7
INTERIOR = not ARGS.no_interior
TREMIE_C = (12.15, 13.15, 1.9, 6.15)       # trémie de l'escalier vers la terrasse (x0, x1, y0, y1)   # limites des 3 corps : gauche (jaune), milieu (bleu), droite (terrasse)
D = 7.0                                 # profondeur
Z1, Z2, Z2L = 3.2, 6.4, 5.8             # niveaux : 1er étage, 2e étage (milieu/droite), 2e étage (gauche)


def build_ground_and_street():
    B.aabb("asphalte", -25, 45, -30, 30, -0.06, 0.0)
    # trottoir + bordure
    B.aabb("trottoir", -1.6, X1 + 1.6, -3.3, 0.05, 0.0, 0.14)
    B.aabb("beton", -1.6, X1 + 1.6, -3.45, -3.3, -0.02, 0.16)
    B.aabb("trottoir", X1 + 0.05, X1 + 1.6, 0.05, D + 1.6, 0.0, 0.12)
    B.aabb("beton", X1 + 1.6, X1 + 1.75, -3.45, D + 1.6, -0.02, 0.14)


def build_ground_floor():
    zb = 0.14
    # --- corps gauche : enduit beige ---
    wl = Wall((0, 0, zb), "x")
    left_open = [(2.53, 2.96, 0.95, 2.6, "shutter", "bois_sombre"),
                 (2.99, 3.46, 0.6, 2.6, "door", "turquoise"),
                 (3.52, 3.90, 0.95, 2.6, "louvre", "bois_sombre"),
                 (4.44, 4.94, 0.95, 2.6, "bars", "bois_sombre"),
                 (4.98, 5.40, 0.6, 2.6, "door", "turquoise"),
                 (5.50, 6.30, 0.95, 2.6, "shutter", "bois_brun")]
    solid_wall(wl, 0.5, XL, 0.0, Z1 - zb - 0.2, "enduit", [o[:4] for o in left_open])
    for o in left_open:
        opening(wl, *o[:4], o[4], mat=o[5], thick=0.25 * 0 + 0.03)
    # linteau bois au-dessus des ouvertures
    B.aabb("bois_sombre", 2.3, 6.5, -0.06, 0.02, 2.82, 2.98)
    # escalier en béton
    for k in range(4):
        h = 0.15 * (k + 1)
        y0 = -2.0 + k * 0.42
        B.aabb("beton", 1.1, 5.6, y0, 0.0, zb, zb + h)
    B.aabb("beton", -0.2, 1.4, -2.05, 0.0, zb, zb + 0.55)   # palier gauche
    B.aabb("beton", 5.55, 6.65, -1.0, 0.0, zb, zb + 0.6)    # massif droit
    B.aabb("beton", 5.55, 6.65, -2.0, -1.0, zb, zb + 0.3)

    # --- corps milieu + droit : planches turquoise sur socle ---
    B.aabb("socle_turquoise", XL, X1, -0.7, 0.0, zb, zb + 0.22)
    B.aabb("socle_turquoise", XL, X1, -0.35, 0.0, zb + 0.22, zb + 0.46)
    wr = Wall((0, 0, 0), "x")
    zo0, zo1 = 0.66, 2.45
    right_open = [(7.16, 8.33, "roll"), (8.40, 8.82, "louvre"), (8.90, 10.0, "roll"), (10.08, 10.53, "door"),
                  (10.58, 11.02, "bars"), (11.08, 11.60, "door"), (11.78, 12.32, "door"), (12.40, 12.80, "bars"),
                  (12.86, 13.40, "door"), (13.75, 14.28, "door"), (14.32, 14.80, "bars"), (14.88, 15.45, "door"),
                  (16.0, 17.15, "roll"), (17.28, 17.80, "door"), (17.86, 18.34, "bars"), (18.40, 18.95, "door")]
    ops = [(a, b, zo0, zo1) for a, b, _ in right_open]
    plank_wall(wr, XL + 0.05, X1, zb + 0.46, Z1 - 0.15, "turquoise_rdc", ops, plank=0.2)
    for a, b, k in right_open:
        opening(wr, a, b, zo0, zo1, k, mat="store_metal" if k == "roll" else "turquoise", frame="turquoise")
    # pilastres turquoise
    for x in (6.7, 10.04, 13.6, 15.75, 19.55):
        B.aabb("turquoise", x - 0.08, x + 0.08, -0.1, 0.02, zb + 0.46, Z1 - 0.15)
    # bandeau supérieur
    B.aabb("turquoise_rdc", XL, X1, -0.12, 0.0, 2.55, 2.75)


def build_floor1():
    # dalles / poutres de rive
    B.aabb("bois_brun", -0.1, XL, -0.95, 0.05, Z1 - 0.22, Z1)
    B.aabb("bois_brun", XL, X1 + 0.05, -1.65, 0.05, Z1 - 0.22, Z1)
    B.aabb("bois_sombre", XL, X1 + 0.05, -1.66, -1.5, Z1 - 0.32, Z1 - 0.02)  # rive
    for x in [i * 0.6 + XL + 0.2 for i in range(22)]:
        B.aabb("bois_sombre", x - 0.04, x + 0.04, -1.55, 0.0, Z1 - 0.34, Z1 - 0.22)  # solives
    for x0, x1, y0 in ((-0.1, XL, -0.95), (XL, X1 + 0.05, -1.65)):
        x = x0
        while x < x1:
            B.aabb("bois_brun", x, min(x + 0.18, x1) - 0.006, y0, 0.0, Z1, Z1 + 0.03)
            x += 0.18

    # --- gauche : façade jaune ---
    wl = Wall((0, 0, 0), "x")
    win = (3.15, 3.85, 3.95, 5.25)
    porte_palier = (5.0, 5.75, Z1 + 0.05, 5.3)
    plank_wall(wl, 0.0, XL, Z1, Z2L - 0.2, "jaune", [win, porte_palier], plank=0.36, jitter=0.01)
    opening(wl, *win, "louvre", mat="bleu_poteau", frame="bois_sombre")
    if INTERIOR:
        opening(wl, *porte_palier, "door", mat="bleu_poteau", frame="bois_sombre")
    else:
        opening(wl, *porte_palier, "shutter", mat="bleu_poteau", frame="bois_sombre")
    for x in (0.95, 2.0, 2.75, 4.2, 5.0, 5.75):
        B.aabb("bois_brun", x - 0.04, x + 0.04, -0.05, 0.0, Z1, Z2L - 0.2)  # couvre-joints
    railing((0.0, -0.9), (1.05, -0.9), Z1 + 0.03, 0.78, "bois_brun")
    railing((1.05, -0.9), (XL, -0.9), Z1 + 0.03, 0.78, "bois_brun", solid=True, post_every=1.4)
    railing((0.0, -0.9), (0.0, 0.0), Z1 + 0.03, 0.78, "bois_brun")
    for x in (0.05, XL - 0.05):
        post(x, -0.9, Z1, Z2L - 0.15)
    pipe(0.3, -0.95, 0.14, Z1 - 0.2, 0.04, "bois_sombre")

    # --- milieu + droite : galerie ---
    wf = Wall((0, 0, 0), "x")
    zw0, zw1 = 3.62, 5.3
    wins = [(7.4, 8.3, "door"), (9.0, 10.4, "louvre"), (10.9, 11.8, "shutter"), (12.25, 13.1, "door"),
            (13.7, 14.4, "louvre"), (14.7, 15.4, "door"), (15.6, 16.25, "shutter"), (16.45, 17.3, "louvre"),
            (17.55, 18.25, "shutter"), (18.7, 19.4, "bars")]
    if not INTERIOR:
        wins = [(a, b, "shutter" if k == "door" else k) for a, b, k in wins]
    zz = {k: ((Z1 + 0.05) if k == "door" else zw0) for k in ("door", "louvre", "shutter", "bars")}
    plank_wall(wf, XL, X1, Z1 + 0.03, Z2 - 0.25, "bois_brun", [(a, b, zz[k], zw1) for a, b, k in wins], plank=0.19)
    for a, b, k in wins:
        opening(wf, a, b, zz[k], zw1, k, mat="bois_sombre" if k != "louvre" else "bois_brun", frame="bleu_poteau")
    posts = [6.67, 9.15, 11.35, 13.45, 14.5, 15.45, 17.45, 18.4, 19.62]
    for x in posts:
        post(x, -1.52, Z1, Z2 - 0.2, "bleu_poteau" if x not in (6.67, 13.45) else "bois_brun", 0.14)
        B.aabb("bleu_poteau", x - 0.07, x + 0.07, -0.08, 0.0, Z1, Z2 - 0.2)  # poteau engagé
        arch_brackets(x, -1.52, Z2 - 0.28, "bois_brun", reach=0.42, drop=0.6)
    railing((XL, -1.52), (X1, -1.52), Z1 + 0.03, 0.82, "bois_brun", spacing=0.16, post_every=1.0)
    railing((X1, -1.52), (X1, 0.0), Z1 + 0.03, 0.82, "bois_brun")
    # dessous de la galerie du 2e
    B.aabb("bois_brun", XL, X1 + 0.05, -1.65, 0.05, Z2 - 0.25, Z2 - 0.05)
    beam_x(XL, X1 + 0.05, -1.55, Z2 - 0.3, "bois_brun", 0.18, 0.16)


def build_floor2():
    # --- gauche : galerie couverte ---
    B.aabb("bois_brun", -0.15, XL, -1.55, 0.05, Z2L - 0.22, Z2L)
    beam_x(-0.15, XL, -1.5, Z2L - 0.3, "bois_sombre", 0.16, 0.14)
    x = -0.15
    while x < XL:
        B.aabb("bois_brun", x, min(x + 0.18, XL) - 0.006, -1.5, 0.0, Z2L, Z2L + 0.03)
        x += 0.18
    railing((-0.1, -1.45), (XL, -1.45), Z2L + 0.03, 0.85, "bois_brun", solid=True, post_every=1.6)
    railing((-0.1, -1.45), (-0.1, 0.0), Z2L + 0.03, 0.85, "bois_brun", solid=True)
    for xp in (-0.08, 1.1, 2.9, 4.6, 6.45):
        post(xp, -1.45, Z2L, 7.62, "bois_brun", 0.12)
    wl = Wall((0, 0, 0), "x")
    wins = [(0.4, 1.0, "bars"), (1.25, 2.05, "window"), (3.0, 4.0, "window"), (4.35, 4.95, "bars"),
            (5.3, 6.2, "door" if INTERIOR else "window")]
    zb2 = {k: (Z2L + 0.05 if k == "door" else 6.7) for k in ("door", "window", "bars")}
    plank_wall(wl, -0.1, XL, Z2L, 7.9 if INTERIOR else 7.6, "bois_brun", [(a, b, zb2[k], 7.42) for a, b, k in wins], plank=0.2)
    for a, b, k in wins:
        opening(wl, a, b, zb2[k], 7.42, k, mat="bois_sombre", frame="bleu_poteau")
    pipe(-0.1, -1.0, Z2L - 0.2, 7.55, 0.035, "bois_sombre")

    # --- milieu : bloc bleu ---
    B.aabb("bois_brun", XL, X1 + 0.05, -1.62, 0.05, Z2 - 0.05, Z2)
    x = XL
    while x < X1 + 0.05:
        B.aabb("bois_brun", x, min(x + 0.18, X1 + 0.05) - 0.006, -1.62, 0.0, Z2, Z2 + 0.03)
        x += 0.18
    wm = Wall((0, 0, 0), "x")
    wins = [(7.47, 8.4, (Z2 + 0.05) if INTERIOR else 6.95, 8.1, "door" if INTERIOR else "shutter"),
            (9.07, 10.0, 7.0, 7.95, "louvre"), (10.6, 11.5, 7.0, 7.95, "louvre")]
    plank_wall(wm, 6.9, XM, Z2, 8.5, "bleu_mur", [w[:4] for w in wins], plank=0.21)
    for a, b, c, d, k in wins:
        opening(wm, a, b, c, d, k, mat="bois_sombre" if k == "shutter" else "bleu_poteau", frame="bois_sombre")
    for xp in (6.95, 8.85, 12.05):
        B.aabb("bois_brun", xp - 0.06, xp + 0.06, -0.08, 0.0, Z2, 8.5)
    # pignon droit (vu de côté) : planches grises
    wg = Wall((XM, 0, 0), "y", inward=1)
    plank_wall(wg, 0.0, D, Z2, 8.5, "bleu_mur", [(5.2, 6.0, 7.2, 8.0)], plank=0.21)
    opening(wg, 5.2, 6.0, 7.2, 8.0, "window", frame="bois_sombre")
    for k in range(14):  # triangle du pignon
        z0 = 8.5 + k * 0.11
        half = (1 - k / 14) * 3.5
        B.aabb("bois_gris", XM - 0.03, XM, 3.5 - half, 3.5 + half, z0, z0 + 0.105)

    # galerie / terrasse
    railing((XL, -1.52), (XM, -1.52), Z2 + 0.03, 0.8, "bois_brun", spacing=0.2, post_every=1.3)
    railing((XM, -1.52), (X1, -1.52), Z2 + 0.03, 0.85, "bois_brun", spacing=0.2, post_every=1.4)
    railing((X1, -1.52), (X1, D), Z2 + 0.03, 0.85, "bois_brun", spacing=0.2, post_every=1.4)
    railing((XM, D), (X1, D), Z2 + 0.03, 0.85, "bois_brun", spacing=0.2, post_every=1.4)
    for xp in (6.67, 8.85, 10.9):
        post(xp, -1.52, Z2, 7.35, "bois_brun", 0.1)


def build_right_block():
    """Corps droit : deux niveaux fermés + terrasse (vue de côté)."""
    xr = 19.7
    # façade latérale droite (x = 19.7) en planches bleues, 2 niveaux
    ws = Wall((xr, 0, 0), "y", inward=1)
    wins = [(2.75, 3.8, 1.0, 2.1), (4.55, 5.6, 1.0, 2.1), (2.75, 3.8, 3.7, 4.8), (4.55, 5.6, 3.7, 4.8)]
    plank_wall(ws, 0.0, D, 0.14, Z2, "bleu_mur", wins, plank=0.21)
    for w in wins:
        opening(ws, *w, "louvre", mat="bois_sombre", frame="bois_sombre")
    B.aabb("bois_brun", xr, xr + 0.06, -0.05, D, Z1 - 0.15, Z1 + 0.05)
    B.aabb("beton", xr - 0.1, xr + 0.12, -0.1, D, 0.0, 0.3)
    for y in (1.0, 1.35):
        pipe(xr + 0.08, y, 0.25, Z2 - 0.1, 0.045)
    pipe(xr + 0.08, 5.95, 0.25, Z2 - 0.1, 0.04, "bois_sombre")
    # terrasse : plancher
    y = -1.6
    while y < D:
        y1 = min(y + 0.2, D) - 0.008
        if INTERIOR and y1 > TREMIE_C[2] and y < TREMIE_C[3]:
            B.aabb("bois_gris", XM, TREMIE_C[0], y, y1, Z2, Z2 + 0.035)
            B.aabb("bois_gris", TREMIE_C[1], xr, y, y1, Z2, Z2 + 0.035)
        else:
            B.aabb("bois_gris", XM, xr, y, y1, Z2, Z2 + 0.035)
        y += 0.2
    # appentis (toit sur poteaux)
    for xp, yp in ((15.5, -1.1), (15.5, 2.0), (15.5, 5.2), (13.0, -1.1)):
        post(xp, yp, Z2, 8.45 + (15.5 - xp) * 0.17, "bois_brun", 0.11)
    brace((XM, -1.1, 8.92), (15.6, -1.1, 8.36), "bois_brun", 0.1)
    B.aabb("bois_brun", 15.45, 15.57, -1.2, 5.3, 8.4, 8.5)
    sheet_roof("appentis", (15.65, -1.25, 8.42), (15.65, 5.4, 8.42), (XM, -1.25, 9.0), (XM, 5.4, 9.0),
               ["tole_rouille", "tole_vieille", "tole_bleue"], sheet_l=1.8)
    # bâche verte rapiécée
    corrugated("bache", (14.8, 1.0, 8.6), (14.8, 3.2, 8.6), (13.4, 1.0, 8.78), (13.4, 3.2, 8.78), "bache_verte",
               pitch=0.3, amp=0.03, lift=0.03)
    # citernes sur socle
    B.aabb("beton", 15.75, 19.6, 1.4, 5.3, Z2 + 0.03, Z2 + 0.28)
    water_tank("citerne_1", 16.75, 2.45, Z2 + 0.28)
    water_tank("citerne_2", 18.65, 2.45, Z2 + 0.28)
    water_tank("citerne_3", 17.7, 4.4, Z2 + 0.28, R=0.8, H=2.1)
    # fil à linge
    for xp in (15.95, 19.55):
        post(xp, -1.2, Z2, 7.9, "bois_sombre", 0.06)
    B.aabb("bois_sombre", 15.95, 19.55, -1.21, -1.19, 7.82, 7.84)
    for x0, x1, mat in ((16.15, 16.9, "linge_lilas"), (17.0, 17.6, "linge_blanc"), (17.75, 18.4, "linge_mauve"),
                        (18.55, 19.2, "linge_lilas")):
        cloth(f"linge_{x0}", x0, x1, -1.2, 7.83, random.uniform(0.45, 0.6), mat, folds=0.03, sag=0.03, nu=16, nv=8)
    # quelques objets sur la terrasse
    B.aabb("bois_sombre", 13.2, 14.0, 4.5, 5.3, Z2, Z2 + 0.45)
    jar("jarre_t1", 14.5, 5.8, Z2 + 0.03, 1.2)
    # appentis arrière (remise)
    wsh = Wall((xr, 0, 0), "y", inward=1)
    B.aabb("bois_gris", 17.2, xr, D, D + 1.5, 0.14, 2.8)
    plank_wall(Wall((xr, 0, 0), "y", inward=1), D, D + 1.5, 0.14, 2.8, "bois_gris", [(D + 0.4, D + 1.2, 0.14, 2.3)],
               plank=0.18)
    opening(wsh, D + 0.4, D + 1.2, 0.14, 2.3, "door", mat="bois_brun", frame="bois_sombre")
    corrugated("toit_remise", (xr + 0.3, D - 0.1, 3.0), (xr + 0.3, D + 1.75, 2.75), (17.0, D - 0.1, 3.1),
               (17.0, D + 1.75, 2.85), "tole_rouille")
    # galerie arrière (poteaux visibles sur la vue de côté)
    for z0, z1 in ((Z1, Z2),):
        for yp in (D - 0.05,):
            post(xr - 0.05, yp, 0.14, Z2, "bois_sombre", 0.12)
    B.aabb("tole_vieille", xr - 0.2, xr + 0.55, 6.0, D + 0.1, Z1 - 0.05, Z1 + 0.05)


def build_closure():
    """Murs arrière / gauche. Sans intérieur : volumes sombres et planchers pleins."""
    if INTERIOR:
        B.aabb("enduit", 0.3, 0.55, 0.0, D, 0.0, Z1)
        wlft = Wall((0, 0, 0), "y", inward=-1)
        plank_wall(wlft, 0.0, D, Z1, 7.95, "bois_brun", [(2.0, 3.0, 4.0, 5.0), (4.0, 5.0, 6.6, 7.3)], plank=0.2)
        opening(wlft, 2.0, 3.0, 4.0, 5.0, "louvre", mat="bois_brun")
        opening(wlft, 4.0, 5.0, 6.6, 7.3, "louvre", mat="bois_brun")
        build_interior()
        return
    B.aabb("interieur", 0.55, 19.55, 0.3, D - 0.2, 0.16, Z1 - 0.25)
    B.aabb("interieur", 0.2, 19.55, 0.3, D - 0.2, Z1 + 0.05, Z2 - 0.3)
    B.aabb("interieur", 0.0, 6.8, 0.3, D - 0.2, Z2L + 0.05, 7.55)
    B.aabb("interieur", 7.0, 12.0, 0.3, D - 0.2, Z2 + 0.05, 8.45)
    # mur arrière
    B.aabb("enduit", 0.3, 19.7, D - 0.2, D, 0.0, Z2)
    B.aabb("bois_gris", -0.1, 6.9, D - 0.2, D, Z2, 7.6)
    B.aabb("bleu_mur", 6.9, 12.1, D - 0.2, D, Z2, 8.5)
    # mur gauche
    B.aabb("enduit", 0.3, 0.55, 0.0, D, 0.0, Z1)
    plank_wall(Wall((0, 0, 0), "y", inward=-1), 0.0, D, Z1, 7.6, "bois_brun", [(2.0, 3.0, 4.0, 5.0), (4.0, 5.0, 6.6, 7.3)], plank=0.2)
    # planchers intérieurs
    B.aabb("bois_sombre", 0.0, 19.7, 0.0, D, Z1 - 0.22, Z1)
    B.aabb("bois_sombre", 6.9, 19.7, 0.0, D, Z2 - 0.25, Z2)
    B.aabb("bois_sombre", 0.0, 6.9, 0.0, D, Z2L - 0.22, Z2L)


def build_roofs():
    # --- toit gauche : vieille tôle brune, croupe à gauche ---
    ez, rz = 7.6, 10.0
    yf, yb, yr = -1.95, D + 0.55, 2.8
    xl, xrr, xridge = -0.45, 6.95, 1.05
    mats_old = ["tole_vieille", "tole_vieille", "tole_vieille", "tole_rouille"]
    sheet_roof("toit_g_av", (xl, yf, ez), (xrr, yf, ez), (xridge, yr, rz), (xrr, yr, rz), mats_old)
    sheet_roof("toit_g_ar", (xrr, yb, ez), (xl, yb, ez), (xrr, yr, rz), (xridge, yr, rz), mats_old)
    sheet_roof("toit_g_croupe", (xl, yb, ez), (xl, yf, ez), (xridge, yr, rz), (xridge, yr, rz), mats_old, sheet_w=0.7)
    # faîtage
    ridge_cap(xridge, xrr, yr, rz, math.atan2(rz - ez, yr - yf), "tole_vieille")
    # chevrons + rives
    for x in [xl + 0.3 + i * 0.55 for i in range(14)]:
        if xridge + 0.15 < x < xrr:
            brace((x, yf + 0.05, ez - 0.07), (x + (0 if x > xridge else (xridge - x) * 0.0), yr, rz - 0.08), "bois_sombre", 0.07)
    B.aabb("bois_sombre", xl, xrr, yf - 0.02, yf + 0.05, ez - 0.2, ez - 0.02)
    # --- toit milieu : tôle galvanisée rouillée, pignon à droite ---
    ez2, rz2 = 8.5, 10.0
    yf2, yb2, yr2 = -0.45, D + 0.45, 3.5
    x0m, x1m = 6.55, 12.35
    mats = ["tole_rouille", "tole_bleue", "tole_rouille", "tole_bleue", "tole_rouille"]
    sheet_roof("toit_m_av", (x0m, yf2, ez2), (x1m, yf2, ez2), (x0m, yr2, rz2), (x1m, yr2, rz2), mats, sheet_l=1.35)
    sheet_roof("toit_m_ar", (x1m, yb2, ez2), (x0m, yb2, ez2), (x1m, yr2, rz2), (x0m, yr2, rz2), mats, sheet_l=1.35)
    ridge_cap(x0m, x1m, yr2, rz2, math.atan2(rz2 - ez2, yr2 - yf2), "tole_rouille")
    # pannes visibles sous les débords
    for yy in (yf2 + 0.15, yf2 + 0.9):
        zz = ez2 + (yy - yf2) / (yr2 - yf2) * (rz2 - ez2) - 0.07
        B.aabb("bois_sombre", x0m, x1m, yy - 0.04, yy + 0.04, zz - 0.08, zz)
    B.aabb("bois_sombre", x0m, x1m, yf2 - 0.02, yf2 + 0.05, ez2 - 0.18, ez2 - 0.02)
    # bandeau de rive sur le pignon
    for sgn, y0 in ((1, yf2), (-1, yb2)):
        brace((x1m - 0.02, y0, ez2), (x1m - 0.02, yr2, rz2), "bois_sombre", 0.08)


def build_awnings():
    # stores en toile sous la galerie du 2e
    for x0, x1 in ((7.5, 9.4), (10.3, 13.4), (15.55, 17.4)):
        cloth(f"store_{x0}", x0, x1, -1.58, Z2 - 0.32, 0.62, "toile_beige", folds=0.055, sag=0.08)
    # banderoles sous la galerie du 1er
    for x0, x1, m in ((6.62, 9.4, "toile_blanche"), (10.25, 13.4, "toile_beige"), (14.6, 17.6, "toile_beige")):
        cloth(f"banderole_{x0}", x0, x1, -1.7, Z1 - 0.3, 0.42, m, folds=0.06, sag=0.05)
    # toile au 2e étage gauche
    cloth("store_g", 1.2, 2.9, -1.5, 7.55, 0.4, "toile_beige", folds=0.03, sag=0.05)


def cable(name, anchors, sag=0.25, r=0.007, mat="cable"):
    """Câble électrique en chaînette passant par une liste de points d'ancrage."""
    pts = []
    for a, b in zip(anchors, anchors[1:]):
        a, b = Vector(a), Vector(b)
        for k in range(24):
            t = k / 24
            p = a.lerp(b, t)
            p.z -= sag * (a - b).length / 4 * 4 * t * (1 - t)
            pts.append(p)
    pts.append(Vector(anchors[-1]))
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = r
    cu.bevel_resolution = 2
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for p, q in zip(sp.points, pts):
        p.co = (q.x, q.y, q.z, 1.0)
    ob = bpy.data.objects.new(name, cu)
    ob.data.materials.append(MATS[mat])
    SCENE.collection.objects.link(ob)
    return ob


def jerrycan(x, y, z, mat="plastique_jaune", rot=0.0):
    R = Matrix.Rotation(rot, 3, "Z")
    B.box(mat, (x, y, z + 0.2), (0.3, 0.17, 0.38), R)
    B.box(mat, Vector((x, y, z + 0.42)) + R @ Vector((0.04, 0, 0)), (0.14, 0.04, 0.05), R)
    B.box(mat, Vector((x, y, z + 0.42)) + R @ Vector((-0.1, 0, 0)), (0.05, 0.05, 0.06), R)


def bucket(name, x, y, z, mat="plastique_bleu", s=1.0):
    lathe(name, [(0.0, 0.0), (0.12 * s, 0.0), (0.15 * s, 0.3 * s), (0.155 * s, 0.31 * s), (0.14 * s, 0.31 * s),
                 (0.11 * s, 0.03 * s), (0.0, 0.03 * s)], mat, (x, y, z), segs=24, cap=False)


def barrel(name, x, y, z, mat="plastique_bleu"):
    lathe(name, [(0.0, 0.0), (0.27, 0.0), (0.29, 0.08), (0.29, 0.8), (0.27, 0.88), (0.0, 0.88)], mat, (x, y, z),
          segs=32, cap=False)


def chair(x, y, z, mat="plastique_blanc", rot=0.0, tip=0.0):
    R = Matrix.Rotation(rot, 3, "Z") @ Matrix.Rotation(tip, 3, "X")
    c = Vector((x, y, z))
    B.box(mat, c + R @ Vector((0, 0, 0.43)), (0.44, 0.42, 0.03), R)
    B.box(mat, c + R @ Vector((0, 0.2, 0.68)), (0.42, 0.03, 0.42), R @ Matrix.Rotation(-0.12, 3, "X"))
    for dx in (-0.19, 0.19):
        for dy in (-0.18, 0.18):
            B.box(mat, c + R @ Vector((dx, dy, 0.21)), (0.035, 0.035, 0.43), R)


def crate(x, y, z, mat="bois_gris", rot=0.0, s=(0.5, 0.35, 0.3)):
    R = Matrix.Rotation(rot, 3, "Z")
    sx, sy, sz = s
    c = Vector((x, y, z))
    for k in range(3):
        zz = 0.04 + k * sz / 3
        for sgn in (-1, 1):
            B.box(mat, c + R @ Vector((0, sgn * sy / 2, zz + sz / 8)), (sx, 0.015, sz / 4), R)
            B.box(mat, c + R @ Vector((sgn * sx / 2, 0, zz + sz / 8)), (0.015, sy, sz / 4), R)
    B.box(mat, c + R @ Vector((0, 0, 0.01)), (sx, sy, 0.02), R)


def plant(name, x, y, z, s=1.0):
    jar(name + "_pot", x, y, z, 0.6 * s)
    leaves_cluster(name, [(Vector((x, y, z + 0.55 * s)), 0.3 * s)], 180, 0.09 * s, "feuillage_clair")


def leaves_cluster(name, clusters, n_per, size, mat):
    verts, faces = [], []
    for c, rad in clusters:
        for _ in range(n_per):
            d = Vector((random.gauss(0, 1), random.gauss(0, 1), random.gauss(0, 1))).normalized()
            p = c + d * rad * random.random() ** 0.35
            q = Euler((random.uniform(0, 6.3), random.uniform(0, 6.3), random.uniform(0, 6.3))).to_matrix()
            s = size * random.uniform(0.6, 1.3)
            b = len(verts)
            for dx, dy in ((-0.5, 0), (0, -0.25), (0.5, 0), (0, 0.25)):
                verts.append(p + q @ Vector((dx * s, dy * s, 0)))
            faces.append((b, b + 1, b + 2, b + 3))
    return mesh_object(name, verts, faces, mat)


def stones(x0, x1, y0, y1, z, n, mat="beton", smax=0.08):
    for _ in range(n):
        s = random.uniform(0.02, smax)
        B.box(mat, (random.uniform(x0, x1), random.uniform(y0, y1), z + s * 0.3),
              (s * random.uniform(0.6, 1.4), s * random.uniform(0.6, 1.4), s * random.uniform(0.4, 0.9)),
              Euler((random.uniform(-0.5, 0.5), random.uniform(-0.5, 0.5), random.uniform(0, 3))).to_matrix())


def build_props():
    # sacs et jarres empilés à gauche (comme sur la référence)
    for i, (x, y, z) in enumerate([(-0.75, -1.3, 0.14), (-0.4, -1.8, 0.14), (-0.85, -0.6, 0.14), (-1.2, -1.1, 0.14),
                                   (-0.6, -1.0, 0.55), (-1.0, -1.6, 0.14), (-0.3, -2.3, 0.14)]):
        sack(f"sac_{i}", x, y, z, random.uniform(0.3, 0.38))
    for i, (x, y, z, s) in enumerate([(-0.2, -0.55, 0.14, 1.0), (0.25, -0.5, 0.14, 0.95), (-0.05, -1.05, 0.14, 1.05),
                                       (0.05, -0.7, 0.68, 0.9), (0.35, -1.0, 0.14, 0.9), (-0.45, -0.35, 0.14, 1.1),
                                       (0.3, -0.75, 0.66, 0.85)]):
        jar(f"jarre_{i}", x, y, z, s)
    # bacs à ordures verts
    bx, by = 20.4, 0.7
    B.aabb("vert_bac", bx - 0.5, bx + 0.5, by - 0.62, by + 0.62, 0.3, 1.25)
    B.box("vert_bac", (bx, by, 1.3), (1.1, 1.34, 0.06), Matrix.Rotation(0.06, 3, "X"))
    for dx in (-0.4, 0.4):
        for dy in (-0.5, 0.5):
            B.aabb("bois_sombre", bx + dx - 0.05, bx + dx + 0.05, by + dy - 0.05, by + dy + 0.05, 0.12, 0.3)
    B.aabb("vert_bac", 19.35, 20.2, -1.0, -0.3, 0.14, 1.05)
    B.box("vert_bac", (19.77, -0.65, 1.09), (0.92, 0.76, 0.05), Matrix.Rotation(-0.05, 3, "Y"))
    stones(19.2, 21.0, -1.6, 1.6, 0.13, 25, "terre", 0.1)

    # galerie du 1er étage
    z = Z1 + 0.03
    chair(8.1, -0.7, z, "plastique_blanc", 0.4)
    chair(14.1, -0.8, z, "plastique_vert", -0.3)
    jerrycan(10.6, -0.25, z, "plastique_jaune", 0.2)
    jerrycan(10.95, -0.3, z, "plastique_jaune", -0.1)
    jerrycan(16.9, -0.3, z, "plastique_jaune", 0.5)
    bucket("seau_1", 12.3, -0.4, z, "plastique_bleu")
    bucket("seau_2", 18.0, -1.2, z, "plastique_rouge", 0.9)
    crate(17.7, -0.45, z, rot=0.3)
    crate(17.7, -0.45, z + 0.3, rot=0.1)
    plant("plante_1", 6.95, -1.3, z, 1.0)
    plant("plante_2", 19.3, -1.3, z, 1.1)
    plant("plante_3", 1.6, -0.6, z, 0.9)
    # galerie gauche du 2e
    z = Z2L + 0.03
    chair(3.6, -0.8, z, "plastique_blanc", -0.5)
    plant("plante_4", 0.4, -1.2, z, 0.9)
    plant("plante_5", 6.1, -1.2, z, 1.0)
    bucket("seau_3", 5.3, -0.3, z, "plastique_jaune", 0.8)
    # terrasse
    z = Z2 + 0.04
    for i, (x, y, m, r) in enumerate([(13.4, 5.9, "plastique_jaune", 0.1), (13.75, 6.0, "plastique_jaune", -0.3),
                                      (14.1, 5.85, "plastique_bleu", 0.2), (12.6, 0.4, "plastique_jaune", 1.2)]):
        jerrycan(x, y, z, m, r)
    barrel("fut_1", 19.0, 6.3, z, "plastique_bleu")
    barrel("fut_2", 18.35, 6.4, z, "plastique_rouge")
    chair(16.9, 5.9, z, "plastique_blanc", 2.6)
    chair(17.4, 6.2, z, "plastique_blanc", 2.9)
    crate(14.9, 4.9, z, rot=0.0)
    crate(14.9, 4.9, z + 0.3, rot=0.2)
    crate(15.35, 4.55, z, rot=-0.1)
    bucket("seau_4", 14.4, 0.6, z, "plastique_rouge")
    for i, (x, y) in enumerate([(15.0, 6.3), (14.6, 6.5)]):
        sack(f"sac_t{i}", x, y, z, 0.3)
    stones(12.2, 19.5, -1.5, 6.9, Z2 + 0.035, 40, "terre", 0.06)

    # rue : tabourets, caisses, pierres, gravats
    chair(9.6, -1.4, 0.14, "plastique_vert", 0.7)
    crate(13.0, -1.0, 0.14, rot=0.15)
    jerrycan(15.6, -1.2, 0.14, "plastique_jaune", 1.0)
    bucket("seau_5", 15.9, -1.0, 0.14, "plastique_bleu", 1.0)
    stones(-1.5, 21.5, -3.3, -0.8, 0.13, 120, "beton", 0.06)
    stones(-6.0, 26.0, -9.0, -3.5, 0.0, 160, "terre", 0.07)

    # sable accumulé : pied du socle, bordure côté rue, pied du mur latéral, coins de terrasse
    mound("sable_socle", (6.7, -0.72, 0.14), (19.6, -0.72, 0.14), 0.45, 0.05, side=-1)
    mound("sable_escalier", (1.0, -2.08, 0.14), (5.6, -2.08, 0.14), 0.35, 0.04, side=-1)
    mound("sable_bordure", (-1.6, -3.3, 0.14), (21.3, -3.3, 0.14), 0.4, 0.035, side=-1)
    mound("sable_route", (-6.0, -3.46, 0.0), (26.0, -3.46, 0.0), 0.45, 0.035, side=-1)
    mound("sable_cote", (19.72, -0.1, 0.12), (19.72, 7.0, 0.12), 0.5, 0.06, side=-1)
    mound("sable_terrasse", (12.15, 6.95, Z2 + 0.035), (19.65, 6.95, Z2 + 0.035), 0.3, 0.03, side=-1)
    spots = [(random.uniform(-1.5, 21.3), -3.33 + random.uniform(-0.04, 0.06), 0.13) for _ in range(28)]
    spots += [(random.uniform(-6, 26), -3.5 - random.uniform(0, 0.3), 0.0) for _ in range(40)]
    spots += [(19.72 + random.uniform(0, 0.25), random.uniform(0, 7), 0.12) for _ in range(12)]
    spots += [(random.uniform(6.7, 19.5), -0.74, 0.14) for _ in range(10)]
    spots += [(random.uniform(0.5, 6.5), -0.02, 0.14) for _ in range(6)]
    grass("herbes", spots)
    grass("herbes_toit", [(random.uniform(-0.3, 6.8), -1.85, 7.66) for _ in range(6)], n=8, hmax=0.15)

    # électricité : compteurs, câbles le long de la façade et vers la terrasse
    B.aabb("plastique_blanc", 6.75, 7.05, -0.12, 0.0, 1.8, 2.2)
    B.aabb("plastique_blanc", 19.75, 19.85, 1.6, 1.9, 1.8, 2.2)
    cable("cable_1", [(0.3, -0.12, 2.9), (6.6, -0.12, 2.92), (12.0, -0.12, 2.9), (19.6, -0.12, 2.92)], sag=0.12)
    cable("cable_2", [(0.3, -0.18, 2.95), (19.6, -0.18, 2.95)], sag=0.06)
    cable("cable_3", [(6.9, -0.08, 2.2), (6.9, -0.12, 2.9)], sag=0.0)
    cable("cable_4", [(19.6, -1.6, 6.1), (19.8, 1.75, 2.2)], sag=0.35)
    cable("cable_5", [(12.2, -1.55, 6.15), (19.6, -1.6, 6.1)], sag=0.25)


TREES = []


def tree(i, x, y, s, mat="feuillage"):
    lathe(f"tronc_{i}", [(0.28 * s / 4, 0), (0.22 * s / 4, s * 0.8), (0.12 * s / 4, s * 1.3)], "bois_sombre",
          (x, y, 0), segs=12)
    TREES.append(bpy.data.objects[f"tronc_{i}"])
    clusters = []
    tb = Builder()
    for k in range(9):
        a = random.uniform(0, 6.3)
        rr = random.uniform(0.2, 0.75) * s * 0.55
        c = Vector((x + math.cos(a) * rr, y + math.sin(a) * rr, s * random.uniform(1.15, 1.75)))
        clusters.append((c, s * random.uniform(0.3, 0.45)))
        brace((x, y, s * 0.9), c, "bois_sombre", 0.09 * s / 4, builder=tb)
    TREES.extend(tb.finish(bevel=0))
    ob = leaves_cluster(f"feuilles_{i}", clusters, 900, 0.2, mat)
    TREES.append(ob)


def build_trees():
    """Arbres en arrière-plan (vues 3/4 et dessus) : feuillage en milliers de feuilles."""
    for i, (x, y, s) in enumerate([(-4.5, 10, 3.6), (-7, 5, 3.0), (25, 11, 3.8), (26, 6, 3.2), (-2, 15, 4.0),
                                   (21, 16, 4.2), (10, 17, 4.5), (-3.5, -1.0, 3.4)]):
        tree(i, x, y, s, "feuillage" if i % 2 else "feuillage_clair")



# ----------------------------------------------------------------------------
# Lumière, ciel, caméras
# ----------------------------------------------------------------------------
def setup_world():
    w = bpy.data.worlds.new("ciel")
    SCENE.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    sky = nt.nodes.new("ShaderNodeTexSky")
    for st in ("MULTIPLE_SCATTERING", "NISHITA", "SINGLE_SCATTERING", "HOSEK_WILKIE"):
        try:
            sky.sky_type = st
            break
        except Exception:
            pass
    for attr, v in (("sun_disc", False), ("sun_elevation", math.radians(38)), ("sun_rotation", math.radians(-35)),
                    ("altitude", 300.0), ("air_density", 1.2), ("dust_density", 2.0)):
        if hasattr(sky, attr):
            try:
                setattr(sky, attr, v)
            except Exception:
                pass
    bg_light = nt.nodes.new("ShaderNodeBackground")
    bg_light.inputs["Strength"].default_value = 0.11
    nt.links.new(sky.outputs[0], bg_light.inputs["Color"])
    # fond vu par la caméra : dégradé bleu pâle comme sur la référence
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    rp = nt.nodes.new("ShaderNodeValToRGB")
    rp.color_ramp.elements[0].position = 0.0
    rp.color_ramp.elements[0].color = srgb("a3c1e6")
    rp.color_ramp.elements[1].position = 0.35
    rp.color_ramp.elements[1].color = srgb("6d9ad6")
    nt.links.new(sep.outputs[2], rp.inputs[0])
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Strength"].default_value = 1.0
    nt.links.new(rp.outputs[0], bg_cam.inputs["Color"])
    lp = nt.nodes.new("ShaderNodeLightPath")
    ms = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], ms.inputs[0])
    nt.links.new(bg_light.outputs[0], ms.inputs[1])
    nt.links.new(bg_cam.outputs[0], ms.inputs[2])
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(ms.outputs[0], out.inputs["Surface"])

    hdr = os.path.join(ASSET_DIR, "hdri", "ciel.hdr")
    if os.path.exists(hdr):
        # ciel photographié (HDRI) : il éclaire la scène et apparaît en fond ; on le tourne pour placer
        # son soleil devant à gauche, comme sur la référence
        import numpy as np
        img = bpy.data.images.load(hdr)
        W, H = img.size
        arr = np.empty(W * H * 4, np.float32)
        img.pixels.foreach_get(arr)
        lum = arr.reshape(H, W, 4)[:, :, :3].sum(axis=2)
        row, col = np.unravel_index(np.argmax(lum), lum.shape)
        alpha_h = (0.5 - (col + 0.5) / W) * 2 * math.pi     # projection équirectangulaire de Cycles
        alpha_d = math.atan2(-0.52, -0.7)
        theta = alpha_h - alpha_d
        nt.nodes.clear()
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Rotation"].default_value = (0, 0, theta)
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = img
        bg = nt.nodes.new("ShaderNodeBackground")
        bg.inputs["Strength"].default_value = 1.0
        out = nt.nodes.new("ShaderNodeOutputWorld")
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs[0], env.inputs["Vector"])
        nt.links.new(env.outputs[0], bg.inputs["Color"])
        nt.links.new(bg.outputs[0], out.inputs["Surface"])
        print("HDRI", hdr, "soleil à", round(math.degrees((row + 0.5) / H * math.pi - math.pi / 2), 1), "° de hauteur")
    sun = bpy.data.lights.new("soleil", "SUN")
    sun.energy = 7.0
    sun.angle = math.radians(1.6)
    sun.color = (1.0, 0.83, 0.64)
    ob = bpy.data.objects.new("soleil", sun)
    SCENE.collection.objects.link(ob)
    direction = Vector((-0.7, -0.52, 0.62)).normalized()   # soleil haut, devant à gauche (ombres des galeries)
    ob.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    if os.path.exists(hdr):
        sun.energy = 0.0          # le soleil vient du ciel photographié


def add_camera(name, loc, target, lens=50, ortho=None, shift=(0, 0)):
    cam = bpy.data.cameras.new(name)
    cam.clip_end = 500
    if ortho:
        cam.type = "ORTHO"
        cam.ortho_scale = ortho
    else:
        cam.lens = lens
    cam.shift_x, cam.shift_y = shift
    ob = bpy.data.objects.new(name, cam)
    SCENE.collection.objects.link(ob)
    ob.location = loc
    d = Vector(target) - Vector(loc)
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    return ob


VIEWS = {
    # nom : (position, cible, focale, ortho, ratio, décalage)
    "front": ((9.85, -48.0, 5.0), (9.85, 0.0, 5.0), 70, None, 928 / 497, (0, 0.0)),
    "side": ((60.0, 3.3, 5.0), (0.0, 3.3, 5.0), 115, None, 606 / 497, (0, 0.0)),
    "three_quarter": ((25.0, -17.5, 11.0), (9.4, 2.2, 4.3), 30, None, 848 / 524, (0, 0)),
    "top": ((10.2, 2.7, 60.0), (10.2, 2.7, 0.0), 50, 25.0, 688 / 524, (0, 0)),
    "detail": ((9.6, -9.0, 1.75), (11.6, 0.0, 3.0), 30, None, 16 / 10, (0, 0)),
    # --- intérieur
    "coupe": ((9.85, -30.0, 4.3), (9.85, 0.0, 4.3), 50, 21.6, 1.9, (0, 0)),
    "plan_rdc": ((9.85, 3.0, 40.0), (9.85, 3.0, 0.0), 50, 21.4, 2.3, (0, 0)),
    "plan_e1": ((9.85, 3.0, 40.0), (9.85, 3.0, 0.0), 50, 21.4, 2.3, (0, 0)),
    "plan_e2": ((9.85, 3.0, 40.0), (9.85, 3.0, 0.0), 50, 21.4, 2.3, (0, 0)),
    "int_epicerie": ((16.65, 0.35, 1.7), (18.4, 6.2, 1.15), 15, None, 16 / 10, (0, 0)),
    "int_tissus": ((9.75, 0.45, 1.75), (7.3, 5.6, 1.25), 15, None, 16 / 10, (0, 0)),
    "int_escalier": ((4.25, 6.4, 1.55), (6.0, 2.6, 2.7), 15, None, 16 / 10, (0, 0)),
    "int_salon": ((11.85, 0.35, 4.85), (7.0, 3.2, 4.1), 15, None, 16 / 10, (0, 0)),
    "int_chambre": ((9.45, 3.8, 5.05), (7.2, 6.6, 3.8), 15, None, 16 / 10, (0, 0)),
    "int_studio": ((11.85, 0.35, 7.95), (7.2, 5.6, 7.0), 15, None, 16 / 10, (0, 0)),
}


EXTERIOR_VIEWS = ["front", "side", "three_quarter", "top", "detail"]
INTERIOR_VIEWS = ["coupe", "plan_rdc", "plan_e1", "plan_e2", "int_epicerie", "int_tissus", "int_escalier",
                  "int_salon", "int_chambre", "int_studio"]
VIEW_OPTS = {
    "coupe": {"mode": "coupe", "exposure": 0.45},
    "plan_rdc": {"mode": "plan", "level": 0, "clip": 40.0 - 2.25, "exposure": 0.35},
    "plan_e1": {"mode": "plan", "level": 1, "clip": 40.0 - 5.1, "exposure": 0.35},
    "plan_e2": {"mode": "plan", "level": 2, "clip": 40.0 - 7.45, "exposure": 0.35},
}
for _v in INTERIOR_VIEWS:
    if _v.startswith("int_"):
        # boutiques éclairées aux néons : exposition plus forte ; logements : ampoules nues
        VIEW_OPTS[_v] = {"mode": "interieur", "exposure": 0.9 if _v in ("int_epicerie", "int_tissus") else 0.35}


def tag_and_organize():
    """Niveau / façade pour chaque objet, puis rangement en collections (utile au moteur de jeu)."""
    roofs = ("toit_g", "toit_m", "appentis", "bache")
    for ob in SCENE.objects:
        if "niveau" in ob:
            continue
        if ob.type in ("MESH", "CURVE"):
            pts = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
            c = sum(pts, Vector()) / 8
        else:
            c = ob.matrix_world.translation
        ob["niveau"] = 3 if ob.name.startswith(roofs) else level_of(c.z)
        ob["facade"] = bool(c.y < 0.2)
    cols = {}

    def col(name):
        if name not in cols:
            c = bpy.data.collections.new(name)
            SCENE.collection.children.link(c)
            cols[name] = c
        return cols[name]

    tree_set = set(o.name for o in TREES)
    for ob in list(SCENE.objects):
        if ob.name.startswith("COL_"):
            dest = "Collisions"
        elif "porte" in ob:
            dest = "Portes"
        elif ob.type == "LIGHT":
            dest = "Lumieres"
        elif ob.type == "CAMERA":
            dest = "Cameras"
        elif ob.name in tree_set:
            dest = "Environnement"
        elif ob["niveau"] == 0 and ob["facade"] and ob.name.startswith(("B_asphalte", "B_trottoir", "sable_", "herbes")):
            dest = "Environnement"
        else:
            dest = NIVEAUX[ob["niveau"]]
        for c in ob.users_collection:
            c.objects.unlink(ob)
        col(dest).objects.link(ob)


def setup_render(samples):
    SCENE.render.engine = "CYCLES"
    cy = SCENE.cycles
    cy.samples = samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.use_denoising = True
    try:
        cy.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    cy.max_bounces = 6
    cy.diffuse_bounces = 4
    cy.glossy_bounces = 3
    cy.blur_glossy = 0.5
    cy.transparent_max_bounces = 4
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.device = "CPU"
    if ARGS.gpu:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
            try:
                prefs.compute_device_type = kind
                prefs.get_devices()
                if any(d.type == kind for d in prefs.devices):
                    for d in prefs.devices:
                        d.use = True
                    cy.device = "GPU"
                    break
            except Exception:
                pass
    vs = SCENE.view_settings
    try:
        vs.view_transform = "AgX"
        vs.look = "AgX - High Contrast"
    except Exception:
        try:
            vs.view_transform = "Filmic"
            vs.look = "Medium High Contrast"
        except Exception:
            pass
    vs.exposure = 0.25
    SCENE.render.image_settings.file_format = "PNG"
    SCENE.render.film_transparent = False


exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.py"), encoding="utf-8").read())
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "interieur.py"), encoding="utf-8").read())


def build_all():
    build_materials()
    apply_textures(ARGS.textures or os.path.join(ASSET_DIR, "textures"))
    build_ground_and_street()
    build_ground_floor()
    build_floor1()
    build_floor2()
    build_right_block()
    build_closure()
    build_props()
    build_trees()
    B.finish()
    build_roofs()
    B.finish()
    build_awnings()
    if INTERIOR:
        make_collisions()
    setup_world()
    for name, (loc, tgt, lens, ortho, ratio, shift) in VIEWS.items():
        if name in INTERIOR_VIEWS and not INTERIOR:
            continue
        cam = add_camera("cam_" + name, loc, tgt, lens, ortho, shift)
        opt = VIEW_OPTS.get(name, {})
        if "clip" in opt:
            cam.data.clip_start = opt["clip"]
        if name.startswith("int_"):
            cam.data.clip_start = 0.05
    tag_and_organize()


def apply_view(name):
    """Visibilité, exposition et soleil propres à chaque vue."""
    opt = VIEW_OPTS.get(name, {})
    mode = opt.get("mode", "exterieur")
    tree_set = set(o.name for o in TREES)
    sun = bpy.data.objects["soleil"]
    sun_dir = Vector((-0.7, -0.52, 0.62)).normalized()
    if mode == "plan":
        sun_dir = Vector((-0.25, -0.35, 0.9)).normalized()
    sun.rotation_euler = (-sun_dir).to_track_quat("-Z", "Y").to_euler()
    SCENE.view_settings.exposure = 0.6 + opt.get("exposure", 0.0)
    for ob in SCENE.objects:
        if ob.name.startswith("COL_") or ob.type == "CAMERA":
            ob.hide_render = True
            continue
        hide = False
        if ob.name in tree_set:
            hide = name in ("front", "side") or mode in ("coupe", "plan")
        elif ob.type == "LIGHT" and ob.name.startswith("Lum_"):
            hide = mode == "exterieur" or (mode == "plan" and ob.get("niveau", 0) > opt["level"])
        elif mode == "coupe":
            hide = bool(ob.get("facade", False))
        if "porte" in ob and ob.get("facade") and "angle_ouverture_deg" in ob:
            # portes d'entrée ouvertes pour les vues intérieures (lumière du jour), fermées sinon
            ouvrir = mode in ("interieur", "plan") and ob.get("niveau", 0) <= 1
            ob.rotation_euler.z = math.radians(ob["angle_ouverture_deg"] * 0.8) if ouvrir else 0.0
        elif mode == "plan":
            hide = ob.get("niveau", 0) > opt["level"] or "plafond" in ob.name
        ob.hide_render = hide


def render(view, samples, res, outdir):
    setup_render(samples)
    os.makedirs(outdir, exist_ok=True)
    groups = {"all": EXTERIOR_VIEWS + (INTERIOR_VIEWS if INTERIOR else []), "exterieur": EXTERIOR_VIEWS,
              "interieur": INTERIOR_VIEWS}
    names = groups.get(view, view.split(","))
    for name in names:
        ratio = VIEWS[name][4]
        SCENE.camera = bpy.data.objects["cam_" + name]
        apply_view(name)
        SCENE.render.resolution_x = res
        SCENE.render.resolution_y = int(res / ratio)
        SCENE.render.resolution_percentage = 100
        SCENE.render.filepath = os.path.join(outdir, f"{name}{ARGS.suffix}.png")
        bpy.ops.render.render(write_still=True)
        print("RENDU", SCENE.render.filepath)


def export_game(outdir):
    """Export GLB (Godot, Unity) et FBX (Unreal). Les matériaux procéduraux ne passent pas dans les
    moteurs : ils sont remplacés ici par leur couleur de référence (textures cuites = étape suivante).
    Collisions : objets COL_xxx-colonly (reconnus tels quels par Godot)."""
    os.makedirs(outdir, exist_ok=True)
    for mname, m in MATS.items():
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        p = nt.nodes.new("ShaderNodeBsdfPrincipled")
        col = srgb(REF.get(mname, "808080"))
        p.inputs["Base Color"].default_value = col
        p.inputs["Roughness"].default_value = 0.8
        if mname in ("ampoule", "neon"):
            p.inputs["Emission Color"].default_value = col
            p.inputs["Emission Strength"].default_value = 5.0
        if mname == "verre":
            p.inputs["Roughness"].default_value = 0.1
        nt.links.new(p.outputs[0], out.inputs["Surface"])
    for ob in DOORS:
        ob.rotation_euler.z = 0.0          # toutes les portes fermées dans le jeu
        ob.name = ob.name + "-convcol"   # Godot : collision convexe qui suit le vantail
    tree_set = set(o.name for o in TREES)
    for ob in SCENE.objects:
        ob.select_set(ob.type in ("MESH", "CURVE", "LIGHT") and ob.name not in tree_set and ob.name != "soleil")
    glb = os.path.join(outdir, "batiment.glb")
    bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", use_selection=True, export_apply=True,
                              export_extras=True, export_lights=True, export_cameras=False)
    fbx = os.path.join(outdir, "batiment.fbx")
    bpy.ops.export_scene.fbx(filepath=fbx, use_selection=True, use_mesh_modifiers=True,
                             object_types={"MESH", "LIGHT"}, add_leaf_bones=False, use_custom_props=True)
    print("EXPORT", glb, fbx)


if __name__ == "__main__":
    build_all()
    if ARGS.blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(ARGS.blend))
        print("BLEND", ARGS.blend)
    if ARGS.view != "none":
        render(ARGS.view, ARGS.samples, ARGS.res, ARGS.out)
    if ARGS.export_game:
        export_game(ARGS.export_game)
