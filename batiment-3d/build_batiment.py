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


def new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    MATS[name] = m
    return m, N(m)


def grime(t, col, ao_dist=0.5, ground=1.3, strength=0.6):
    """Salissures : occlusion, remontées au pied du mur, coulures verticales."""
    ao = t.ao(ao_dist)
    aof = t.maprange(t.sep(ao).outputs[0] if False else t.math("POWER", t.math("ADD", ao_dummy(t, ao), 0.0), 1.0), 0.2, 1.0, 1 - strength, 1.0)
    c = t.mix(1.0, col, t.math("ADD", aof, 0.0), "MULTIPLY")
    z = t.sep(t.coord()).outputs[2]
    foot = t.maprange(z, 0.0, ground, 0.55, 1.0)
    c = t.mix(1.0, c, foot, "MULTIPLY")
    streak = t.noise(3.0, 4.0, 0.6, t.coord((14, 14, 0.6)))
    streak = t.maprange(streak, 0.45, 0.75, 1.0, 0.78)
    c = t.mix(1.0, c, streak, "MULTIPLY")
    return c


def ao_dummy(t, ao_color):
    # Convertit la couleur AO en valeur (moyenne RGB)
    rgb2bw = t.n("ShaderNodeRGBToBW")
    t.link(ao_color, rgb2bw.inputs[0])
    return rgb2bw.outputs[0]


def wood_color(t, base, dark, light):
    """Bois brut patiné : veines étirées verticalement + variation par planche."""
    grain = t.noise(2.5, 10.0, 0.62, t.coord((26, 26, 1.2)))
    c = t.ramp(grain, [(0.30, dark), (0.55, base), (0.80, light)])
    isl = t.island()
    var = t.maprange(isl, 0.0, 1.0, 0.65, 1.25)
    c = t.mix(1.0, c, t.math("ADD", var, 0.0), "MULTIPLY")
    gray = t.noise(1.2, 3.0, 0.5, t.coord())
    c = t.mix(t.maprange(gray, 0.35, 0.7, 0.0, 0.55), c, srgb("8a8379"), "MIX")  # bois grisé par le soleil
    return c, grain


def mat_wood(name, base, dark, light, rough=0.85, grime_s=0.55):
    m, t = new_mat(name)
    c, grain = wood_color(t, srgb(base), srgb(dark), srgb(light))
    c = grime(t, c, strength=grime_s)
    fine = t.noise(40.0, 6.0, 0.7, t.coord((3, 3, 0.4)))
    h = t.math("ADD", t.math("MULTIPLY", grain, 0.6), t.math("MULTIPLY", fine, 0.4))
    t.out(t.o(t.bsdf(c, rough, normal=t.bump(h, 0.35, 0.004))))
    return m


def mat_painted(name, paint, base="6e4a2c", dark="3b2716", light="9a7148", peel=0.42, fade="d8d2c4",
                rough=0.82, grime_s=0.6, scale=3.0):
    """Bois ou tôle peint(e), écaillé(e) et délavé(e)."""
    m, t = new_mat(name)
    wood, grain = wood_color(t, srgb(base), srgb(dark), srgb(light))
    pv = t.noise(0.8, 3.0, 0.5, t.coord())
    pcol = t.mix(t.maprange(pv, 0.3, 0.75, 0.0, 0.45), srgb(paint), srgb(fade))
    isl = t.island()
    pcol = t.mix(t.maprange(isl, 0.0, 1.0, 0.0, 0.25), pcol, srgb(fade))
    pn = t.noise(scale * 2.2, 12.0, 0.66, t.coord())
    big = t.noise(scale * 0.4, 3.0, 0.5, t.coord())
    pm = t.math("ADD", pn, t.math("MULTIPLY", t.math("SUBTRACT", big, 0.5), 0.35))
    mask = t.maprange(pm, peel, peel + 0.035, 0.0, 1.0)  # 0 = bois à nu, 1 = peinture
    c = t.mix(mask, wood, pcol)
    st = t.noise(1.1, 9.0, 0.62, t.coord((1, 1, 0.7)))
    c = t.mix(t.maprange(st, 0.56, 0.7, 0.0, 0.75), c, srgb("6e5234"))
    st2 = t.noise(5.0, 6.0, 0.6, t.coord())
    c = t.mix(t.maprange(st2, 0.6, 0.72, 0.0, 0.5), c, srgb("3d2c1e"))
    c = grime(t, c, strength=grime_s)
    fine = t.noise(30.0, 6.0, 0.7, t.coord((4, 4, 0.5)))
    h = t.math("ADD", t.math("MULTIPLY", mask, 0.5), t.math("MULTIPLY", grain, 0.25))
    h = t.math("ADD", h, t.math("MULTIPLY", fine, 0.25))
    r = t.maprange(mask, 0.0, 1.0, 0.9, rough)
    t.out(t.o(t.bsdf(c, r, normal=t.bump(h, 0.45, 0.003))))
    return m


def mat_metal(name, galv="8d9aa3", rust="623a22", rust2="85502e", amount=0.5, painted=None, dark_roof=False):
    """Tôle galvanisée rouillée ; amount varie par objet (feuille) pour un effet patchwork."""
    m, t = new_mat(name)
    rnd = t.objrand()
    gv = t.noise(1.5, 4.0, 0.5, t.coord())
    base = t.mix(t.maprange(gv, 0.3, 0.7, 0.0, 1.0), srgb(galv), srgb("6c767c"))
    if painted:
        base = t.mix(0.85, base, srgb(painted))
    rv = t.noise(6.0, 8.0, 0.6, t.coord())
    rcol = t.ramp(rv, [(0.3, srgb("3a2414")), (0.5, srgb(rust)), (0.75, srgb(rust2))])
    streak = t.noise(2.0, 6.0, 0.6, t.coord((1.0, 1.0, 1.0)))
    n2 = t.noise(2.2, 10.0, 0.65, t.coord())
    thr = t.math("ADD", t.math("MULTIPLY", rnd, 0.22), 1.0 - amount - 0.12)
    rm = t.math("SUBTRACT", t.math("ADD", n2, t.math("MULTIPLY", streak, 0.4)), thr)
    rmask = t.maprange(rm, -0.1, 0.08, 0.0, 1.0)
    c = t.mix(rmask, base, rcol)
    if dark_roof:
        moss = t.noise(4.0, 6.0, 0.6, t.coord())
        c = t.mix(t.maprange(moss, 0.55, 0.7, 0.0, 0.5), c, srgb("2f2a1d"))
        c = t.mix(0.35, c, srgb("5b4a36"), "MULTIPLY")
    c = grime(t, c, ao_dist=0.3, ground=0.0001, strength=0.45)
    metal = t.maprange(rmask, 0.0, 1.0, 0.55 if not painted else 0.1, 0.0)
    rough = t.maprange(rmask, 0.0, 1.0, 0.5, 0.92)
    fine = t.noise(25.0, 8.0, 0.7, t.coord())
    h = t.math("ADD", t.math("MULTIPLY", rmask, 0.4), t.math("MULTIPLY", fine, 0.3))
    t.out(t.o(t.bsdf(c, rough, metal, normal=t.bump(h, 0.3, 0.002))))
    return m


def mat_stucco(name, col="c9b58f", grime_s=0.65):
    m, t = new_mat(name)
    v = t.noise(1.5, 6.0, 0.6, t.coord())
    c = t.ramp(v, [(0.3, srgb("a8936c")), (0.55, srgb(col)), (0.8, srgb("ddd0b0"))])
    patch = t.noise(3.5, 8.0, 0.6, t.coord())
    c = t.mix(t.maprange(patch, 0.58, 0.64, 0.0, 0.6), c, srgb("7d6b4e"))
    c = grime(t, c, ground=1.6, strength=grime_s)
    fine = t.noise(60.0, 8.0, 0.7, t.coord())
    h = t.math("ADD", t.math("MULTIPLY", fine, 0.5), t.math("MULTIPLY", patch, 0.5))
    t.out(t.o(t.bsdf(c, 0.95, normal=t.bump(h, 0.35, 0.004))))
    return m


def mat_concrete(name, col="9a978f", tiles=False, paint=None):
    m, t = new_mat(name)
    v = t.noise(2.0, 8.0, 0.6, t.coord())
    c = t.ramp(v, [(0.25, srgb("6f6c66")), (0.55, srgb(col)), (0.8, srgb("b4b0a6"))])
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
        b.inputs["Color1"].default_value = srgb("a19d93")
        b.inputs["Color2"].default_value = srgb("8a867d")
        b.inputs["Mortar"].default_value = srgb("4a4842")
        b.offset = 0.0
        c = t.mix(0.55, c, b.outputs["Color"], "MULTIPLY")
        c = t.mix(0.4, c, b.outputs["Color"], "OVERLAY")
        h = t.math("ADD", h, t.math("MULTIPLY", t.math("SUBTRACT", 1.0, b.outputs["Fac"]), 2.0))
    c = grime(t, c, ao_dist=0.6, ground=0.0001, strength=0.5)
    t.out(t.o(t.bsdf(c, 0.9, normal=t.bump(h, 0.25, 0.01))))
    return m


def mat_asphalt(name):
    m, t = new_mat(name)
    v = t.noise(0.6, 4.0, 0.5, t.coord())
    c = t.ramp(v, [(0.3, srgb("3b3936")), (0.7, srgb("54514c"))])
    g = t.noise(180.0, 2.0, 0.5, t.coord())
    c = t.mix(t.maprange(g, 0.55, 0.75, 0.0, 0.5), c, srgb("6d6a66"))
    t.out(t.o(t.bsdf(c, 0.92, normal=t.bump(g, 0.3, 0.01))))
    return m


def mat_plastic(name, col, rough=0.42):
    m, t = new_mat(name)
    geo = t.n("ShaderNodeNewGeometry")
    nz = t.sep(geo.outputs["Normal"]).outputs[2]
    dust = t.math("MULTIPLY", t.maprange(nz, 0.2, 0.9, 0.0, 0.7), t.noise(5.0, 6.0, 0.6, t.coord()))
    c = t.mix(dust, srgb(col), srgb("8b8273"))
    c = t.mix(1.0, c, t.maprange(t.noise(2.0, 5.0, 0.6, t.coord((8, 8, 0.6))), 0.4, 0.8, 1.0, 0.8), "MULTIPLY")
    r = t.maprange(dust, 0.0, 0.7, rough, 0.9)
    t.out(t.o(t.bsdf(c, r, spec=0.5)))
    return m


def mat_fabric(name, col, stain="8a6f45"):
    m, t = new_mat(name)
    s = t.noise(3.0, 8.0, 0.6, t.coord())
    c = t.mix(t.maprange(s, 0.5, 0.75, 0.0, 0.6), srgb(col), srgb(stain))
    c = t.mix(1.0, c, t.maprange(t.noise(2.0, 4.0, 0.6, t.coord((10, 10, 0.8))), 0.4, 0.8, 1.0, 0.85), "MULTIPLY")
    p = t.bsdf(c, 0.95, spec=0.2)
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
    t.out(t.o(t.bsdf(srgb(col), rough)))
    return m


def mat_terracotta(name):
    m, t = new_mat(name)
    v = t.noise(4.0, 6.0, 0.6, t.coord())
    c = t.ramp(v, [(0.3, srgb("7a5034")), (0.7, srgb("a8784f"))])
    c = grime(t, c, ground=0.6, strength=0.4)
    t.out(t.o(t.bsdf(c, 0.9)))
    return m


def mat_leaves(name):
    m, t = new_mat(name)
    v = t.noise(6.0, 6.0, 0.6, t.coord())
    c = t.ramp(v, [(0.3, srgb("2c3a17")), (0.7, srgb("6a7a2c"))])
    t.out(t.o(t.bsdf(c, 0.8)))
    return m


def build_materials():
    mat_wood("bois_brun", "7a5535", "3e2a18", "a07a52")
    mat_wood("bois_sombre", "4a3423", "241912", "6a4c32", grime_s=0.5)
    mat_wood("bois_gris", "857867", "4b4237", "a89b88")
    mat_painted("bleu_mur", "557f99", fade="98a9b0", peel=0.33, scale=2.5)
    mat_painted("bleu_poteau", "4f8a98", fade="a9c0c2", peel=0.36)
    mat_painted("turquoise", "3f9399", fade="8fbcbb", peel=0.31, scale=3.0)
    mat_painted("turquoise_rdc", "2c767c", fade="76a3a0", peel=0.33, scale=2.5, grime_s=0.7)
    mat_painted("jaune", "cfa53a", fade="e0cc88", peel=0.34, scale=2.4)
    mat_painted("vert_bac", "6c7430", base="5a4a2a", fade="a7a95e", peel=0.38, scale=4.0)
    mat_metal("tole_rouille", amount=0.42)
    mat_metal("tole_bleue", galv="8fa3b4", amount=0.18, painted="8199ae")
    mat_metal("tole_vieille", galv="8a8072", rust="4a3424", rust2="6b4a30", amount=0.35, dark_roof=True)
    mat_metal("store_metal", galv="3f9399", amount=0.25, painted="3a8d93")
    mat_metal("bache_verte", galv="6e8a3a", amount=0.15, painted="6f8a37")
    mat_stucco("enduit")
    mat_concrete("beton", "a8a296")
    mat_concrete("socle_turquoise", "8a9c98", paint="3d8a8d")
    mat_concrete("trottoir", "a19d93", tiles=True)
    mat_asphalt("asphalte")
    mat_plastic("citerne", "15181b")
    mat_fabric("toile_beige", "cdb58a")
    mat_fabric("toile_blanche", "d9d3c6", stain="a08e70")
    mat_fabric("linge_blanc", "d8d8dc", stain="b8b0a0")
    mat_fabric("linge_mauve", "a993c9", stain="8a78a8")
    mat_fabric("linge_lilas", "c7b6d6", stain="9d8eb0")
    mat_fabric("sac_jute", "a08458", stain="6a5434")
    mat_flat("interieur", "120e0b")
    mat_terracotta("terre_cuite")
    mat_leaves("feuillage")


# ----------------------------------------------------------------------------
# Constructeur de géométrie : on fusionne les boîtes par matériau
# ----------------------------------------------------------------------------
class Builder:
    def __init__(self):
        self.parts = {}

    def _get(self, mat):
        return self.parts.setdefault(mat, ([], []))

    def box(self, mat, center, size, rot=None):
        verts, faces = self._get(mat)
        c = Vector(center)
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

    def finish(self, bevel=0.006):
        for mat, (verts, faces) in self.parts.items():
            if not verts:
                continue
            me = bpy.data.meshes.new(f"m_{mat}")
            me.from_pydata([tuple(v) for v in verts], [], faces)
            me.update()
            ob = bpy.data.objects.new(f"B_{mat}", me)
            ob.data.materials.append(MATS[mat])
            SCENE.collection.objects.link(ob)
            if bevel and mat not in ("interieur",):
                md = ob.modifiers.new("bevel", "BEVEL")
                md.width = bevel
                md.segments = 1
                md.limit_method = "ANGLE"
                md.angle_limit = math.radians(40)
        self.parts = {}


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

    def box(self, mat, u, d, z, su, sd, sz, tilt=0.0):
        R = self.M
        if tilt:
            R = R @ Matrix.Rotation(tilt if not self.flip else -tilt, 3, "X")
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


def plank_wall(wall, u0, u1, z0, z1, mat, openings=(), plank=0.17, gap=0.007, thick=0.03, jitter=0.006,
               horizontal=False):
    """Mur de planches verticales (ou horizontales) en évitant les ouvertures (u0,u1,z0,z1)."""
    if not horizontal:
        u = u0
        while u < u1 - 0.01:
            w = min(plank * random.uniform(0.85, 1.2), u1 - u)
            holes = [(o[2], o[3]) for o in openings if o[0] < u + w - 0.005 and o[1] > u + 0.005]
            for a, b in _subtract(z0, z1, holes):
                d = thick / 2 + random.uniform(-jitter, jitter)
                wall.box(mat, u + w / 2, d, (a + b) / 2, w - gap, thick, b - a)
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
    elif kind in ("shutter", "door"):
        n = 2 if w > 0.7 else 1
        for i in range(n):
            a = u0 + i * w / n
            b = a + w / n
            pu = a
            while pu < b - 0.01:
                pw = min(0.11, b - pu)
                wall.box(mat, pu + pw / 2, din + random.uniform(-0.004, 0.004), zc, pw - 0.006, 0.03, h - 0.01)
                pu += pw
            for zz in (z0 + 0.25, z1 - 0.25) + ((zc,) if kind == "door" else ()):
                wall.box(mat, (a + b) / 2, din - 0.025, zz, b - a - 0.03, 0.025, 0.08)
            if kind == "door":
                wall.box("bois_sombre", (a + b) / 2, din - 0.03, (zc + z1 - 0.25) / 2, (b - a) * 0.55, 0.02, (z1 - zc) * 0.55)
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
        wall.box("interieur", uc, din + 0.1, zc, w, 0.02, h)
        wall.box(frame, uc, din, zc, 0.05, 0.04, h)
        wall.box(frame, uc, din, zc + h * 0.1, w, 0.04, 0.05)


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
            q = p0 + d * (i * L / n)
            lean = random.uniform(-0.02, 0.02)
            B.box(mat, (q.x, q.y, (z0 + 0.11 + zt - 0.15) / 2), (bal, bal, zt - 0.26 - z0),
                  Matrix.Rotation(lean, 3, "Y" if along_x else "X"))
    n = max(1, round(L / post_every))
    for i in range(n + 1):
        q = p0 + d * (i * L / n)
        B.box(mat, (q.x, q.y, z0 + height / 2 + 0.05), (0.09, 0.09, height + 0.1))


def post(x, y, z0, z1, mat="bois_brun", s=0.13):
    B.box(mat, (x, y, (z0 + z1) / 2), (s, s, z1 - z0),
          Matrix.Rotation(random.uniform(-0.01, 0.01), 3, "X"))


def brace(p_post, p_beam, mat="bois_brun", s=0.08):
    a, b = Vector(p_post), Vector(p_beam)
    c = (a + b) / 2
    v = b - a
    R = v.to_track_quat("Z", "Y").to_matrix()
    B.box(mat, c, (s, s * 0.8, v.length), R)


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
def corrugated(name, p00, p10, p01, p11, mat, pitch=0.076, amp=0.014, seg=6, lift=0.0, sag=0.0):
    p00, p10, p01, p11 = map(Vector, (p00, p10, p01, p11))
    Lu = max((p10 - p00).length, (p11 - p01).length)
    Lv = max((p01 - p00).length, (p11 - p10).length)
    nu = max(2, int(Lu / pitch) * seg)
    nv = max(2, int(Lv / 0.4))
    nrm = (p10 - p00).cross(p01 - p00)
    if nrm.length < 1e-6:
        nrm = (p11 - p10).cross(p01 - p10)
    nrm.normalize()
    if nrm.z < 0:
        nrm = -nrm
    verts, faces = [], []
    waves = Lu / pitch
    for j in range(nv + 1):
        v = j / nv
        for i in range(nu + 1):
            u = i / nu
            p = (p00 * (1 - u) + p10 * u) * (1 - v) + (p01 * (1 - u) + p11 * u) * v
            off = amp * math.sin(2 * math.pi * u * waves) + lift - sag * math.sin(math.pi * v) * math.sin(math.pi * u)
            verts.append(p + nrm * off)
    for j in range(nv):
        for i in range(nu):
            a = j * (nu + 1) + i
            faces.append((a, a + 1, a + nu + 2, a + nu + 1))
    ob = mesh_object(name, verts, faces, mat, smooth=True)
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


def cloth(name, x0, x1, y, z_top, drop, mat, axis="x", folds=0.04, sag=0.08, nu=40, nv=10):
    """Toile suspendue (store, banderole, linge)."""
    verts, faces = [], []
    ph = random.uniform(0, 6)
    for j in range(nv + 1):
        v = j / nv
        for i in range(nu + 1):
            u = i / nu
            along = x0 + (x1 - x0) * u
            z = z_top - drop * v - sag * math.sin(math.pi * u) * (0.3 + v) * 0.6
            z += 0.03 * math.sin(u * 23 + ph) * v
            off = folds * math.sin(u * (x1 - x0) * 9 + ph) * (0.3 + 0.7 * v) + 0.06 * v * v
            if axis == "x":
                verts.append((along, y - off, z))
            else:
                verts.append((y + off, along, z))
    for j in range(nv):
        for i in range(nu):
            a = j * (nu + 1) + i
            faces.append((a, a + 1, a + nu + 2, a + nu + 1))
    return mesh_object(name, verts, faces, mat, smooth=True)


# ----------------------------------------------------------------------------
# LE BÂTIMENT
# ----------------------------------------------------------------------------
X0, XL, XM, X1 = 0.0, 6.6, 12.1, 19.7   # limites des 3 corps : gauche (jaune), milieu (bleu), droite (terrasse)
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
                 (2.99, 3.46, 0.8, 2.6, "door", "turquoise"),
                 (3.52, 3.90, 0.95, 2.6, "louvre", "bois_sombre"),
                 (4.44, 4.94, 0.95, 2.6, "bars", "bois_sombre"),
                 (4.98, 5.40, 0.8, 2.6, "door", "turquoise"),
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
    plank_wall(wl, 0.0, XL, Z1, Z2L - 0.2, "jaune", [win], plank=0.36, jitter=0.01)
    opening(wl, *win, "louvre", mat="bleu_poteau", frame="bois_sombre")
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
    wins = [(7.4, 8.6, "shutter"), (9.3, 11.0, "louvre"), (11.85, 13.2, "shutter"), (13.7, 14.4, "louvre"),
            (14.7, 15.3, "bars"), (15.6, 16.25, "shutter"), (16.35, 17.3, "louvre"), (17.55, 18.25, "shutter"),
            (18.7, 19.4, "bars")]
    plank_wall(wf, XL, X1, Z1 + 0.03, Z2 - 0.25, "bois_brun", [(a, b, zw0, zw1) for a, b, _ in wins], plank=0.19)
    for a, b, k in wins:
        opening(wf, a, b, zw0, zw1, k, mat="bois_sombre" if k != "louvre" else "bois_brun", frame="bleu_poteau")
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
    wins = [(0.4, 1.0, "bars"), (1.25, 2.05, "window"), (3.0, 4.0, "window"), (4.35, 4.95, "bars"), (5.3, 6.2, "window")]
    plank_wall(wl, -0.1, XL, Z2L, 7.6, "bois_brun", [(a, b, 6.7, 7.42) for a, b, _ in wins], plank=0.2)
    for a, b, k in wins:
        opening(wl, a, b, 6.7, 7.42, k, mat="bois_sombre", frame="bleu_poteau")
    pipe(-0.1, -1.0, Z2L - 0.2, 7.55, 0.035, "bois_sombre")

    # --- milieu : bloc bleu ---
    B.aabb("bois_brun", XL, X1 + 0.05, -1.62, 0.05, Z2 - 0.05, Z2)
    x = XL
    while x < X1 + 0.05:
        B.aabb("bois_brun", x, min(x + 0.18, X1 + 0.05) - 0.006, -1.62, 0.0, Z2, Z2 + 0.03)
        x += 0.18
    wm = Wall((0, 0, 0), "x")
    wins = [(7.47, 8.4, 6.95, 8.1, "shutter"), (9.07, 10.0, 7.0, 7.95, "louvre"), (10.6, 11.5, 7.0, 7.95, "louvre")]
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
        B.aabb("bois_gris", XM, xr, y, min(y + 0.2, D) - 0.008, Z2, Z2 + 0.035)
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
    """Murs arrière / gauche et volumes intérieurs sombres (rien ne doit être transparent)."""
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
    B.box("tole_vieille", ((xridge + xrr) / 2, yr, rz + 0.04), (xrr - xridge, 0.35, 0.05))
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
    B.box("tole_rouille", ((x0m + x1m) / 2, yr2, rz2 + 0.04), (x1m - x0m, 0.3, 0.05))
    B.aabb("bois_sombre", x0m, x1m, yf2 - 0.02, yf2 + 0.05, ez2 - 0.18, ez2 - 0.02)
    # bandeau de rive sur le pignon
    for sgn, y0 in ((1, yf2), (-1, yb2)):
        brace((x1m - 0.02, y0, ez2), (x1m - 0.02, yr2, rz2), "bois_sombre", 0.08)


def build_props():
    # sacs et jarres à gauche
    for i, (x, y) in enumerate([(-0.75, -1.3), (-0.4, -1.75), (-0.85, -0.6), (-1.15, -1.1)]):
        sack(f"sac_{i}", x, y, 0.14, 0.33)
    for i, (x, y, z, s) in enumerate([(-0.2, -0.55, 0.14, 1.0), (0.25, -0.5, 0.14, 0.95), (-0.05, -1.05, 0.14, 1.05),
                                       (0.05, -0.7, 0.68, 0.9), (0.35, -1.0, 0.14, 0.9)]):
        jar(f"jarre_{i}", x, y, z, s)
    # bac à ordures vert
    bx, by = 20.4, 0.7
    B.aabb("vert_bac", bx - 0.5, bx + 0.5, by - 0.62, by + 0.62, 0.3, 1.25)
    B.aabb("vert_bac", bx - 0.55, bx + 0.55, by - 0.67, by + 0.67, 1.25, 1.32)
    for dx in (-0.4, 0.4):
        for dy in (-0.5, 0.5):
            B.aabb("bois_sombre", bx + dx - 0.05, bx + dx + 0.05, by + dy - 0.05, by + dy + 0.05, 0.12, 0.3)
    # deuxième bac en façade
    B.aabb("vert_bac", 19.35, 20.2, -1.0, -0.3, 0.14, 1.05)
    B.aabb("vert_bac", 19.32, 20.23, -1.03, -0.27, 1.05, 1.1)


def build_awnings():
    # stores en toile sous la galerie du 2e
    for x0, x1 in ((7.5, 9.4), (10.3, 13.4), (15.55, 17.4)):
        cloth(f"store_{x0}", x0, x1, -1.58, Z2 - 0.32, 0.62, "toile_beige", folds=0.05, sag=0.07)
    # banderoles sous la galerie du 1er
    for x0, x1, m in ((6.62, 9.4, "toile_blanche"), (10.25, 13.4, "toile_beige"), (14.6, 17.6, "toile_beige")):
        cloth(f"banderole_{x0}", x0, x1, -1.7, Z1 - 0.3, 0.42, m, folds=0.02, sag=0.04)
    # toile au 2e étage gauche
    cloth("store_g", 1.2, 2.9, -1.5, 7.55, 0.4, "toile_beige", folds=0.03, sag=0.05)


TREES = []


def build_trees():
    """Arbres simples en arrière-plan (vue 3/4 et vue de dessus)."""
    for i, (x, y, s) in enumerate([(-4.5, 10, 3.6), (-7, 5, 3.0), (25, 11, 3.8), (26, 6, 3.2), (-2, 15, 4.0), (21, 16, 4.2), (10, 17, 4.5)]):
        lathe(f"tronc_{i}", [(0.25, 0), (0.18, s * 1.2)], "bois_sombre", (x, y, 0), segs=10)
        for k in range(14):
            r = s * random.uniform(0.22, 0.38)
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=r,
                                                  location=(x + random.gauss(0, 0.45) * s * 0.5,
                                                            y + random.gauss(0, 0.45) * s * 0.5,
                                                            s * 1.35 + random.gauss(0, 0.3) * s * 0.5))
            ob = bpy.context.active_object
            md = ob.modifiers.new("d", "DISPLACE")
            tx = bpy.data.textures.new(f"arb_{i}_{k}", "CLOUDS")
            tx.noise_scale = 0.12
            md.texture = tx
            md.strength = 0.45
            for p in ob.data.polygons:
                p.use_smooth = True
            ob.data.materials.append(MATS["feuillage"])
            TREES.append(ob)
        TREES.append(bpy.data.objects[f"tronc_{i}"])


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
    bg_light.inputs["Strength"].default_value = 0.16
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

    sun = bpy.data.lights.new("soleil", "SUN")
    sun.energy = 6.0
    sun.angle = math.radians(1.2)
    sun.color = (1.0, 0.9, 0.78)
    ob = bpy.data.objects.new("soleil", sun)
    SCENE.collection.objects.link(ob)
    direction = Vector((0.55, -0.72, 0.62)).normalized()   # soleil devant, à droite, mi-hauteur
    ob.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()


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
}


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
    cy.diffuse_bounces = 3
    cy.glossy_bounces = 2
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
        vs.look = "AgX - Medium High Contrast"
    except Exception:
        try:
            vs.view_transform = "Filmic"
            vs.look = "Medium High Contrast"
        except Exception:
            pass
    vs.exposure = 0.25
    SCENE.render.image_settings.file_format = "PNG"
    SCENE.render.film_transparent = False


def build_all():
    build_materials()
    build_ground_and_street()
    build_ground_floor()
    build_floor1()
    build_floor2()
    build_right_block()
    build_closure()
    build_props()
    B.finish()
    build_roofs()
    B.finish()
    build_awnings()
    build_trees()
    setup_world()
    for name, (loc, tgt, lens, ortho, ratio, shift) in VIEWS.items():
        add_camera("cam_" + name, loc, tgt, lens, ortho, shift)


def render(view, samples, res, outdir):
    setup_render(samples)
    os.makedirs(outdir, exist_ok=True)
    names = list(VIEWS) if view == "all" else [view]
    for name in names:
        ratio = VIEWS[name][4]
        SCENE.camera = bpy.data.objects["cam_" + name]
        for ob in TREES:
            ob.hide_render = name in ("front", "side")
        SCENE.render.resolution_x = res
        SCENE.render.resolution_y = int(res / ratio)
        SCENE.render.resolution_percentage = 100
        SCENE.render.filepath = os.path.join(outdir, f"{name}{ARGS.suffix}.png")
        bpy.ops.render.render(write_still=True)
        print("RENDU", SCENE.render.filepath)


if __name__ == "__main__":
    build_all()
    if ARGS.blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(ARGS.blend))
        print("BLEND", ARGS.blend)
    if ARGS.view != "none":
        render(ARGS.view, ARGS.samples, ARGS.res, ARGS.out)
