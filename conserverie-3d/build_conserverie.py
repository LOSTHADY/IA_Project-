"""
Ancienne conserverie sur pilotis au bord de l'eau : modélisation fidèle aux photos de référence
(vue 3/4, vue de dessus, vue de face, vue de face rapprochée) et aux planches de détail.

    python assets.py                                   # modèles, textures, ciel (Poly Haven, CC0)
    python build_conserverie.py --view all --samples 32 --res 0      (0 : taille des photos de référence)
    blender -b --python build_conserverie.py -- --view face --gpu --samples 512 --res 3548

Vues : vue_3_4, dessus, face, face_rapprochee (ou all). Option --blend pour enregistrer la scène.

Réutilise les outils du projet batiment-3d (planches, tôles, garde-corps, matériaux).
Repère : x le long du rivage (0 = milieu de l'usine, vers la droite des images), y vers la terre
(0 = bord avant du quai), z hauteur (0 = niveau de l'eau). Échelle mesurée sur les vues : ~13,2 px/m.
"""
import os
import sys
import math
import copy
import random

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "..", "batiment-3d", "build_batiment.py")
_g = globals()
_name, _file = _g.get("__name__"), _g.get("__file__")
_g["__name__"], _g["__file__"] = "lib3d", LIB
exec(compile(open(LIB, encoding="utf-8").read(), LIB, "exec"), _g)          # outils communs
_g["__name__"], _g["__file__"] = _name, os.path.join(HERE, "build_conserverie.py")
exec(compile(open(os.path.join(HERE, "assets.py"), encoding="utf-8").read(), "assets.py", "exec"), _g)
ASSET_DIR = os.path.join(HERE, "assets")
from mathutils import Quaternion  # noqa: E402  (disponible après import de bpy)
if "--out" not in sys.argv:
    ARGS.out = os.path.join(HERE, "renders")
random.seed(11)

ZD = 7.5            # dessus du quai (m au-dessus de l'eau)
EAVE, RIDGE = 7.0, 11.4      # gouttière / faîtage des halles (au-dessus du quai)
Y0, Y1 = 5.1, 20.0           # façade avant / arrière des halles
XA0, XA1 = -35.1, -7.6       # halle A
XC0, XC1 = -7.6, 1.1         # partie effondrée (murs bas)
COLLAPSE_X0 = -7.6           # fin de la halle A ; la partie C (jusqu'à la halle B) a ses murs et son toit
TROU = (-6.0, -1.6)          # trou dans le toit de la partie C (x) : pan sud ouvert, pan nord ouvert en haut
ROOF_A_MATS = []
XB0, XB1 = 1.1, 28.2         # halle B
XR0, XR1 = 28.2, 37.7        # bâtiment de droite (pignon sur l'eau)
XQ0, XQ1 = -40.5, 40.5       # quai
YR1 = 17.0                   # arrière du bâtiment de droite
PX0, PX1, PY0, PY1 = -41.5, -15.9, 27.1, 34.4   # pension (recalée sur la vue de dessus)
YG0, YG = 24.8, 24.9         # galeries de la pension (bord, garde-corps)
# Pension : plancher 1,3 m au-dessus du quai et murs de 5,2 m. Sur la vue de face rapprochée (la mieux calée), seul
# le haut d'une souche dépasse du faîtage de la halle A : la pension est donc plus basse que la première estimation
# (plancher à +3,5 m, murs de 6 m). P_K est l'échelle verticale appliquée aux textures peintes sur ces mesures-là.
P_ZB = ZD + 1.3
P_K = 0.8675
P_CHEMINEES = (-40.2, -33.0, -27.0, -21.2)      # 4 souches (vue de dessus)
# Plan de jeu (2.5D, coupe A) : un seul plan, l'axe des halles, sous le faîtage. Les véhicules arrivent par le pont
# sur chevalets à l'ouest, traversent A, C, B et la chaufferie au niveau du quai, et ressortent par la cale de halage
# à l'est. Les échelles sont toutes de profil (contre des parois perpendiculaires à la caméra).
PLAN_Y = (Y0 + Y1) / 2                     # 12,55 m
VOIE = (PLAN_Y - 1.9, PLAN_Y + 1.9)        # bande gardée libre au ras des planchers (véhicules)
LARG_VOIE = 4.4                            # largeur du pont et de la cale
Z_PASS = 4.0                               # passerelle sous le quai (au-dessus de l'eau)
PONT_X0 = XQ0 - 15.5                       # culée du pont sur chevalets
PENTE_CALE = 0.15
CALE_X1 = XQ1 + (ZD - 1.0) / PENTE_CALE    # pied de la cale, sur le banc de sable (+1 m)
TRAPPES = ((-38.95, -38.05), (38.85, 39.75))     # trappes de visite du quai (x), centrées sur le plan de jeu


def smooth(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def H(x, y):
    """Relief : vase sous le quai, eau plus profonde à l'est et au large, pente boisée au nord,
    promontoires rocheux à gauche et à droite."""
    z = 0.45 + 0.06 * max(y, 0.0) + 0.012 * min(y, 0.0)
    z -= 0.055 * min(45.0, max(0.0, x + 5)) * (1 - smooth(12, 35, y)) * (1 - smooth(44, 56, x))
    z -= smooth(-1, -25, y) * 3.2 * smooth(-28, -2, x)                 # eau plus profonde devant la moitié droite
    z -= smooth(-12, -50, y) * 0.5 * (1 - smooth(-28, -2, x))          # haut-fond à gauche (vase et algues)
    z -= smooth(-45, -90, y) * 3.0
    z += (smooth(24, 50, y) * 6 + smooth(50, 200, y) * 9) * (1 - smooth(62, 76, x))
    z -= smooth(66, 80, x) * smooth(5, 20, y) * (0.06 * y + 2.5)
    z -= smooth(58, 74, x) * 3.0
    z += smooth(-42, -62, x) * smooth(-30, -8, y) * (4.5 + 0.08 * max(0.0, y + 20))
    z += smooth(44, 52, x) * (1 - smooth(60, 70, x)) * smooth(-26, -12, y) * (1 - smooth(6, 16, y)) * 4.0
    z += smooth(68, 86, x) * smooth(-8, 2, y) * (1 - smooth(22, 34, y)) * 4.6     # banc de sable au pied de la cale
    z += 0.25 * math.sin(x * 0.31 + y * 0.17) * math.sin(y * 0.23 - x * 0.11)
    z += (0.45 - 0.22 * smooth(-4, -14, y)) * math.sin(x * 0.083 + 1.7 * math.sin(y * 0.05)) * math.sin(y * 0.07 + x * 0.031) * (1 - smooth(3, 8, z))
    return z


# ----------------------------------------------------------------------------
# Matériaux propres au lieu
# ----------------------------------------------------------------------------
def racine():
    """Objet vide parent de toute la scène : on le déplace, le tourne ou le met à l'échelle pour placer la
    conserverie dans une autre carte ; les matériaux lisent leurs coordonnées dans son repère."""
    ob = bpy.data.objects.get("CONSERVERIE")
    if ob is None:
        ob = bpy.data.objects.new("CONSERVERIE", None)
        ob.empty_display_type = "ARROWS"
        ob.empty_display_size = 10.0
        SCENE.collection.objects.link(ob)
    return ob


def pos_ref(t):
    """Position dans le repère de la conserverie (et non du monde)."""
    tc = t.n("ShaderNodeTexCoord")
    tc.object = racine()
    return tc.outputs["Object"]


def normal_ref(t):
    """Normale dans le repère de la conserverie."""
    g = t.n("ShaderNodeNewGeometry")
    vt = t.n("ShaderNodeVectorTransform", vector_type="NORMAL", convert_from="WORLD", convert_to="OBJECT")
    t.link(g.outputs["Normal"], vt.inputs[0])
    return vt.outputs[0]


def haze(t, c, near=140.0, far=900.0, amount=0.6, col="a3adb0"):
    """Brume atmosphérique selon la distance au site (et non à la caméra : la vue de dessus reste nette)."""
    g = t.n("ShaderNodeNewGeometry")
    vm = t.n("ShaderNodeVectorMath", operation="MULTIPLY")
    t.link(pos_ref(t), vm.inputs[0])
    vm.inputs[1].default_value = (1.0, 1.0, 0.0)
    vd = t.n("ShaderNodeVectorMath", operation="DISTANCE")
    t.link(vm.outputs[0], vd.inputs[0])
    vd.inputs[1].default_value = (5.0, 10.0, 0.0)
    f = t.maprange(vd.outputs["Value"], near, far, 0.0, amount)
    return t.mix(f, c, srgb(col))


def mat_moss_wood(name, base, dark, light, moss=0.45, rough=0.9):
    """Bois gris délavé du quai, mousse verte sur le dessus et dans les joints."""
    m, t = new_mat(name)
    REF[name] = base
    c, grain = wood_color(t, srgb(base), srgb(dark), srgb(light))
    g = t.n("ShaderNodeNewGeometry")
    up = t.maprange(t.sep(g.outputs["Normal"]).outputs[2], 0.5, 0.95, 0.0, 1.0)
    mn = t.noise(3.0, 8.0, 0.62, t.coord())
    mm = t.math("MULTIPLY", t.maprange(mn, 0.48, 0.62, 0.0, moss), t.math("ADD", up, 0.3))
    mcol = t.ramp(t.noise(12.0, 4.0, 0.5, t.coord()), [(0.3, srgb("4f5a22")), (0.7, srgb("8f9440"))])
    c = t.mix(t.math("MINIMUM", mm, 1.0), c, mcol)
    c = weather(t, c, ao_dist=0.6, ground=0.0001, strength=0.6, dust=0.0, edges=0.3, edge_col="a39c8e", streaks=0.2)
    c = haze(t, c)
    fine = t.noise(40.0, 6.0, 0.7, t.coord((3, 3, 0.4)))
    h = t.math("ADD", t.math("MULTIPLY", grain, 0.6), t.math("MULTIPLY", fine, 0.4))
    t.out(t.o(t.bsdf(c, rough, normal=t.bump(h, 0.5, 0.004), spec=0.3)))
    return m


def mat_pile(name):
    """Pieux et charpente du quai (planche de détail) : bois gris délavé fendu, mousse jaune-vert en
    plaques à mi-hauteur, bande sombre détrempée et croûte de balanes claires au pied."""
    m, t = new_mat(name)
    REF[name] = "6e675c"
    g = t.n("ShaderNodeNewGeometry")
    z = t.sep(pos_ref(t)).outputs[2]
    c, grain = wood_color(t, srgb("7a7366"), srgb("3a352e"), srgb("a49c8c"))
    split = t.noise(3.0, 8.0, 0.7, t.coord((14, 14, 0.4)))                   # fentes verticales
    c = t.mix(t.maprange(split, 0.62, 0.7, 0.0, 0.7), c, srgb("2a2620"))
    # mousse jaune-vert en plaques
    mn = t.maprange(t.noise(1.6, 8.0, 0.66, t.coord((2, 2, 0.7))), 0.43, 0.56, 0.0, 1.0)
    mzone = t.maprange(z, 6.8, 3.4, 0.3, 1.0)
    mcol = t.ramp(t.noise(14.0, 4.0, 0.6, t.coord()), [(0.3, srgb("5a5c1a")), (0.6, srgb("8e8c26")), (0.85, srgb("b4ae40"))])
    c = t.mix(t.math("MULTIPLY", mn, mzone), c, mcol)
    # bande détrempée et balanes
    wet = t.maprange(z, 3.8, 2.0, 0.0, 1.0)
    c = t.mix(t.math("MULTIPLY", wet, 0.75), c, srgb("1e1a14"))
    vo = t.n("ShaderNodeTexVoronoi")
    vo.inputs["Scale"].default_value = 22.0
    t.link(t.coord(), vo.inputs["Vector"])
    barn = t.maprange(vo.outputs["Distance"], 0.05, 0.32, 1.0, 0.0)
    bzone = t.math("MULTIPLY", t.maprange(z, 2.4, 1.0, 0.0, 1.0),
                   t.maprange(t.noise(3.0, 6.0, 0.6, t.coord((2, 2, 0.6))), 0.35, 0.55, 0.3, 1.0))
    bm = t.math("MULTIPLY", barn, bzone)
    bcol = t.ramp(t.noise(30.0, 3.0, 0.5, t.coord()), [(0.3, srgb("8e8672")), (0.7, srgb("d2cab2"))])
    c = t.mix(t.maprange(bm, 0.15, 0.45, 0.0, 1.0), c, bcol)
    c = weather(t, c, ao_dist=0.5, ground=0.0001, strength=0.5, dust=0.0, edges=0.25, edge_col="aaa292", streaks=0.25)
    c = haze(t, c)
    r = t.maprange(z, 0.5, 3.0, 0.45, 0.88)
    h = t.math("ADD", t.math("MULTIPLY", grain, 0.4), t.math("MULTIPLY", t.math("SUBTRACT", 1.0, split), 0.3))
    h = t.math("ADD", h, t.math("MULTIPLY", bm, 2.5))
    h = t.math("ADD", h, t.math("MULTIPLY", t.math("MULTIPLY", mn, mzone), 0.4))
    t.out(t.o(t.bsdf(c, r, normal=t.bump(h, 0.6, 0.012), spec=0.35)))
    return m


def mat_barnacles(name):
    m, t = new_mat(name)
    REF[name] = "b8b0a0"
    n = t.noise(40.0, 4.0, 0.6, t.coord())
    c = t.ramp(n, [(0.3, srgb("6e685c")), (0.6, srgb("b4ac98")), (0.85, srgb("d8d0bc"))])
    g = t.n("ShaderNodeNewGeometry")
    z = t.sep(pos_ref(t)).outputs[2]
    c = t.mix(t.maprange(z, 0.3, -0.6, 0.0, 0.6), c, srgb("2e2a22"))
    c = t.mix(t.maprange(t.noise(3.0, 4.0, 0.6, t.coord()), 0.55, 0.7, 0.0, 0.5), c, srgb("5a6a2a"))
    c = haze(t, c)
    t.out(t.o(t.bsdf(c, 0.85, normal=t.bump(n, 0.6, 0.004), spec=0.3)))
    return m


def mat_red_boards(name, paint="983428", fade="b4604e"):
    """Bardage rouge très écaillé (planches de détail) : la peinture part en longues bandes verticales
    qui laissent voir le bois gris, mousse au pied des murs."""
    m, t = new_mat(name)
    REF[name] = paint
    wood, grain = wood_color(t, srgb("8a8478"), srgb("4a453c"), srgb("aca596"))
    pcol = t.mix(t.maprange(t.noise(0.7, 4.0, 0.55, t.coord()), 0.3, 0.75, 0.0, 0.55), srgb(paint), srgb(fade))
    pcol = t.mix(t.maprange(t.island(), 0.0, 1.0, 0.0, 0.35), pcol, srgb("8a3a30"))
    pn = t.noise(5.0, 12.0, 0.68, t.coord((5.0, 5.0, 0.35)))                  # écailles allongées verticalement
    big = t.noise(1.0, 3.0, 0.5, t.coord((1, 1, 0.5)))
    pm = t.math("ADD", pn, t.math("MULTIPLY", t.math("SUBTRACT", big, 0.5), 0.5))
    peel = 0.47
    m1 = t.maprange(pm, peel - 0.05, peel - 0.02, 0.0, 1.0)
    m2 = t.maprange(pm, peel, peel + 0.025, 0.0, 1.0)
    under = t.mix(0.5, srgb("b8b0a0"), wood)
    c = t.mix(m1, wood, under)
    c = t.mix(m2, c, pcol)
    band = t.math("MULTIPLY", t.math("MULTIPLY", m2, t.math("SUBTRACT", 1.0, m2)), 4.0)
    c = t.mix(t.math("MULTIPLY", band, 0.6), c, srgb("2a1c14"))
    st = t.noise(1.2, 9.0, 0.62, t.coord((1, 1, 0.3)))
    c = t.mix(t.maprange(st, 0.58, 0.72, 0.0, 0.45), c, srgb("5a3a2a"))
    g = t.n("ShaderNodeNewGeometry")
    z = t.sep(pos_ref(t)).outputs[2]
    moss = t.math("MULTIPLY", t.maprange(z, ZD + 0.9, ZD + 0.1, 0.0, 1.0),
                  t.maprange(t.noise(3.0, 6.0, 0.6, t.coord()), 0.4, 0.6, 0.2, 1.0))
    c = t.mix(moss, c, srgb("6a6a28"))
    c = weather(t, c, strength=0.6, dust=0.25, edges=0.35, edge_col="a8a090", streaks=0.35)
    c = haze(t, c)
    fine = t.noise(30.0, 6.0, 0.7, t.coord((4, 4, 0.5)))
    h = t.math("ADD", t.math("MULTIPLY", m2, 0.6), t.math("MULTIPLY", m1, 0.3))
    h = t.math("ADD", h, t.math("MULTIPLY", grain, 0.3))
    h = t.math("ADD", h, t.math("MULTIPLY", fine, 0.2))
    r = t.maprange(m2, 0.0, 1.0, 0.92, 0.82)
    t.out(t.o(t.bsdf(c, r, normal=t.bump(h, 0.55, 0.003), spec=0.3)))
    return m


def mat_bricks(name, cyl=False):
    m, t = new_mat(name)
    REF[name] = "8a4a36"
    b = t.n("ShaderNodeTexBrick")
    sp = t.sep(t.coord() if cyl else t.coord((1, 1, 1)))
    ang = t.math("ARCTAN2", sp.outputs[1], sp.outputs[0])
    cxyz = t.n("ShaderNodeCombineXYZ")
    t.link(t.math("MULTIPLY", ang, 1.25), cxyz.inputs[0])
    t.link(sp.outputs[2], cxyz.inputs[1])
    t.link(cxyz.outputs[0] if cyl else t.coord(), b.inputs["Vector"])
    b.inputs["Scale"].default_value = 1.0
    b.inputs["Brick Width"].default_value = 0.24
    b.inputs["Row Height"].default_value = 0.075
    b.inputs["Mortar Size"].default_value = 0.008
    b.inputs["Color1"].default_value = srgb("8f4a36")
    b.inputs["Color2"].default_value = srgb("6e3628")
    b.inputs["Mortar"].default_value = srgb("8a8274")
    c = b.outputs["Color"]
    soot = t.sep(t.coord()).outputs[2]
    c = t.mix(t.maprange(soot, 26.0, 32.0, 0.0, 0.7), c, srgb("2a2420"))
    c = t.mix(t.maprange(t.noise(1.5, 6.0, 0.6, t.coord()), 0.5, 0.7, 0.0, 0.4), c, srgb("a8a290"))   # efflorescences
    spots = t.maprange(t.noise(4.0, 6.0, 0.7, t.coord()), 0.6, 0.66, 0.0, 0.8)                         # briques sombres
    c = t.mix(spots, c, srgb("2e221c"))
    c = weather(t, c, ao_dist=0.5, ground=0.0001, strength=0.5, dust=0.0, edges=0.2, streaks=0.35)
    c = haze(t, c)
    h = t.math("SUBTRACT", 1.0, b.outputs["Fac"])
    t.out(t.o(t.bsdf(c, 0.9, normal=t.bump(h, 0.5, 0.01), spec=0.3)))
    return m


def mat_water(name):
    """Eau du bras de mer : surface réfléchissante à petites rides, eau verdâtre absorbante."""
    m, t = new_mat(name)
    REF[name] = "28322c"
    n1 = t.noise(0.9, 4.0, 0.55, t.coord((1, 2.5, 1)))
    n2 = t.noise(5.0, 3.0, 0.5, t.coord((1, 3, 1)))
    h = t.math("ADD", t.math("MULTIPLY", n1, 0.6), t.math("MULTIPLY", n2, 0.4))
    p = t.bsdf(srgb("d6e4d8"), 0.03, normal=t.bump(h, 0.035, 0.05), spec=0.5)
    p.inputs["IOR"].default_value = 1.333
    if "Transmission Weight" in p.inputs:
        p.inputs["Transmission Weight"].default_value = 1.0
    lp = t.n("ShaderNodeLightPath")
    tp = t.n("ShaderNodeBsdfTransparent")
    tp.inputs["Color"].default_value = srgb("d0dcd2")
    mx = t.n("ShaderNodeMixShader")
    t.link(lp.outputs["Is Shadow Ray"], mx.inputs[0])
    t.link(t.o(p), mx.inputs[1])
    t.link(tp.outputs[0], mx.inputs[2])
    t.out(mx.outputs[0])
    out = [n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial"][0]
    va = m.node_tree.nodes.new("ShaderNodeVolumeAbsorption")
    va.inputs["Color"].default_value = srgb("9cb4a2")
    va.inputs["Density"].default_value = 0.2
    vs = m.node_tree.nodes.new("ShaderNodeVolumeScatter")
    vs.inputs["Color"].default_value = srgb("6a8a64")
    vs.inputs["Density"].default_value = 0.018
    ad = m.node_tree.nodes.new("ShaderNodeAddShader")
    m.node_tree.links.new(va.outputs[0], ad.inputs[0])
    m.node_tree.links.new(vs.outputs[0], ad.inputs[1])
    va = ad
    m.node_tree.links.new(va.outputs[0], out.inputs["Volume"])
    return m


def img_tex(t, folder, mapname, vec, noncolor=False):
    path = os.path.join(ASSET_DIR, "textures", folder, mapname + ".jpg")
    n = t.n("ShaderNodeTexImage")
    n.image = bpy.data.images.load(path, check_existing=True)
    if noncolor:
        n.image.colorspace_settings.name = "Non-Color"
    t.link(vec, n.inputs["Vector"])
    return n


def tile(t, size, rot=0.0, off=(0.0, 0.0)):
    tc = t.n("ShaderNodeTexCoord")
    mp = t.n("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / size, 1 / size, 1 / size)
    mp.inputs["Rotation"].default_value = (0, 0, rot)
    mp.inputs["Location"].default_value = (off[0], off[1], 0)
    t.link(tc.outputs["Object"], mp.inputs["Vector"])
    return t.o(mp)


def mat_terrain(name):
    """Estran à partir de photos scannées (vase caillouteuse, gravier) projetées à plat, à deux échelles
    pour casser la répétition ; plaques de fucus, flaques luisantes ; sous-bois au-dessus des hautes eaux."""
    m, t = new_mat(name)
    REF[name] = "5a5244"
    have = os.path.isdir(os.path.join(ASSET_DIR, "textures", "vase"))
    z = t.sep(t.coord()).outputs[2]
    big = t.noise(0.07, 6.0, 0.6, t.coord())
    med = t.noise(0.35, 6.0, 0.6, t.coord())
    if have:
        v1 = img_tex(t, "vase", "diff", tile(t, 3.3, 0.4))
        v2 = img_tex(t, "vase", "diff", tile(t, 7.9, 1.9, (0.3, 0.7)))
        g1 = img_tex(t, "estran", "diff", tile(t, 2.6, 1.1, (0.5, 0.2)))
        mud = t.mix(t.maprange(med, 0.4, 0.6, 0.0, 1.0), t.o(v1, "Color"), t.o(v2, "Color"))
        mud = t.mix(t.maprange(big, 0.5, 0.62, 0.0, 0.8), mud, t.o(g1, "Color"))
        h1 = img_tex(t, "vase", "disp", tile(t, 3.3, 0.4), True)
        htex = t.o(h1, "Color")
        f1 = img_tex(t, "sol_foret", "diff", tile(t, 3.0, 0.7))
        floor = t.mix(0.45, t.o(f1, "Color"), srgb("3a4222"), "MULTIPLY")
    else:
        mud = t.ramp(t.noise(0.6, 8.0, 0.6, t.coord()), [(0.25, srgb("3a3428")), (0.6, srgb("5e5444")), (0.9, srgb("7a6e5a"))])
        htex = t.noise(30.0, 6.0, 0.6, t.coord())
        floor = srgb("3a3a22")
    # contraste à l'échelle du mètre : vase sombre détrempée / limon plus clair
    n1 = t.noise(0.28, 8.0, 0.62, t.coord())
    n2 = t.noise(1.3, 6.0, 0.6, t.coord())
    tone = t.math("ADD", t.math("MULTIPLY", n1, 0.65), t.math("MULTIPLY", n2, 0.35))
    silt = t.ramp(tone, [(0.38, srgb("262219")), (0.5, srgb("4a4234")), (0.62, srgb("6e6450"))])
    mud = t.mix(0.55, silt, mud, "OVERLAY")
    # pierres et galets à l'échelle de 0,2 à 0,6 m
    vo = t.n("ShaderNodeTexVoronoi")
    vo.inputs["Scale"].default_value = 2.2
    t.link(t.coord(), vo.inputs["Vector"])
    stone = t.math("MULTIPLY", t.maprange(vo.outputs["Distance"], 0.1, 0.4, 1.0, 0.0),
                   t.maprange(t.noise(0.5, 4.0, 0.5, t.coord()), 0.45, 0.6, 0.0, 1.0))
    scol = t.ramp(t.noise(4.0, 3.0, 0.5, t.coord()), [(0.3, srgb("24221e")), (0.7, srgb("5a564c"))])
    mud = t.mix(t.math("MULTIPLY", stone, t.maprange(z, 3.0, 2.0, 0.0, 1.0)), mud, scol)
    # fucus en touffes, abondant en bas d'estran
    fm = t.maprange(t.noise(0.5, 8.0, 0.68, t.coord()), 0.5, 0.57, 0.0, 0.9)
    fm = t.math("MAXIMUM", fm, t.math("MULTIPLY", stone, t.maprange(n2, 0.45, 0.55, 0.0, 1.0)))
    fm = t.math("MULTIPLY", fm, t.maprange(z, 0.4, 2.4, 1.0, 0.0))
    fine = t.noise(7.0, 8.0, 0.7, t.coord())
    fucus = t.ramp(fine, [(0.3, srgb("221c0c")), (0.55, srgb("463a18")), (0.75, srgb("6e5c26")), (0.9, srgb("96803e"))])
    c = t.mix(fm, mud, fucus)
    pool = t.math("MULTIPLY", t.maprange(n1, 0.66, 0.7, 0.0, 1.0), t.maprange(z, 0.3, 1.3, 1.0, 0.0))
    c = t.mix(t.math("MULTIPLY", pool, 0.6), c, srgb("1a1a16"))
    moss = t.maprange(t.noise(0.4, 6.0, 0.6, t.coord()), 0.45, 0.6, 0.0, 0.6)
    floor = t.mix(moss, floor, srgb("4e5a26"))
    c = t.mix(t.maprange(z, 2.8, 4.5, 0.0, 1.0), c, floor)
    c = t.mix(t.maprange(z, 0.2, -1.2, 0.0, 0.55), c, srgb("2a2a22"))
    c = haze(t, c)
    rough = t.maprange(z, 0.0, 1.2, 0.45, 0.88)
    rough = t.math("MULTIPLY", rough, t.math("SUBTRACT", 1.0, t.math("MULTIPLY", pool, 0.9)))
    h = t.math("ADD", t.math("MULTIPLY", htex, 0.6), t.math("MULTIPLY", t.math("MULTIPLY", fine, fm), 1.5))
    h = t.math("ADD", h, t.math("MULTIPLY", stone, 2.0))
    t.out(t.o(t.bsdf(c, rough, normal=t.bump(h, 0.8, 0.06), spec=0.35)))
    return m


def mat_rock(name):
    """Roche sombre : lichens clairs en haut, algues et balanes dans la zone de marnage (selon la hauteur réelle)."""
    m, t = new_mat(name)
    REF[name] = "55524c"
    g = t.n("ShaderNodeNewGeometry")
    z = t.sep(pos_ref(t)).outputs[2]
    n = t.noise(1.2, 8.0, 0.65, t.coord())
    c = t.ramp(n, [(0.3, srgb("1e1d1a")), (0.55, srgb("3e3b35")), (0.8, srgb("5e5a52"))])
    lich = t.maprange(t.noise(3.0, 6.0, 0.6, t.coord()), 0.55, 0.65, 0.0, 0.5)
    c = t.mix(t.math("MULTIPLY", lich, t.maprange(z, 1.5, 3.5, 0.0, 1.0)), c, srgb("a8a490"))
    alg = t.math("MULTIPLY", t.maprange(z, 3.4, 1.8, 0.0, 1.0), t.maprange(t.noise(2.0, 6.0, 0.6, t.coord()), 0.3, 0.5, 0.4, 1.0))
    acol = t.ramp(t.noise(9.0, 4.0, 0.6, t.coord()), [(0.3, srgb("2e2610")), (0.6, srgb("5e4e1e")), (0.85, srgb("8a7a34"))])
    c = t.mix(alg, c, acol)
    c = t.mix(t.maprange(z, 0.5, -0.5, 0.0, 0.6), c, srgb("1a1a16"))
    c = weather(t, c, ao_dist=0.4, ground=0.0001, strength=0.6, dust=0.0, edges=0.2, edge_col="8a867a", streaks=0.0)
    c = haze(t, c)
    r = t.maprange(z, 0.0, 2.0, 0.45, 0.9)
    t.out(t.o(t.bsdf(c, r, normal=t.bump(t.noise(8.0, 8.0, 0.7, t.coord()), 0.6, 0.03), spec=0.3)))
    return m


def mat_needles(name, a="3e5230", b="9aac5a"):
    """Aiguilles de résineux sur cartes : découpe en franges par la transparence."""
    m, t = new_mat(name)
    REF[name] = b
    c = t.ramp(t.island(), [(0.0, srgb(a)), (0.55, srgb("5a7038")), (1.0, srgb(b))])
    c = t.mix(t.maprange(t.noise(0.3, 3.0, 0.5, t.coord()), 0.4, 0.7, 0.0, 0.35), c, srgb("44522a"))
    c = t.mix(t.maprange(t.objrand(), 0.0, 1.0, 0.0, 0.45), c, srgb("2a3a24"))
    c = t.mix(t.maprange(t.objrand(), 0.7, 1.0, 0.0, 0.3), c, srgb("7a7a40"))
    c = haze(t, c)
    p = t.bsdf(c, 0.7, spec=0.3)
    tr = t.n("ShaderNodeBsdfTranslucent")
    t.link(c, tr.inputs["Color"])
    ms = t.n("ShaderNodeMixShader")
    ms.inputs[0].default_value = 0.4
    t.link(t.o(p), ms.inputs[1])
    t.link(tr.outputs[0], ms.inputs[2])
    alpha = t.maprange(t.noise(9.0, 3.0, 0.6, t.coord()), 0.42, 0.5, 0.0, 1.0)
    tp = t.n("ShaderNodeBsdfTransparent")
    ms2 = t.n("ShaderNodeMixShader")
    t.link(alpha, ms2.inputs[0])
    t.link(tp.outputs[0], ms2.inputs[1])
    t.link(ms.outputs[0], ms2.inputs[2])
    t.out(ms2.outputs[0])
    return m


def mat_bark(name):
    m, t = new_mat(name)
    REF[name] = "3a3028"
    n = t.noise(3.0, 8.0, 0.6, t.coord((8, 8, 0.6)))
    c = t.ramp(n, [(0.3, srgb("1e1814")), (0.6, srgb("4a3e32")), (0.85, srgb("6e665a"))])
    c = haze(t, c)
    t.out(t.o(t.bsdf(c, 0.9, normal=t.bump(n, 0.6, 0.02), spec=0.2)))
    return m


def mat_canopy(name):
    """Forêt lointaine vue comme un tapis de cimes : houppiers de 5-8 m, ombres entre les arbres."""
    m, t = new_mat(name)
    REF[name] = "2e3a22"
    vo = t.n("ShaderNodeTexVoronoi")
    vo.inputs["Scale"].default_value = 0.16
    vo.inputs["Randomness"].default_value = 1.0
    t.link(t.coord(), vo.inputs["Vector"])
    d = vo.outputs["Distance"]
    crown = t.maprange(d, 0.0, 0.55, 1.0, 0.0)
    var = t.noise(0.05, 4.0, 0.5, t.coord())
    c = t.ramp(t.noise(0.6, 6.0, 0.6, t.coord()), [(0.3, srgb("1e2a16")), (0.6, srgb("34462a")), (0.85, srgb("4e5e34"))])
    c = t.mix(t.maprange(var, 0.4, 0.6, 0.0, 0.35), c, srgb("5a6038"))
    c = t.mix(t.maprange(crown, 0.0, 0.5, 0.6, 0.0), c, srgb("0e140c"))
    c = haze(t, c, near=150.0, far=900.0, amount=0.62, col="9aa4a8")
    t.out(t.o(t.bsdf(c, 0.85, normal=t.bump(crown, 0.35, 1.5), spec=0.15)))
    return m


def mat_roof(name, galv, rust_a, rust_b, amount):
    """Tôles ondulées : chaque feuille (îlot de maillage) a son propre état, du galvanisé terni à la rouille
    franche, avec coulures sombres dans le sens de la pente et bords de feuilles plus attaqués."""
    m, t = new_mat(name)
    REF[name] = rust_a
    r = t.math("FRACT", t.math("ADD", t.objrand(), t.math("MULTIPLY", t.island(), 7.13)))
    gv = t.noise(1.2, 5.0, 0.55, t.coord())
    base = t.mix(t.maprange(gv, 0.3, 0.7, 0.0, 1.0), srgb(galv), srgb("5e6062"))
    rcol = t.ramp(t.noise(5.0, 8.0, 0.6, t.coord()), [(0.25, srgb("2e1a0e")), (0.5, srgb(rust_a)), (0.78, srgb(rust_b))])
    streak = t.noise(2.5, 6.0, 0.62, t.coord((12.0, 0.6, 2.0)))
    n2 = t.noise(1.8, 10.0, 0.66, t.coord())
    uv = t.sep(t.o(t.n("ShaderNodeTexCoord"), "UV"))
    edge = t.math("MAXIMUM", t.maprange(uv.outputs[1], 0.0, 0.15, 1.0, 0.0), t.maprange(uv.outputs[0], 0.0, 0.08, 0.7, 0.0))
    a = t.math("ADD", amount - 0.3, t.math("MULTIPLY", r, 0.6))
    rm = t.math("SUBTRACT", t.math("ADD", t.math("ADD", n2, t.math("MULTIPLY", streak, 0.4)), t.math("MULTIPLY", edge, 0.3)),
                t.math("SUBTRACT", 1.0, a))
    rmask = t.maprange(rm, -0.12, 0.1, 0.0, 1.0)
    c = t.mix(rmask, base, rcol)
    c = t.mix(t.maprange(streak, 0.52, 0.78, 0.0, 0.55), c, srgb("2e1c10"))
    lst = t.noise(4.0, 6.0, 0.6, t.coord((16.0, 0.5, 2.0)))                 # coulures claires (zinc lavé)
    c = t.mix(t.math("MULTIPLY", t.maprange(lst, 0.6, 0.75, 0.0, 0.45), t.maprange(r, 0.3, 0.6, 0.3, 1.0)), c, srgb("8a8680"))
    r2 = t.math("FRACT", t.math("MULTIPLY", r, 13.7))
    c = t.mix(t.math("MULTIPLY", r2, 0.45), c, srgb("24170e"))                # chaque feuille plus ou moins sombre
    c = t.mix(t.maprange(r, 0.85, 1.0, 0.0, 0.5), c, srgb(galv))
    c = weather(t, c, ao_dist=0.3, ground=0.0001, strength=0.5, dust=0.1, edges=0.0, streaks=0.2)
    c = haze(t, c)
    metal = t.maprange(rmask, 0.0, 1.0, 0.45, 0.0)
    rough = t.maprange(rmask, 0.0, 1.0, 0.5, 0.92)
    h = t.math("ADD", t.math("MULTIPLY", rmask, 0.5), t.math("MULTIPLY", t.noise(25.0, 8.0, 0.7, t.coord()), 0.3))
    t.out(t.o(t.bsdf(c, rough, metal, normal=t.bump(h, 0.35, 0.002))))
    return m


TEX_IA = os.environ.get("TEX_IA_DIR", os.path.join(HERE, "textures_ia"))
IA_MATS = {}          # face -> matériau projeté (rempli si textures_ia/tex_<face>.png existe)
IA_AXES = {"facade_sud": ("x", "z"), "facade_nord": ("x", "z"), "pignon_ouest": ("y", "z"), "toiture": ("x", "y"),
           "b_facade_sud": ("x", "z"), "b_facade_nord": ("x", "z"), "b_toiture": ("x", "y"),
           "r_pignon_sud": ("x", "z"), "r_facade_est": ("y", "z"), "r_toiture": ("x", "y"),
           "p_facade_sud": ("x", "z"), "p_facade_nord": ("x", "z"), "p_pignon_ouest": ("y", "z"), "p_pignon_est": ("y", "z"),
           "p_toiture": ("x", "y"), "int_sol": ("x", "y")}
IA_INTERIEUR = {"facade_sud": ("int_mur_sud", "y", 1), "facade_nord": ("int_mur_nord", "y", -1),
                "pignon_ouest": ("int_pignon_ouest", "x", 1), "toiture": ("int_sous_toiture", "z", -1),
                # dessous du toit de la halle B : même charpente peinte que la halle A, décalée sur B
                "b_toiture": ("int_sous_toiture", "z", -1, XB0 - XA0)}
JEU = {}              # matériau -> façon de poser sa texture en UV (version jeu, voir version_jeu)
TANK_X, TANK_Y, TANK_Z0, TANK_H = (16.1, 20.9, 25.3), 2.2, ZD + 0.8, 4.2
_PJ = {}


def _proj(face):
    import json
    if not _PJ:
        pj = os.path.join(TEX_IA, "projection.json")
        if os.path.exists(pj):
            _PJ.update(json.load(open(pj, encoding="utf-8")))
    return _PJ.get(face)


def ia_color(t, face, U, V, repeat=False):
    """Échantillonne la texture peinte d'une face aux coordonnées (U, V) et la ramène à un albédo."""
    path = os.path.join(TEX_IA, f"tex_{face}.png")
    if not os.path.exists(path):
        return None
    uv = t.n("ShaderNodeCombineXYZ")
    t.link(U, uv.inputs[0])
    t.link(V, uv.inputs[1])
    img = t.n("ShaderNodeTexImage")
    img.image = bpy.data.images.load(path, check_existing=True)
    img.extension = "REPEAT" if repeat else "EXTEND"
    img.interpolation = "Cubic"
    t.link(uv.outputs[0], img.inputs["Vector"])
    hsv = t.n("ShaderNodeHueSaturation")                 # l'image est une « photo » : on la ramène à un albédo
    hsv.inputs["Saturation"].default_value = float(os.environ.get("IA_SAT", "1.0"))
    val = os.environ.get("IA_VAL_TOIT", "0.27") if face.endswith("toiture") or face.startswith("cuve") \
        else os.environ.get("IA_VAL", "0.36")
    hsv.inputs["Value"].default_value = float(val)                # calé sur les couleurs de la photo 3/4
    t.link(t.o(img, "Color"), hsv.inputs["Color"])
    return hsv.outputs[0]


def planar_params(face, shift=0.0):
    """(axe u, axe v, u0, u1, v0, v1) en coordonnées de la conserverie ; mêmes règles pour le shader et les UV."""
    pr = _proj(face)
    au, av = IA_AXES[face]
    ref = {"quai": ZD, "pension": P_ZB}.get(pr.get("ref_v", "abs"), 0.0) if av == "z" else 0.0
    kv = P_K if (pr.get("ref_v") == "pension" and av == "z") else 1.0
    return (au, av, pr["u"][0] + shift, pr["u"][1] + shift, ref + pr["v"][0] * kv, ref + pr["v"][1] * kv)


def planar_uv(t, face, comp, shift=0.0):
    pr = _proj(face)
    au, av = IA_AXES[face]
    ref = {"quai": ZD, "pension": P_ZB}.get(pr.get("ref_v", "abs"), 0.0)
    cv = t.math("SUBTRACT", comp[av], ref) if av == "z" else comp[av]
    kv = P_K if (pr.get("ref_v") == "pension" and av == "z") else 1.0
    U = t.math("DIVIDE", t.math("SUBTRACT", comp[au], pr["u"][0] + shift), pr["u"][1] - pr["u"][0])
    V = t.math("DIVIDE", t.math("SUBTRACT", cv, pr["v"][0] * kv), (pr["v"][1] - pr["v"][0]) * kv)
    return U, V


def finish_ia(t, col, metal=0.0):
    bw = t.n("ShaderNodeRGBToBW")
    t.link(col, bw.inputs[0])
    lum = bw.outputs[0]
    c = haze(t, col)
    rough = t.maprange(lum, 0.0, 1.0, 0.93, 0.78)
    fine = t.noise(30.0, 6.0, 0.7, t.coord((4, 4, 0.5)))
    h = t.math("ADD", t.math("MULTIPLY", lum, 0.8), t.math("MULTIPLY", fine, 0.15))
    t.out(t.o(t.bsdf(c, rough, metal, normal=t.bump(h, 0.35, 0.004), spec=0.3)))


def mat_projected(face, name=None, shift=0.0):
    """Texture peinte par IA, projetée à plat sur sa face d'après projection.json (coordonnées monde) ; si la face
    intérieure a aussi sa texture, chaque côté du mur prend la sienne selon l'orientation de la surface.
    shift : décale la projection le long de u (réemploi d'une texture sur une autre partie du bâtiment)."""
    if _proj(face) is None or not os.path.exists(os.path.join(TEX_IA, f"tex_{face}.png")):
        return None
    name = name or f"ia_{face}"
    m, t = new_mat(name)
    REF[name] = "a04838"
    g = t.n("ShaderNodeNewGeometry")
    sp = t.sep(pos_ref(t))
    comp = {"x": sp.outputs[0], "y": sp.outputs[1], "z": sp.outputs[2]}
    col = ia_color(t, face, *planar_uv(t, face, comp, shift))
    inner = IA_INTERIEUR.get(face)
    JEU[name] = {"kind": "planar", "face": face, "shift": shift}
    if inner and _proj(inner[0]) and os.path.exists(os.path.join(TEX_IA, f"tex_{inner[0]}.png")):
        IA_AXES.setdefault(inner[0], IA_AXES[face])
        ishift = (inner[3] if len(inner) > 3 else 0.0) + shift
        JEU[name]["inner"] = (inner[0], inner[1], inner[2], ishift)
        col_in = ia_color(t, inner[0], *planar_uv(t, inner[0], comp, ishift))
        nrm = t.sep(normal_ref(t))
        k = {"x": 0, "y": 1, "z": 2}[inner[1]]
        side = t.math("GREATER_THAN", t.math("MULTIPLY", nrm.outputs[k], float(inner[2])), 0.3)
        col = t.mix(side, col, col_in)
    finish_ia(t, col, t.maprange(t.sep(g.outputs["Normal"]).outputs[2], 0.3, 0.9, 0.0, 0.3) if face.endswith("toiture") else 0.0)
    return name


def mat_projected_tank():
    """Cuves : corps déroulé en coordonnées cylindriques autour du centre de chaque cuve, toit conique vu de dessus."""
    if not os.path.exists(os.path.join(TEX_IA, "tex_cuve_corps.png")):
        return None
    m, t = new_mat("ia_cuve")
    REF["ia_cuve"] = "a8a49c"
    g = t.n("ShaderNodeNewGeometry")
    sp = t.sep(pos_ref(t))
    x, y, z = sp.outputs[0], sp.outputs[1], sp.outputs[2]
    a, b, c_ = TANK_X
    cx = t.math("ADD", a, t.math("ADD", t.math("MULTIPLY", t.math("GREATER_THAN", x, (a + b) / 2), b - a),
                                     t.math("MULTIPLY", t.math("GREATER_THAN", x, (b + c_) / 2), c_ - b)))
    dx = t.math("SUBTRACT", x, cx)
    dy = t.math("SUBTRACT", y, TANK_Y)
    ang = t.math("ARCTAN2", dy, dx)
    U = t.math("DIVIDE", t.math("ADD", ang, math.pi), 2 * math.pi)
    V = t.math("DIVIDE", t.math("SUBTRACT", z, TANK_Z0), TANK_H)
    col = ia_color(t, "cuve_corps", U, V, repeat=True)
    if os.path.exists(os.path.join(TEX_IA, "tex_cuve_toit.png")):
        Ur = t.math("DIVIDE", t.math("ADD", dx, 2.15), 4.3)
        Vr = t.math("DIVIDE", t.math("ADD", dy, 2.15), 4.3)
        col_r = ia_color(t, "cuve_toit", Ur, Vr)
        col = t.mix(t.math("GREATER_THAN", z, TANK_Z0 + TANK_H + 0.04), col, col_r)
    finish_ia(t, col, 0.15)
    JEU["ia_cuve"] = {"kind": "tank"}
    return "ia_cuve"


def mat_projected_repeat(face, name, su, sv, axes=("x", "y"), v_off=0.0, mix_xy=False):
    """Texture répétable (plancher, pieux) projetée en coordonnées monde."""
    if not os.path.exists(os.path.join(TEX_IA, f"tex_{face}.png")):
        return None
    m, t = new_mat(name)
    REF[name] = "8a8478"
    g = t.n("ShaderNodeNewGeometry")
    sp = t.sep(pos_ref(t))
    comp = {"x": sp.outputs[0], "y": sp.outputs[1], "z": sp.outputs[2]}
    cu = t.math("ADD", comp["x"], comp["y"]) if mix_xy else comp[axes[0]]
    U = t.math("DIVIDE", cu, su)
    V = t.math("DIVIDE", t.math("SUBTRACT", comp[axes[1]], v_off), sv)
    col = ia_color(t, face, U, V, repeat=True)
    finish_ia(t, col)
    JEU[name] = {"kind": "repeat", "face": face, "su": su, "sv": sv, "axes": axes, "v_off": v_off, "mix_xy": mix_xy}
    return name


def mat_wall_repeat(face, name, su, sv):
    """Bardage intérieur répétable : u le long du mur (x ou y selon l'orientation de la surface), v depuis le plancher."""
    if not os.path.exists(os.path.join(TEX_IA, f"tex_{face}.png")):
        return None
    m, t = new_mat(name)
    REF[name] = "6a6256"
    sp = t.sep(pos_ref(t))
    nrm = t.sep(normal_ref(t))
    along_x = t.math("GREATER_THAN", t.math("ABSOLUTE", nrm.outputs[1]), t.math("ABSOLUTE", nrm.outputs[0]))
    cu = t.mix(along_x, sp.outputs[1], sp.outputs[0])
    U = t.math("DIVIDE", cu, su)
    V = t.math("DIVIDE", t.math("SUBTRACT", sp.outputs[2], ZD), sv)
    col = ia_color(t, face, U, V, repeat=True)
    finish_ia(t, col)
    JEU[name] = {"kind": "wall_repeat", "face": face, "su": su, "sv": sv}
    return name


def build_site_materials():
    IA_MATS.clear()
    if os.environ.get("SANS_IA") != "1":
        for face in list(IA_AXES):
            n = mat_projected(face)
            if n:
                IA_MATS[face] = n
        for face, n in (("cuve", mat_projected_tank()),
                        ("pieux", mat_projected_repeat("pieux", "ia_pieux", 2.6, 9.5, ("x", "z"), -2.0, mix_xy=True)),
                        ("plancher_quai", mat_projected_repeat("plancher_quai", "ia_plancher", 6.0, 4.0, ("x", "y"))),
                        ("int_planches", mat_wall_repeat("int_planches", "int_planches", 3.5, 7.0)),
                        ("int_planches_r", mat_wall_repeat("int_planches", "int_planches_r", 3.5, 9.0)),
                        # toit de la partie C : la tôle peinte de la halle A, prise à partir de 3 m de son pignon
                        ("toiture_c", mat_projected("toiture", name="ia_toiture_c", shift=XC0 - XA0 - 3.0))):
            if n:
                IA_MATS[face] = n
        if IA_MATS:
            print("TEXTURES IA projetées :", ", ".join(IA_MATS))
    mat_red_boards("rouge")
    mat_painted("blanc_bardage", "d6d3c8", base="8a847a", dark="4a453c", light="aaa496", fade="e8e4da", peel=0.41,
                scale=3.0, grime_s=0.6, stains=0.5)
    mat_painted("cadre_blanc", "d2cec2", base="8a847a", fade="e0dcd0", peel=0.35, scale=6.0, grime_s=0.5)
    mat_painted("vert_porte", "3f6a58", base="6e665a", fade="7f9a8a", peel=0.38, scale=4.0, grime_s=0.6)
    mat_moss_wood("bois_quai", "8a8478", "4a453c", "a8a294")
    mat_moss_wood("bois_passerelle", "7e786c", "403a32", "9e9888", moss=0.35)
    mat_moss_wood("bois_pale", "8e897e", "5e594f", "aca596", moss=0.3)
    mat_pile("pieu")
    mat_roof("toit_rouille", "8a867e", "5e3622", "8e5230", 0.74)
    mat_roof("toit_mixte", "96928a", "5a3826", "865234", 0.5)
    mat_roof("toit_bleu", "6a767e", "5a3a28", "86563a", 0.3)
    mat_tank("cuve")
    mat_flat("fer", "3a2a20", 0.75)
    mat_barnacles("balanes")
    mat_flat("suie", "141210", 0.95)
    mat_metal("tole_rouille_forte", galv="8e887c", rust="6a4028", rust2="9a6440", amount=0.62)
    mat_metal("tole_rouille_moy", galv="928c82", rust="76503a", rust2="a27050", amount=0.45)
    mat_bricks("brique", cyl=True)
    mat_bricks("brique_souche")
    mat_water("eau")
    mat_terrain("terrain")
    mat_rock("roche")
    mat_needles("aiguilles")
    mat_needles("aiguilles_2", "18241a", "33402a")
    mat_bark("ecorce")
    mat_canopy("canopee")
    mat_flat("vitre_noire", "0a0a0a", 0.3)
    for n in ("int_planches", "int_planches_r"):          # sans texture peinte : bois gris procédural
        if n not in IA_MATS:
            mat_moss_wood(n, "6e675c", "3e3830", "8a8274", moss=0.2)


# ----------------------------------------------------------------------------
# Éléments de construction
# ----------------------------------------------------------------------------
def board_batten(wall, u0, u1, z0, z1, mat, openings=()):
    """Bardage vertical à couvre-joints (planches larges + baguettes)."""
    plank_wall(wall, u0, u1, z0, z1, mat, openings, plank=0.28, gap=0.006, thick=0.03, jitter=0.006)
    u = u0 + 0.28
    while u < u1 - 0.1:
        holes = [(o[2], o[3]) for o in openings if o[0] - 0.05 < u < o[1] + 0.05]
        for a, b in _subtract(z0, z1, holes):
            wall.box(mat, u, -0.012, (a + b) / 2, 0.06, 0.025, b - a)
        u += 0.28 * random.uniform(0.9, 1.1)


EP_MUR = 0.18                  # épaisseur des murs : bardage extérieur + parement intérieur


def doublage(wall, u0, u1, z0, z1, mat, openings=(), d=EP_MUR, reveal="bois_gris", caps=(True, True), top=True,
             ossature=True):
    """Donne de l'épaisseur à un mur de bardage : parement intérieur à d m, tableaux (jambages, linteau, appui)
    autour de chaque ouverture, lisse haute qui ferme le vide sous le toit, abouts aux extrémités ; ossature
    visible côté intérieur (poteaux, lisse, sablière basse, écharpes)."""
    wi = copy.copy(wall)
    wi.O = wall.O + wall.V * d
    plank_wall(wi, u0, u1, z0, z1, mat, [o[:4] for o in openings], plank=0.26, gap=-0.002, thick=0.025, jitter=0.006,
               usure=False)              # planches jointives (léger recouvrement), en léger décalage : relief
    if ossature:
        ossature_int(wall, u0, u1, z0, z1, openings, d)
    for o in openings:
        a, b, c, e = o[:4]
        w, h, zc = b - a, e - c, (c + e) / 2
        for uu in (a - 0.025, b + 0.025):                  # jambages
            wall.box(reveal, uu, d / 2 + 0.012, zc, 0.05, d + 0.025, h + 0.05)
        if e < z1 - 0.06:                                  # linteau
            wall.box(reveal, (a + b) / 2, d / 2 + 0.012, e + 0.025, w + 0.1, d + 0.025, 0.05)
        if c > z0 + 0.06:                                  # appui, un peu saillant côté intérieur
            wall.box(reveal, (a + b) / 2, d / 2 + 0.03, c - 0.025, w + 0.14, d + 0.06, 0.05)
    ops = sorted(o[:4] for o in openings)
    for (a1, b1, c1, e1), (a2, b2, c2, e2) in zip(ops, ops[1:]):   # trumeau entre deux baies voisines : les
        g = a2 - b1                                                # planches qui les chevauchent sautent, il
        zc0, zc1 = max(c1, c2), min(e1, e2)                       # restait une fente de jour entre les jambages
        if 0 < g < 0.6 and zc1 > zc0:
            wall.box(reveal, (b1 + a2) / 2, d / 2 + 0.012, (zc0 + zc1) / 2, g + 0.02, d + 0.025, zc1 - zc0 + 0.05)
    if top:
        wall.box(reveal, (u0 + u1) / 2, d / 2 + 0.012, z1 - 0.06, u1 - u0, d + 0.025, 0.12)
    for uu, on in ((u0, caps[0]), (u1, caps[1])):
        if on:
            wall.box(reveal, uu, d / 2 + 0.012, (z0 + z1) / 2, 0.06, d + 0.025, z1 - z0)


def ossature_int(wall, u0, u1, z0, z1, openings=(), d=EP_MUR, pas=2.9, z_lisse=3.6, mat="bois_gris"):
    """Ossature vue de l'intérieur, contre le parement : poteaux tous les 2,9 m environ (décalés au bord des baies),
    lisse à mi-hauteur et sablière basse interrompues aux baies, une écharpe toutes les trois travées pleines.
    Sans tirage aléatoire (le reste de la scène ne bouge pas)."""
    ops = [tuple(o[:4]) for o in openings]
    dd = d + 0.025                                       # face intérieure du parement
    n = max(1, round((u1 - u0) / pas))
    poteaux = []
    for i in range(1, n):
        u = u0 + (u1 - u0) * i / n
        for a, b, c, e in ops:
            if a - 0.14 < u < b + 0.14:
                u = a - 0.14 if u - a < b - u else b + 0.14
        if any(a - 0.1 < u < b + 0.1 for a, b, c, e in ops) or u < u0 + 0.5 or u > u1 - 0.5:
            continue
        if poteaux and u - poteaux[-1] < 1.0:
            continue
        poteaux.append(u)
        wall.box(mat, u, dd + 0.06, (z0 + z1) / 2, 0.16, 0.12, z1 - z0)
    if z1 - z0 > z_lisse + 1.0:
        for a, b in _subtract(u0, u1, [(a - 0.03, b + 0.03) for a, b, c, e in ops if c - 0.1 < z_lisse < e + 0.1]):
            if b - a > 0.3:
                wall.box(mat, (a + b) / 2, dd + 0.045, z0 + z_lisse, b - a, 0.09, 0.15)
    for a, b in _subtract(u0, u1, [(a - 0.03, b + 0.03) for a, b, c, e in ops if c < 0.25]):
        if b - a > 0.3:
            wall.box(mat, (a + b) / 2, dd + 0.035, z0 + 0.1, b - a, 0.07, 0.2)
    zl = z0 + min(z_lisse, z1 - z0 - 0.5)
    for k, (pa, pb) in enumerate(zip(poteaux, poteaux[1:])):
        if k % 3 != 1 or any(a < pb and b > pa and c < zl - z0 for a, b, c, e in ops):
            continue
        du, dz = pb - pa - 0.16, zl - z0 - 0.35
        wall.box(mat, (pa + pb) / 2, dd + 0.04, z0 + 0.2 + dz / 2, math.hypot(du, dz), 0.08, 0.14,
                 roll=-math.atan2(dz, du) * (1 if k % 2 else -1))


def pannes(xa, xb, zb, ridge, fs=(0.2, 0.42, 0.64, 0.86), faitage=True):
    """Pannes sous la tôle des deux pans (et faîtage) : la charpente qu'on voit du dessous."""
    ym = (Y0 + Y1) / 2
    ov = 0.5
    slope = (ridge - EAVE + 0.25) / ((Y1 - Y0) / 2 + ov)      # plan de la tôle (comme gable_hall)
    for f in fs:
        for yy in (ym - (ym - Y0) * (1 - f), ym + (ym - Y0) * (1 - f)):
            z = zb + EAVE - 0.25 + slope * (ym - Y0 + ov - abs(yy - ym)) - 0.08
            brace((xa, yy, z), (xb, yy, z), "bois_gris", 0.13)
    if faitage:
        brace((xa, ym, zb + ridge - 0.14), (xb, ym, zb + ridge - 0.14), "bois_gris", 0.22)


def open_door(wall, u0, u1, z0, z1, mat="bois_gris", angle=1.75):
    """Porte de planches ouverte vers l'intérieur (un ou deux vantaux pivotant sur leurs gonds)."""
    w, h = u1 - u0, z1 - z0
    n = 2 if w > 1.4 else 1
    for i in range(n):
        hinge = u0 if i == 0 else u1
        lw = w / n
        a = angle if i == 0 else math.pi - angle
        du, dd = math.cos(a), math.sin(a)
        k, s = 0, 0.0
        while s < lw - 0.01:
            pw = min(0.2, lw - s)
            c = s + pw / 2
            wall.box(mat, hinge + du * c, 0.05 + dd * c, (z0 + z1) / 2, pw - 0.008, 0.04, h - 0.02, yaw=a)
            s += pw
            k += 1
        for zz in (z0 + 0.3, z1 - 0.3):
            c = lw / 2
            wall.box(mat, hinge + du * c - dd * 0.03, 0.05 + dd * c + du * 0.03, zz, lw - 0.06, 0.03, 0.14, yaw=a)


def win_grid(wall, u0, u1, z0, z1, nx=3, ny=4, frame="cadre_blanc", broken=0.25, boarded=False):
    """Fenêtre industrielle à petits carreaux : cadre, petits bois, vitres sales, carreaux cassés."""
    w, h = u1 - u0, z1 - z0
    uc, zc = (u0 + u1) / 2, (z0 + z1) / 2
    fw = 0.07
    for u in (u0 - fw / 2, u1 + fw / 2):
        wall.box(frame, u, 0.0, zc, fw, 0.09, h + 2 * fw)
    for z in (z0 - fw / 2, z1 + fw / 2):
        wall.box(frame, uc, -0.005, z, w + 2 * fw + (0.08 if z < zc else 0), 0.1, fw)
    if boarded:
        k = 0
        uu = u0
        while uu < u1 - 0.02:
            pw = min(0.18, u1 - uu)
            wall.box("bois_gris", uu + pw / 2, -0.03, zc + random.uniform(-0.03, 0.03), pw - 0.01, 0.025,
                     h + 0.1, roll=random.gauss(0, 0.02))
            uu += pw
            k += 1
        return
    for i in range(1, nx):
        wall.box(frame, u0 + i * w / nx, 0.01, zc, 0.03, 0.04, h)
    for j in range(1, ny):
        wall.box(frame, uc, 0.01, z0 + j * h / ny, w, 0.04, 0.03)
    for i in range(nx):
        for j in range(ny):
            if random.random() < broken:
                continue
            wall.box("verre", u0 + (i + 0.5) * w / nx, 0.02, z0 + (j + 0.5) * h / ny, w / nx - 0.03, 0.006,
                     h / ny - 0.03)


def plank_door(wall, u0, u1, z0, z1, mat="bois_gris", ajar=0.0):
    w, h = u1 - u0, z1 - z0
    n = 2 if w > 1.4 else 1
    for i in range(n):
        a = u0 + i * w / n
        b = a + w / n
        pu = a
        while pu < b - 0.01:
            pw = min(0.2, b - pu)
            wall.box(mat, pu + pw / 2, -0.01, (z0 + z1) / 2, pw - 0.008, 0.04, h - 0.02)
            pu += pw
        for zz in (z0 + 0.3, z1 - 0.3):
            wall.box(mat, (a + b) / 2, -0.04, zz, b - a - 0.06, 0.03, 0.14)
        L = math.hypot(b - a - 0.2, h - 0.6)
        ang = math.atan2(h - 0.6, b - a - 0.2)
        wall.box(mat, (a + b) / 2, -0.04, (z0 + z1) / 2, L, 0.03, 0.12, roll=-ang if i == 0 else ang)


def gable_hall(x0, x1, y0, y1, z0, eave, ridge, mat_wall, front_open, roof_mats, gable_w=None, gable_e=None,
               missing=0.03, back_open=(), int_off=0.3, roof_x1=None, int_x1=None, lining=None, lining_x=None):
    """Halle à toit à deux pans (faîtage le long de x) : façades en bardage, ouvertures, toiture en tôle.
    mat_wall : un matériau, ou un dict {"front", "back", "gw", "ge"} (textures peintes projetées par face).
    lining : parement intérieur ("ia" = même matériau que la face, dont le côté intérieur est peint), lining_x : son
    étendue le long de x (par défaut toute la halle, moins l'épaisseur des pignons)."""
    def mw(k):
        return mat_wall.get(k, "rouge") if isinstance(mat_wall, dict) else mat_wall
    painted = isinstance(mat_wall, dict)
    wf = Wall((0, y0, z0), "x")
    board_batten(wf, x0, x1, 0.0, eave, mw("front"), [o[:4] for o in front_open])
    for o in front_open:
        kind = o[4]
        if kind == "win":
            win_grid(wf, *o[:4], nx=o[5] if len(o) > 5 else 3, ny=o[6] if len(o) > 6 else 4)
        elif kind == "board":
            win_grid(wf, *o[:4], boarded=True)
        elif kind == "door":
            plank_door(wf, *o[:4], mat=mw("front") if painted else "bois_gris")
        elif kind == "door_open":
            open_door(wf, *o[:4], mat=mw("front") if painted else "bois_gris")
    wb = Wall((0, y1, z0), "x", inward=-1)
    board_batten(wb, x0, x1, 0.0, eave, mw("back"), [o[:4] for o in back_open])
    for o in back_open:
        win_grid(wb, *o[:4], broken=0.5)
    for xg, spec in ((x0, gable_w), (x1, gable_e)):       # poteaux d'angle (ferment le coin des deux parements)
        if spec != "skip":
            si = 1 if xg == x0 else -1
            for yc, sy in ((y0, 1), (y1, -1)):
                B.aabb("bois_gris", min(xg, xg + si * (EP_MUR + 0.06)), max(xg, xg + si * (EP_MUR + 0.06)),
                       min(yc, yc + sy * (EP_MUR + 0.06)), max(yc, yc + sy * (EP_MUR + 0.06)), z0, z0 + eave)
    if lining:
        lm = (lambda k: mw(k)) if lining == "ia" else (lambda k: lining)
        D = EP_MUR + 0.03
        lx0, lx1 = lining_x or (x0 + (D if gable_w != "skip" else 0.05), x1 - (D if gable_e != "skip" else 0.05))
        doublage(wf, lx0, lx1, 0.0, eave, lm("front"), front_open)
        doublage(wb, lx0, lx1, 0.0, eave, lm("back"), back_open)
    ym = (y0 + y1) / 2
    for xg, inward, spec, gk in ((x0, -1, gable_w, "gw"), (x1, 1, gable_e, "ge")):
        if spec == "skip":
            continue
        wg = Wall((xg, 0, z0), "y", inward=inward)
        ops = spec or []
        board_batten(wg, y0, y1, 0.0, eave, mw(gk), [o[:4] for o in ops if o[3] <= eave])
        if lining:
            doublage(wg, y0 + EP_MUR + 0.03, y1 - EP_MUR - 0.03, 0.0, eave, mw(gk) if lining == "ia" else lining,
                     [o for o in ops if o[3] <= eave], caps=(False, False))
        for o in ops:
            if o[4] == "win":
                win_grid(wg, *o[:4], nx=2, ny=2)
        # triangle du pignon
        k = 0
        z = eave
        while z < ridge - 0.05:                     # largeur prise en haut du cran : rien ne perce la tôle
            half = (y1 - y0) / 2 * (1 - (min(z + 0.25, ridge) - eave) / (ridge - eave))
            for a, b in _subtract(ym - half, ym + half, [(o[0], o[1]) for o in ops if o[2] < z + 0.2 < o[3]]):
                B.aabb(mw(gk), xg - 0.03 if inward < 0 else xg, xg if inward < 0 else xg + 0.03, a, b, z0 + z,
                       z0 + z + 0.25)
            z += 0.25
            k += 1
        for o in ops:
            if o[2] >= eave:
                win_grid(wg, *o[:4], nx=2, ny=2)
        so = -1 if inward < 0 else 1                     # côté extérieur du pignon
        rives("x", xg + so * 0.03, xg + so * 0.06, y0, y1, z0 + eave, z0 + ridge)
        rives("x", xg - so * 0.03, xg, y0, y1, z0 + eave, z0 + ridge)
    # volume intérieur sombre
    xi1 = int_x1 if int_x1 is not None else x1 - 0.3
    if x0 + int_off < xi1:
        B.aabb("interieur", x0 + int_off, xi1, y0 + 0.3, y1 - 0.3, z0 + 0.05, z0 + eave - 0.1)
    xr1 = roof_x1 if roof_x1 is not None else x1 + 0.5
    # toiture : débord de 0,5 m, feuilles de tôle, quelques manques
    ov = 0.5
    zr = z0 + ridge
    ze = z0 + eave - 0.25
    yf, yb = y0 - ov, y1 + ov
    slope = (ridge - eave + 0.25) / ((y1 - y0) / 2 + ov)
    for (pa, pb, pc, pd) in (((x0 - ov, yf, ze), (xr1, yf, ze), (x0 - ov, ym, zr), (xr1, ym, zr)),
                             ((xr1, yb, ze), (x0 - ov, yb, ze), (xr1, ym, zr), (x0 - ov, ym, zr))):
        roof_sheets(pa, pb, pc, pd, roof_mats, missing)
    ridge_cap(x0 - ov, xr1, ym, zr, math.atan(slope), roof_mats[0])
    for y in (yf, yb):
        B.aabb("bois_gris", x0 - ov, xr1, y - 0.03, y + 0.03, ze - 0.2, ze)
    closoir(x0 - ov, xr1, y0, y1, z0, eave, ridge, ov)
    COLS_BOX.append((x0, x1, y0, y1, z0, z0 + ridge))


def rives(axis, f0, f1, a0, a1, z_e, z_r, mat="bois_gris", h=0.3, dz=0.02):
    """Planches de rive le long des deux rampants d'un triangle de pignon, juste sous la tôle : couvrent les crans
    des planches du triangle (qui laissaient des jours en dents de scie). axis : normale du pignon ("x" ou "y") ;
    f0, f1 : épaisseur le long de la normale ; a0, a1 : base du triangle le long du pignon."""
    am = (a0 + a1) / 2
    th = math.atan2(z_r - z_e, am - a0)
    L = math.hypot(am - a0, z_r - z_e) + 0.12
    zc = (z_e + z_r) / 2 - (h / 2 - dz) / math.cos(th)
    for s, cm in ((1, (a0 + am) / 2), (-1, (am + a1) / 2)):
        if axis == "x":
            B.box(mat, ((f0 + f1) / 2, cm, zc), (abs(f1 - f0), L, h), Matrix.Rotation(s * th, 3, "X"))
        else:
            B.box(mat, (cm, (f0 + f1) / 2, zc), (L, abs(f1 - f0), h), Matrix.Rotation(-s * th, 3, "Y"))


def closoir(xa, xb, y0, y1, z0, eave, ridge, ov=0.5):
    """Sablière biaise sous la tôle, en haut des deux longs murs : ferme le jour entre le haut du mur (et de son
    doublage) et la couverture, par où la lumière filait dans les intérieurs."""
    ze = z0 + eave - 0.25
    slope = (ridge - eave + 0.25) / ((y1 - y0) / 2 + ov)
    th = math.atan(slope)
    for yw, s in ((y0, 1), (y1, -1)):
        yc = yw + s * 0.17
        ztop = ze + slope * (0.17 + ov) - 0.025
        B.box("bois_gris", ((xa + xb) / 2, yc, ztop - 0.06 / math.cos(th)), (xb - xa, 0.62, 0.12),
              Matrix.Rotation(s * th, 3, "X"))


def etabli(x0, x1, y0, y1, zb, mat="bois_gris"):
    """Établi de planches sur quatre pieds, avec une tablette basse."""
    B.aabb(mat, x0, x1, y0, y1, zb + 0.85, zb + 0.95)
    B.aabb(mat, x0 + 0.1, x1 - 0.1, y0 + 0.08, y1 - 0.08, zb + 0.25, zb + 0.29)
    for x in (x0 + 0.12, x1 - 0.12):
        for y in (y0 + 0.1, y1 - 0.1):
            B.aabb(mat, x - 0.05, x + 0.05, y - 0.05, y + 0.05, zb, zb + 0.85)


COLS_BOX = []


def roof_sheets(p00, p10, p01, p11, mats, missing=0.03, sheet_w=0.85, sheet_l=9.0):
    p00, p10, p01, p11 = map(Vector, (p00, p10, p01, p11))
    Lu = (p10 - p00).length
    Lv = (p01 - p00).length
    nu = max(1, round(Lu / sheet_w))
    nv = max(1, round(Lv / sheet_l))
    colmat = []
    for i in range(nu):
        r = random.random()
        colmat.append(mats[0] if r < 0.6 or len(mats) == 1 else random.choice(mats[1:]))
    for j in range(nv):
        for i in range(nu):
            if random.random() < missing:
                continue
            u0, u1 = max(0, i / nu - 0.012), min(1, (i + 1) / nu + 0.012)
            v0, v1 = max(0, j / nv - 0.03), (j + 1) / nv

            def P(u, v):
                return lerp(lerp(p00, p10, u), lerp(p01, p11, u), v)
            mat = colmat[i] if random.random() < 0.9 else random.choice(mats)
            corrugated(f"tole_{len(PLACED_SHEETS)}", P(u0, v0), P(u1, v0), P(u0, v1), P(u1, v1), mat,
                       lift=0.004 * ((i + j) % 2) + 0.006 * j, sag=0.012 * random.random())
            PLACED_SHEETS.append(1)


PLACED_SHEETS = []


# ----------------------------------------------------------------------------
# Quai, pieux, passerelles
# ----------------------------------------------------------------------------
def in_deck(x, y):
    return ((XQ0 <= x <= XQ1 and 0 <= y <= Y0) or (XA0 - 0.2 <= x <= XR1 + 0.2 and Y0 <= y <= Y1)
            or (XQ0 <= x <= XA0 and Y0 <= y <= 14.8) or (XR1 <= x <= XQ1 and Y0 <= y <= 17.8))


PILES = []                   # (x, y, z du pied, côté) pour les balanes


def pile(x, y, ztop, r=0.18, extras=True):
    """Pieu en bois équarri (planche de détail du quai) : section et inclinaison variables, parfois doublé d'un
    second pieu boulonné ou réparé par des éclisses ; pied noté pour la croûte de balanes."""
    zb = H(x, y) - 0.6
    rr = random.random()
    s = 2 * r * random.uniform(0.8, 1.18)
    lean = Matrix.Rotation(random.gauss(0, 0.02), 3, "X") @ Matrix.Rotation(random.gauss(0, 0.02), 3, "Y")
    rot = lean @ Matrix.Rotation(random.gauss(0, 0.06), 3, "Z")
    cx, cy = x + random.gauss(0, 0.04), y + random.gauss(0, 0.04)
    B.box("pieu_v", (cx, cy, (zb + ztop) / 2), (s, s * random.uniform(0.9, 1.1), ztop - zb), rot)
    PILES.append((cx, cy, zb + 0.6, s))
    if not extras:
        return
    if rr < 0.22:                                   # pieu doublé, boulonné
        sx = random.choice([-1, 1]) * (s / 2 + 0.11)
        top2 = ztop - random.uniform(0.0, 3.0)
        B.box("pieu_v", (cx + sx, cy, (zb + top2) / 2), (0.2, 0.24, top2 - zb), lean)
        PILES.append((cx + sx, cy, zb + 0.6, 0.22))
        for zz in (zb + 1.5, (zb + top2) / 2, top2 - 0.4):
            bolt((cx + sx / 2, cy - 0.14, zz), "Y", 0.03)
    elif rr < 0.36:                                 # réparation par éclisses
        zc = random.uniform(zb + 2.0, ztop - 1.5)
        for sy in (-1, 1):
            B.box("pieu", (cx, cy + sy * (s / 2 + 0.03), zc), (s * 0.9, 0.05, 1.3), lean)
        for zz in (zc - 0.4, zc + 0.4):
            bolt((cx, cy - s / 2 - 0.07, zz), "Y", 0.03)
    elif rr < 0.42:                                 # pieu fendu, avec un collier de fer
        zc = random.uniform(zb + 1.5, ztop - 1.0)
        B.box("fer", (cx, cy, zc), (s + 0.03, s + 0.03, 0.08), rot)


def barnacle_proto(name, seed):
    """Croûte de balanes autour d'un pieu (0,4 m de côté, 1,6 m de haut) : petits cônes serrés en bas, épars en haut."""
    rnd = random.Random(seed)
    verts, faces = [], []
    for _ in range(90 if LEGER else 420):
        h = rnd.random() ** 1.7 * 1.6
        side = rnd.randrange(4)
        t = rnd.uniform(-0.2, 0.2)
        n = [Vector((1, 0, 0)), Vector((-1, 0, 0)), Vector((0, 1, 0)), Vector((0, -1, 0))][side]
        tg = Vector((-n.y, n.x, 0))
        c = n * 0.2 + tg * t + Vector((0, 0, h))
        rb = rnd.uniform(0.012, 0.04) * (1.25 - 0.5 * h / 1.6)
        ht = rb * rnd.uniform(0.6, 1.3)
        base = len(verts)
        for k in range(6):
            a = 2 * math.pi * k / 6
            off = (tg * math.cos(a) + Vector((0, 0, 1)) * math.sin(a))
            verts.append(c + off * rb)
            verts.append(c + off * rb * 0.45 + n * ht)
        verts.append(c + n * (ht * 0.6))
        for k in range(6):
            a0, a1 = base + 2 * k, base + 2 * ((k + 1) % 6)
            faces.append((a0, a1, a1 + 1, a0 + 1))
            faces.append((a0 + 1, a1 + 1, base + 12))
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.materials.append(MATS["balanes"])
    me.update()
    me.use_fake_user = True
    return me


def build_barnacles():
    protos = [barnacle_proto(f"balanes_{k}", 900 + k) for k in range(3)]
    rnd = random.Random(31)
    n = 0
    for (x, y, zg, s) in PILES:
        z0 = max(zg - 0.25, -0.7)
        top = 1.9 + rnd.uniform(-0.3, 0.3)
        if top - z0 < 0.3:
            continue
        ob = bpy.data.objects.new(f"balanes_{n}", rnd.choice(protos))
        ob.location = (x, y, z0)
        k = s / 0.4
        ob.scale = (k, k, (top - z0) / 1.6)
        ob.rotation_euler = (0, 0, rnd.choice([0, math.pi / 2, math.pi, -math.pi / 2]))
        SCENE.collection.objects.link(ob)
        n += 1
    print("BALANES", n)

def plank_brace(a, b, off=Vector((0, 0, 0)), mat="pieu", t=0.08, w=0.22):
    """Contreventement en planche épaisse entre deux points (plan vertical)."""
    a, b = Vector(a) + off, Vector(b) + off
    d = b - a
    L = d.length
    yaw = math.atan2(d.y, d.x)
    pitch = math.atan2(-d.z, math.hypot(d.x, d.y))
    R = Matrix.Rotation(yaw, 3, "Z") @ Matrix.Rotation(pitch, 3, "Y")
    B.box(mat, tuple((a + b) / 2), (L + 0.15, t, w), R)


def bolt(p, axis="Y", r=0.05):
    rot = Matrix.Rotation(math.pi / 2, 3, "X") if axis == "Y" else Matrix.Rotation(math.pi / 2, 3, "Y")
    B.cyl("fer", tuple(p), r, 0.09, rot, seg=8)
    B.cyl("fer", tuple(p), r * 1.8, 0.02, rot, seg=8)


def xbrace(pa, pb, z_lo, z_hi, face_off, mat="pieu"):
    """Croix de Saint-André boulonnée entre deux pieux (pa, pb : (x, y)), posée sur une face ; comme sur les
    photos, certaines n'ont qu'une écharpe, d'autres une écharpe cassée qui pend."""
    a_lo = Vector((pa[0], pa[1], z_lo))
    a_hi = Vector((pa[0], pa[1], z_hi))
    b_lo = Vector((pb[0], pb[1], z_lo))
    b_hi = Vector((pb[0], pb[1], z_hi))
    r = random.random()
    if r < 0.05:
        return
    plank_brace(a_lo, b_hi, face_off, mat, 0.08, random.choice([0.2, 0.22, 0.26]))
    if r < 0.2:
        return
    if r < 0.3:                                       # écharpe cassée qui pend depuis le haut
        m = a_hi.lerp(b_lo, random.uniform(0.3, 0.55))
        m.z -= random.uniform(0.5, 1.5)
        m += Vector((random.uniform(-0.3, 0.3), 0, 0))
        plank_brace(a_hi, m, face_off * 1.6, mat)
        return
    plank_brace(a_hi, b_lo, face_off * 1.6, mat, 0.08, random.choice([0.2, 0.22, 0.26]))
    c = (a_lo + b_hi + a_hi + b_lo) / 4 + face_off * 2.2
    bolt(c, "Y" if abs(face_off.y) > abs(face_off.x) else "X")


def rail2(p0, p1, z, mat="bois_passerelle", step=3.5, h=1.05, posts=True, missing=0.05):
    """Garde-corps à deux lisses sur poteaux (planche de détail des passerelles)."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    L = d.length
    if L < 0.3:
        return
    ang = math.atan2(d.y, d.x)
    n = max(1, round(L / step))
    if posts:
        for i in range(n + 1):
            if 0 < i < n and random.random() < missing:
                continue
            p = p0.lerp(p1, i / n)
            B.box(mat, (p.x, p.y, z + h / 2 + 0.05), (0.14, 0.14, h + 0.12),
                  Matrix.Rotation(random.gauss(0, 0.015), 3, "X") @ Matrix.Rotation(random.gauss(0, 0.015), 3, "Y"))
    for hh, th in ((h, 0.12), (h * 0.52, 0.1)):
        for i in range(n):
            if random.random() < missing:
                continue
            a = p0.lerp(p1, i / n)
            b = p0.lerp(p1, (i + 1) / n)
            m = (a + b) / 2
            B.box(mat, (m.x, m.y, z + hh + random.gauss(0, 0.01)), (L / n + 0.12, 0.07, th),
                  Matrix.Rotation(ang, 3, "Z") @ Matrix.Rotation(random.gauss(0, 0.008), 3, "Y"))


RAMP_ZONE = (33.0, 40.6, -0.2, 4.4)      # partie du quai effondrée (x0, x1, y0, y1)


def in_ramp(x, y):
    return RAMP_ZONE[0] <= x <= RAMP_ZONE[1] and RAMP_ZONE[2] <= y <= RAMP_ZONE[3]


def build_pier():
    """Quai sur pieux équarris : files de pieux, chapeaux et corbeaux boulonnés, croix de Saint-André,
    longrines, solives, platelage planche par planche, lisse de rive, garde-corps à deux lisses."""
    xs = [XQ0 + 0.3 + i * 3.5 for i in range(int((XQ1 - XQ0) / 3.5) + 1)]
    ys = [0.3, 3.8, 7.3, 10.8, 14.3, 17.8, 19.8]
    zcap = ZD - 0.45
    for y in ys:
        row = [x for x in xs if in_deck(x, y) and not in_ramp(x, y)]
        for x in row:
            pile(x, y, zcap, 0.17)
            for sx in (-1, 1):                               # corbeaux de part et d'autre du pieu
                B.box("pieu", (x + sx * 0.31, y, zcap - 0.2), (0.28, 0.3, 0.26))
                bolt((x + sx * 0.31, y - 0.17, zcap - 0.2), "Y", 0.035)
        segs = []
        for x in row:
            if segs and x - segs[-1][-1] < 3.6:
                segs[-1].append(x)
            else:
                segs.append([x])
        for sg in segs:
            B.aabb("pieu", sg[0] - 0.35, sg[-1] + 0.35, y - 0.17, y + 0.17, zcap - 0.06, zcap + 0.26)   # chapeau
            for k, (xa, xb) in enumerate(zip(sg, sg[1:])):
                if y > 4 and k % 2:
                    continue
                zlo = max(H(xa, y), H(xb, y)) + 0.5
                if zcap - 0.5 - zlo < 1.2:
                    continue
                xbrace((xa, y), (xb, y), zlo, zcap - 0.45, Vector((0, -0.24 if y < 1 else 0.24, 0)))
    # longrines (le long de y) sous le platelage et solives
    for x in xs:
        for y0, y1 in ((0.0, Y0), (Y0, 14.8) if x < XA0 else (Y0, 17.8) if x > XR1 else (Y0, Y1)):
            if in_deck(x, (y0 + y1) / 2) and not in_ramp(x, (y0 + y1) / 2):
                B.aabb("pieu", x - 0.11, x + 0.11, y0, y1, zcap + 0.26, ZD - 0.08)
    B.aabb("pieu", XQ0 - 0.05, RAMP_ZONE[0], -0.18, 0.0, ZD - 0.5, ZD - 0.02)                 # lisse de rive
    x = XQ0
    while x < XQ1:
        w = random.uniform(0.2, 0.28)
        for y0, y1 in ((0.0, Y0 + 0.2), (Y0, 14.8) if x < XA0 else (Y0, 17.8) if x > XR1 else (None, None)):
            if y0 is None or random.random() < 0.015:
                continue
            if in_ramp(x + w / 2, 1.0) and y0 < 1:
                y0 = RAMP_ZONE[3] + random.uniform(-0.3, 0.4)
            if in_deck(x + w / 2, (y0 + y1) / 2):
                dy, dz, rz = random.gauss(0, 0.05), random.gauss(0, 0.008), random.gauss(0, 0.003)
                trous = [(PLAN_Y - 0.45, PLAN_Y + 0.45) for a, b in TRAPPES if a - 0.02 < x + w / 2 < b + 0.02]
                for ya, yb in _subtract(y0, y1, trous):     # trappes de visite : planches coupées
                    B.box("bois_quai", (x + w / 2, (ya + yb) / 2 + (dy if not trous else 0), ZD - 0.04 + dz),
                          (w - 0.012, yb - ya, 0.08), Matrix.Rotation(rz, 3, "Z"))
        x += w
    # plancher sous les halles, crevé sous l'effondrement (on voit la vase en dessous, vue de dessus)
    B.aabb(IA_MATS.get("int_sol", "bois_quai"), XA0, COLLAPSE_X0, Y0, Y1, ZD - 0.12, ZD)
    B.aabb("bois_quai", XB0 - 0.3, XR1, Y0, Y1, ZD - 0.12, ZD)
    B.aabb("bois_quai", COLLAPSE_X0, XB0 - 0.3, Y0, Y1, ZD - 0.12, ZD)          # plancher de la partie C
    rail2((XQ0, 0.05), (RAMP_ZONE[0], 0.05), ZD)
    rail2((XQ0 + 0.05, 0.0), (XQ0 + 0.05, PLAN_Y - LARG_VOIE / 2 - 0.05), ZD)      # ouvert sur le pont
    rail2((XQ1 - 0.05, RAMP_ZONE[3]), (XQ1 - 0.05, PLAN_Y - LARG_VOIE / 2 - 0.05), ZD)   # ouvert sur la cale
    rail2((XQ1 - 0.05, PLAN_Y + LARG_VOIE / 2 + 0.05), (XQ1 - 0.05, 17.8), ZD)
    rail2((XR1 + 0.2, 17.8), (XQ1, 17.8), ZD)


def walkway(pts, width=1.9, rails=True, step_piles=3.0, mat="bois_passerelle", gaps=0.02):
    """Passerelle sur pilotis suivant une polyligne (x, y, z) : platelage, longrines, palées avec chapeau
    et croix, garde-corps à deux lisses (planche de détail des passerelles et rampes)."""
    pts = [Vector(p) for p in pts]
    for a, b in zip(pts, pts[1:]):
        d = b - a
        L = d.length
        dh = Vector((d.x, d.y, 0)).normalized()
        side = Vector((-dh.y, dh.x, 0))
        ang = math.atan2(d.z, Vector((d.x, d.y, 0)).length)
        R = Matrix.Rotation(math.atan2(dh.y, dh.x), 3, "Z") @ Matrix.Rotation(-ang, 3, "Y")
        n = int(L / 0.24)
        for i in range(n):
            if random.random() < gaps:
                continue
            p = a + d * ((i + 0.5) / n)
            B.box(mat, (p.x, p.y, p.z - 0.04), (0.22, width, 0.06), R @ Matrix.Rotation(random.gauss(0, 0.01), 3, "X"))
        for s in (-1, 1):
            m = (a + b) / 2 + side * (s * (width / 2 - 0.12))
            B.box("pieu", (m.x, m.y, m.z - 0.22), (L, 0.14, 0.26), R)
        k = max(1, int(L / step_piles))
        for i in range(k + 1):
            p = a + d * (i / k)
            ql = p + side * (-(width / 2 - 0.12))
            qr = p + side * (width / 2 - 0.12)
            zc = p.z - 0.35
            for q in (ql, qr):
                pile(q.x, q.y, zc, 0.12)
            c = (ql + qr) / 2
            B.box("pieu", (c.x, c.y, zc - 0.08), (0.26, width + 0.5, 0.24), Matrix.Rotation(math.atan2(dh.y, dh.x), 3, "Z"))
            zlo = max(H(ql.x, ql.y), H(qr.x, qr.y)) + 0.4
            if zc - 0.3 - zlo > 1.4:                         # croix transversale de la palée
                plank_brace((ql.x, ql.y, zlo), (qr.x, qr.y, zc - 0.3), dh * 0.16)
                plank_brace((ql.x, ql.y, zc - 0.3), (qr.x, qr.y, zlo), dh * 0.26)
            if i < k and i % 2 == 0:                         # croix longitudinale une travée sur deux
                p2 = a + d * ((i + 1) / k)
                q2 = p2 + side * (-(width / 2 - 0.12))
                zlo2 = max(zlo, H(q2.x, q2.y) + 0.4)
                ztop = min(zc, p2.z - 0.35) - 0.3
                if ztop - zlo2 > 1.4:
                    plank_brace((ql.x, ql.y, zlo2), (q2.x, q2.y, ztop), side * -0.16)
                    plank_brace((ql.x, ql.y, ztop), (q2.x, q2.y, zlo2), side * -0.26)
        if rails:
            for s in (-1, 1):
                o = side * (s * (width / 2 - 0.05))
                kk = max(1, int(L / 1.8))
                for i in range(kk + 1):
                    q = a + d * (i / kk) + o
                    B.box(mat, (q.x, q.y, q.z + 0.55), (0.11, 0.11, 1.12))
                for hgt, th in ((1.05, 0.11), (0.55, 0.09)):
                    m = (a + b) / 2 + o
                    B.box(mat, (m.x, m.y, m.z + hgt), (L, 0.07, th), R)


def build_walkways():
    zb = P_ZB                       # niveau de la pension
    # quai -> pension (escalier puis passerelle)
    walkway([(-39.0, 14.6, ZD), (-39.0, 19.0, ZD + 0.5), (-39.0, YG0 - 0.1, zb)], 1.8)
    # pension -> rive gauche
    walkway([(PX0 - 0.4, 25.6, zb), (-50.0, 25.4, zb), (-60.0, 24.8, H(-60, 24.8) + 0.6)], 1.6)
    # quai avant gauche -> rivage
    walkway([(-40.5, 3.8, ZD), (-46.0, 2.6, ZD - 0.5), (-52.0, 1.0, ZD - 1.6), (-58.5, -0.6, H(-58.5, -0.6) + 0.7)], 2.2)
    # quai droite -> rivage
    walkway([(40.5, 4.4, ZD), (56.0, 2.8, ZD - 0.3), (66.0, 1.2, H(66, 1.2) + 0.8)], 2.0)


def build_collapse_ramp():
    """Partie du quai effondrée à l'extrémité droite (planche de détail) : platelage cassé qui plonge
    dans l'eau, longrines rompues, pieux penchés, poutres et croix tombées en vrac."""
    a = Vector((33.6, 2.2, ZD - 0.2))
    b = Vector((46.5, 1.0, -0.5))
    d = b - a
    L = d.length
    dh = Vector((d.x, d.y, 0)).normalized()
    side = Vector((-dh.y, dh.x, 0))
    yaw = math.atan2(dh.y, dh.x)
    pitch = math.atan2(-d.z, math.hypot(d.x, d.y))
    W = 4.0
    # palée encore debout côté quai, avec sa croix
    for y in (0.3, 3.8):
        pile(RAMP_ZONE[0] - 0.2, y, ZD - 0.45, 0.17)
    xbrace((RAMP_ZONE[0] - 0.2, 0.3), (RAMP_ZONE[0] - 0.2, 3.8), H(33, 2) + 0.5, ZD - 0.9, Vector((0.24, 0, 0)))
    n = int(L / 0.25)
    for i in range(n):
        t = (i + 0.5) / n
        if random.random() < (0.1 if t < 0.3 else 0.35 if t < 0.7 else 0.55):
            continue
        sag = -0.9 * math.sin(math.pi * min(1.0, t * 1.4))
        p = a.lerp(b, t) + Vector((0, 0, sag))
        chaos = 0.08 + 0.55 * t
        ln = W * (1.0 if t < 0.3 else random.uniform(0.35, 1.0))
        off = random.uniform(-(W - ln) / 2, (W - ln) / 2)
        q = p + side * off
        R = (Matrix.Rotation(yaw + random.gauss(0, chaos * 0.6), 3, "Z") @ Matrix.Rotation(pitch + random.gauss(0, chaos), 3, "Y")
             @ Matrix.Rotation(random.gauss(0, chaos), 3, "X"))
        B.box("bois_passerelle", tuple(q), (0.24, ln, 0.07), R)
    for s in (-1.6, 1.6):                              # longrines rompues en tronçons
        o = side * s + Vector((0, 0, -0.3))
        t0 = 0.0
        while t0 < 0.95:
            t1 = min(1.0, t0 + random.uniform(0.25, 0.45))
            pa = a.lerp(b, t0) + o + Vector((0, 0, random.uniform(-0.6, 0.2)))
            pb = a.lerp(b, t1) + o + Vector((random.uniform(-0.5, 0.5), random.uniform(-0.6, 0.6), random.uniform(-0.9, 0.3)))
            brace(pa, pb, "pieu", 0.24)
            t0 = t1 + random.uniform(0.02, 0.1)
    for s in ():
        o = side * s + Vector((0, 0, -0.3))
        if s == 0.0:
            m = a.lerp(b, 0.45) + Vector((0, 0, -1.6))
            brace(a + o, m + o, "pieu", 0.24)
            brace(m + o + Vector((0.4, 0, 0.5)), b + o, "pieu", 0.24)
        else:
            brace(a + o, b + o + Vector((0, 0, random.uniform(-0.5, 0.3))), "pieu", 0.24)
    for k in range(9):                                 # pieux penchés
        t = random.uniform(0.1, 1.0)
        base = a.lerp(b, t) + side * random.uniform(-2.2, 2.2)
        base.z = H(base.x, base.y) - 0.4
        hgt = random.uniform(2.5, 6.5)
        lean = Vector((random.uniform(-1, 1), random.uniform(-1, 1), 0)).normalized() * random.uniform(0.6, 2.4)
        top = base + Vector((0, 0, hgt)) + lean
        brace(base, top, "pieu", 0.3)
    for k in range(30):                                # planches tombées sur la vase et dans l'eau
        p = a.lerp(b, random.uniform(0.3, 1.1)) + side * random.uniform(-4, 4) + Vector((random.uniform(-2, 2), 0, 0))
        p.z = max(H(p.x, p.y), -0.05) + 0.04
        B.box("bois_passerelle", tuple(p), (0.24, random.uniform(0.8, 3.5), 0.06),
              Matrix.Rotation(random.uniform(0, 6.3), 3, "Z") @ Matrix.Rotation(random.gauss(0, 0.15), 3, "X"))
    for k in range(16):                                # poutres et croix tombées
        t = random.uniform(0.0, 1.0)
        p = a.lerp(b, t) + side * random.uniform(-2.5, 2.5)
        zg = H(p.x, p.y)
        p.z = random.uniform(zg + 0.1, max(zg + 0.3, a.lerp(b, t).z))
        q = p + Vector((random.uniform(-3, 3), random.uniform(-2.5, 2.5), random.uniform(-1.5, 2.5)))
        plank_brace(p, q, Vector((0, 0, 0)), random.choice(["pieu", "bois_passerelle"]), 0.08, random.choice([0.2, 0.24, 0.3]))
    for k in range(5):                                 # morceaux de garde-corps
        t = random.uniform(0.1, 0.8)
        p = a.lerp(b, t) + side * (W / 2 + random.uniform(-0.3, 0.3))
        brace(p, p + Vector((random.uniform(-1.5, 1.5), random.uniform(-0.5, 0.5), random.uniform(0.3, 1.1))), "bois_passerelle", 0.1)


# ----------------------------------------------------------------------------
# Bâtiments
# ----------------------------------------------------------------------------
def xm(zx):
    """Position x (m) d'après la vue de face agrandie (pixels du zoom)."""
    return (zx / 1.6 - 597) / 13.2


def build_halls():
    zb = ZD
    lo, up = (0.95, 2.6), (5.0, 6.6)
    # --- halle A
    fa = [(xm(318), xm(350), *lo, "win", 2, 3), (xm(388), xm(420), *lo, "win", 2, 3), (xm(447), xm(480), *lo, "win", 2, 3),
          (xm(482), xm(505), *lo, "board"), (xm(560), xm(590), *lo, "win", 2, 3), (xm(593), xm(625), *lo, "win", 2, 3),
          (xm(628), xm(655), *lo, "win", 2, 3), (xm(722), xm(775), 0.02, 2.3, "door"),
          (xm(445), xm(475), *up, "win", 2, 3), (xm(480), xm(510), *up, "win", 2, 3), (xm(515), xm(545), *up, "win", 2, 3),
          (xm(650), xm(680), *up, "win", 2, 3), (xm(683), xm(713), *up, "win", 2, 3), (xm(716), xm(746), *up, "win", 2, 3),
          (xm(749), xm(775), *up, "win", 2, 3)]
    gable_w = [(10.5, 14.5, 0.02, 4.8, "barn"), (12.1, 13.1, 9.0, 10.0, "win")]
    back = [(XA0 + 3 + k * 4.2, XA0 + 4.4 + k * 4.2, 5.0, 6.4) for k in range(6)]
    mats_a = {k: IA_MATS.get(f, "rouge") for k, f in (("front", "facade_sud"), ("back", "facade_nord"), ("gw", "pignon_ouest"))}
    if not any(f in IA_MATS for f in ("facade_sud", "facade_nord", "pignon_ouest")):
        mats_a = "rouge"
    roof_a = [IA_MATS["toiture"]] if "toiture" in IA_MATS else ["toit_rouille", "toit_mixte"]
    gable_hall(XA0, XA1, Y0, Y1, zb, EAVE, RIDGE, mats_a, fa, roof_a,
               gable_w=gable_w, gable_e="skip", missing=0.03 if "toiture" not in IA_MATS else 0.0, back_open=back,
               int_off=99.0 if os.path.exists(os.path.join(TEX_IA, "tex_int_mur_sud.png")) else 10.0,
               roof_x1=COLLAPSE_X0, int_x1=COLLAPSE_X0 - 0.6, lining="ia",
               lining_x=(XA0 + EP_MUR + 0.03, COLLAPSE_X0))
    ROOF_A_MATS[:] = roof_a
    barn_doors(XA0, zb, IA_MATS.get("pignon_ouest", "rouge"))
    # intérieur visible par la grande porte : poteaux, fermes, établis et débris
    for xx in (XA0 + 3.2, XA0 + 6.6, XA0 + 9.6):
        for yy in (Y0 + 4.9, Y0 + 9.9):
            post(xx, yy, zb, zb + EAVE, "bois_gris", 0.22)
        brace((xx, Y0 + 0.2, zb + EAVE - 0.3), (xx, (Y0 + Y1) / 2, zb + RIDGE - 0.5), "bois_gris", 0.18)
        brace((xx, Y1 - 0.2, zb + EAVE - 0.3), (xx, (Y0 + Y1) / 2, zb + RIDGE - 0.5), "bois_gris", 0.18)
        B.aabb("bois_gris", xx - 0.1, xx + 0.1, Y0 + 0.2, Y1 - 0.2, zb + EAVE - 0.4, zb + EAVE - 0.2)
    etabli(XA0 + 2.0, XA0 + 6.0, Y0 + 1.3, Y0 + 2.2, zb)           # établi le long du mur sud (hors de la voie)
    for xx in (-22.0, -18.5, -15.0, -11.5):                          # fermes du reste de la halle A, pannes
        end_truss(xx, zb, RIDGE)
    pannes(XA0 + 0.2, XA1, zb, RIDGE)
    for k in range(18):                                   # planches tombées, de part et d'autre de la voie
        ya, yb = (Y0 + 0.8, VOIE[0] - 0.4) if k % 3 else (VOIE[1] + 0.4, Y1 - 0.8)
        p0 = Vector((random.uniform(XA0 + 0.6, XA0 + 9.5), random.uniform(ya, yb), zb + 0.08))
        p1 = p0 + Vector((random.uniform(-2, 2), random.uniform(-2, 2), random.uniform(0.0, 0.5)))
        p1.y = min(max(p1.y, ya), yb)
        p1.x = max(p1.x, XA0 + 0.5)                       # ne traverse pas le pignon
        plank_brace(p0, p1, Vector((0, 0, 0)), "bois_gris", 0.05, 0.18)
    # --- halle B
    fb = [(xm(993), xm(1063), 0.02, 2.4, "door_open"),          # grande porte ouverte : sortie sur le quai (xm(1097), xm(1115), *lo, "win", 1, 3),
          (xm(1140), xm(1163), *lo, "win", 2, 3), (xm(1210), xm(1228), *lo, "win", 1, 3),
          (xm(1005), xm(1035), *up, "win", 2, 3), (xm(1035), xm(1065), *up, "win", 2, 3), (xm(1065), xm(1095), *up, "win", 2, 3),
          (xm(1160), xm(1188), *up, "win", 2, 3), (xm(1188), xm(1216), *up, "win", 2, 3), (xm(1216), xm(1245), *up, "win", 2, 3),
          (xm(1285), xm(1313), *up, "win", 2, 3), (xm(1313), xm(1340), *up, "win", 2, 3), (xm(1340), xm(1368), *up, "win", 2, 3),
          (xm(1420), xm(1447), *up, "win", 2, 3), (xm(1447), xm(1474), *up, "win", 2, 3), (xm(1474), xm(1500), *up, "win", 2, 3),
          (17.5, 19.0, *lo, "win", 2, 3), (21.5, 23.0, *lo, "board")]
    back = [(XB0 + 2 + k * 4.0, XB0 + 3.4 + k * 4.0, 5.0, 6.4) for k in range(6)]
    mats_b = {"front": IA_MATS.get("b_facade_sud", "rouge"), "back": IA_MATS.get("b_facade_nord", "rouge")}
    if not any(f in IA_MATS for f in ("b_facade_sud", "b_facade_nord")):
        mats_b = "rouge"
    roof_b = [IA_MATS["b_toiture"]] if "b_toiture" in IA_MATS else ["toit_rouille", "toit_mixte"]
    gable_hall(XB0, XB1, Y0, Y1, zb, EAVE, RIDGE + 0.1, mats_b, fb, roof_b,
               gable_w="skip", gable_e="skip", missing=0.0 if "b_toiture" in IA_MATS else 0.025, back_open=back, int_off=99.0, lining="int_planches",
               lining_x=(XB0 + 0.05, XB1 - EP_MUR - 0.12))
    cloison_b_r(zb)
    for xx in (4.7, 8.3, 11.9, 15.5, 19.1, 22.7, 26.3):               # fermes et pannes de la halle B
        end_truss(xx, zb, RIDGE + 0.1)
    pannes(XB0 + 0.1, XB1 - 0.25, zb, RIDGE + 0.1)
    # --- bâtiment de droite : pignon face à l'eau, toit de tôle grise
    wf = Wall((0, Y0, zb), "y")
    eave_r, ridge_r = 9.0, 10.8
    big = (31.6, 36.05, 4.45, 7.2)                     # positions calées sur la texture peinte du pignon
    fr = [big, (32.5, 33.4, 8.95, 9.85), (32.05, 33.5, 0.02, 2.35), (34.4, 35.75, 0.02, 2.35)]
    wfx = Wall((0, Y0, zb), "x")
    m_rs = IA_MATS.get("r_pignon_sud", "rouge")
    m_re = IA_MATS.get("r_facade_est", "rouge")
    board_batten(wfx, XR0, XR1, 0.0, eave_r, m_rs, fr[:1] + fr[2:])
    D = EP_MUR + 0.03
    doublage(wfx, XR0 + 0.05, XR1 - D, 0.0, eave_r, "int_planches_r", fr[:1] + fr[2:], caps=(False, True))
    win_grid(wfx, *big, nx=6, ny=4, broken=0.3)
    plank_door(wfx, *fr[3], mat=m_rs if m_rs != "rouge" else "bois_gris")
    ym = (XR0 + XR1) / 2
    z = eave_r
    while z < ridge_r - 0.05:
        half = (XR1 - XR0) / 2 * (1 - (min(z + 0.12, ridge_r) - eave_r) / (ridge_r - eave_r)) - 0.06
        for a, b in _subtract(ym - half, ym + half, [(32.5, 33.4)] if 8.95 < z + 0.12 < 9.85 else []):
            B.aabb(m_rs, a, b, Y0 - 0.03, Y0, zb + z, zb + z + 0.12)
            B.aabb("int_planches_r", a + 0.05, b - 0.05, Y0 + EP_MUR, Y0 + EP_MUR + 0.03, zb + z, zb + z + 0.12)
        z += 0.12
    rives("y", Y0 - 0.06, Y0 - 0.03, XR0, XR1, zb + eave_r, zb + ridge_r, h=0.24, dz=-0.05)
    rives("y", Y0 + EP_MUR + 0.03, Y0 + EP_MUR + 0.06, XR0, XR1, zb + eave_r, zb + ridge_r, h=0.24, dz=-0.05)
    win_grid(wfx, *fr[1], nx=2, ny=2)
    we = Wall((XR1, 0, zb), "y", inward=1)
    ope = [(7.2, 10.0, 3.8, 6.05), (11.6, 14.9, 3.8, 6.05), (PLAN_Y - 2.0, PLAN_Y + 2.0, 0.02, 2.8)]
    board_batten(we, Y0, YR1, 0.0, eave_r, m_re, ope)
    doublage(we, Y0 + D, YR1 - D, 0.0, eave_r, "int_planches_r", ope, caps=(False, False))
    win_grid(we, 7.2, 10.0, 3.8, 6.05, nx=6, ny=4)
    win_grid(we, 11.6, 14.9, 3.8, 6.05, nx=7, ny=4, broken=0.4)
    porte_coulissante_est(zb)                          # sortie des véhicules vers la cale
    wbk = Wall((0, YR1, zb), "x", inward=-1)
    board_batten(wbk, XR0, XR1, 0.0, eave_r, "rouge")
    doublage(wbk, XR0 + 0.05, XR1 - D, 0.0, eave_r, "int_planches_r", caps=(False, True))
    z = eave_r                                         # triangle du pignon nord (fermait mal sous le toit)
    while z < ridge_r - 0.05:
        half = (XR1 - XR0) / 2 * (1 - (min(z + 0.12, ridge_r) - eave_r) / (ridge_r - eave_r)) - 0.06
        B.aabb("rouge", ym - half, ym + half, YR1, YR1 + 0.03, zb + z, zb + z + 0.12)
        B.aabb("int_planches_r", ym - half + 0.05, ym + half - 0.05, YR1 - EP_MUR - 0.03, YR1 - EP_MUR, zb + z, zb + z + 0.12)
        z += 0.12
    for xc, sx in ((XR1, -1), (XR0 + 0.05, 1)):        # poteaux d'angle
        for yc, sy in ((Y0, 1), (YR1, -1)):
            B.aabb("bois_gris", min(xc, xc + sx * (EP_MUR + 0.06)), max(xc, xc + sx * (EP_MUR + 0.06)),
                   min(yc, yc + sy * (EP_MUR + 0.06)), max(yc, yc + sy * (EP_MUR + 0.06)), zb, zb + eave_r)
    rives("y", YR1 + 0.03, YR1 + 0.06, XR0, XR1, zb + eave_r, zb + ridge_r, h=0.24, dz=-0.05)
    rives("y", YR1 - EP_MUR - 0.06, YR1 - EP_MUR - 0.03, XR0, XR1, zb + eave_r, zb + ridge_r, h=0.24, dz=-0.05)
    ov = 0.45
    xm_ = (XR0 + XR1) / 2
    for (pa, pb, pc, pd) in (((XR0 - ov, Y0 - ov, zb + eave_r - 0.2), (XR0 - ov, YR1 + ov, zb + eave_r - 0.2),
                              (xm_, Y0 - ov, zb + ridge_r), (xm_, YR1 + ov, zb + ridge_r)),
                             ((XR1 + ov, YR1 + ov, zb + eave_r - 0.2), (XR1 + ov, Y0 - ov, zb + eave_r - 0.2),
                              (xm_, YR1 + ov, zb + ridge_r), (xm_, Y0 - ov, zb + ridge_r))):
        roof_sheets(pa, pb, pc, pd, [IA_MATS["r_toiture"]] if "r_toiture" in IA_MATS else ["toit_bleu", "toit_mixte"],
                    0.0 if "r_toiture" in IA_MATS else 0.01)
    for sgn in (-1, 1):
        brace((xm_ + sgn * (XR1 - XR0) / 2 + sgn * ov, Y0 - ov, zb + eave_r - 0.2), (xm_, Y0 - ov, zb + ridge_r + 0.02),
              "cadre_blanc", 0.12)
    sl = (ridge_r - eave_r + 0.2) / ((XR1 - XR0) / 2 + ov)            # closoir sous la tôle, mur est
    ztop = zb + eave_r - 0.2 + sl * (0.17 + ov) - 0.025
    B.box("bois_gris", (XR1 - 0.17, (Y0 + YR1) / 2, ztop - 0.06 / math.cos(math.atan(sl))), (0.62, YR1 - Y0 + 2 * ov, 0.12),
          Matrix.Rotation(math.atan(sl), 3, "Y"))
    # --- lanterneau / édicule sur la halle B, côté arrière
    sx0, sx1, sy0, sy1 = 24.4, 30.5, 16.0, 21.0
    for (x0, x1, y0, y1) in ((sx0, sx1, sy0, sy0 + 0.03), (sx0, sx1, sy1 - 0.03, sy1), (sx0, sx0 + 0.03, sy0, sy1),
                             (sx1 - 0.03, sx1, sy0, sy1)):
        B.aabb("rouge", x0, x1, y0, y1, zb + EAVE + 1.0, zb + 9.7)
    win_grid(Wall((0, sy0, zb), "x"), 25.6, 27.0, 7.9, 9.2, nx=2, ny=2)
    win_grid(Wall((0, sy0, zb), "x"), 28.0, 29.4, 7.9, 9.2, nx=2, ny=2, broken=0.6)
    roof_sheets((sx0 - 0.4, sy0 - 0.4, zb + 9.6), (sx1 + 0.4, sy0 - 0.4, zb + 9.6), (sx0 - 0.4, (sy0 + sy1) / 2, zb + 11.0),
                (sx1 + 0.4, (sy0 + sy1) / 2, zb + 11.0), ["toit_rouille"], 0.05)
    roof_sheets((sx1 + 0.4, sy1 + 0.4, zb + 9.6), (sx0 - 0.4, sy1 + 0.4, zb + 9.6), (sx1 + 0.4, (sy0 + sy1) / 2, zb + 11.0),
                (sx0 - 0.4, (sy0 + sy1) / 2, zb + 11.0), ["toit_rouille"], 0.05)


def cloison_b_r(zb):
    """Pignon est de la halle B, entre la halle et le bâtiment de la cheminée : mur épais jusqu'au toit, avec une
    grande baie de passage (on traverse la halle B pour ressortir par le bâtiment de la cheminée)."""
    xp = XB1 - 0.05                                     # parement côté cheminée ; l'autre à EP_MUR vers la halle
    wc = Wall((xp, 0, zb), "y", inward=1)
    baie = [(PLAN_Y - 2.0, PLAN_Y + 2.0, 0.02, 4.0)]      # passage des véhicules, dans le plan de jeu
    plank_wall(wc, Y0, Y1, 0.0, EAVE, "int_planches_r", baie, plank=0.26, gap=0.004, thick=0.025)
    doublage(wc, Y0 + 0.05, Y1 - 0.05, 0.0, EAVE, "int_planches", baie, caps=(True, True))
    ym = (Y0 + Y1) / 2
    ridge = RIDGE + 0.1
    z = EAVE
    while z < ridge - 0.05:                               # triangle jusqu'au faîtage, deux parements
        half = (Y1 - Y0) / 2 * (1 - (min(z + 0.2, ridge) - EAVE) / (ridge - EAVE))
        B.aabb("int_planches_r" if z < 8.8 else "rouge", xp - 0.03, xp, ym - half, ym + half, zb + z, zb + z + 0.2)
        B.aabb("int_planches", xp - EP_MUR - 0.03, xp - EP_MUR, ym - half, ym + half, zb + z, zb + z + 0.2)
        z += 0.2
    rives("x", xp, xp + 0.03, Y0, Y1, zb + EAVE, zb + ridge, dz=0.0)
    rives("x", xp - EP_MUR - 0.06, xp - EP_MUR - 0.03, Y0, Y1, zb + EAVE, zb + ridge, dz=0.0)
    for yy in (PLAN_Y - 2.12, PLAN_Y + 2.12):            # poteaux de la baie, linteau, aisseliers
        post(xp - EP_MUR / 2, yy, zb, zb + 4.3, "bois_gris", 0.22)
        sg = 1 if yy < PLAN_Y else -1
        brace((xp - EP_MUR / 2, yy, zb + 3.3), (xp - EP_MUR / 2, yy + sg * 0.75, zb + 4.02), "bois_gris", 0.12)
    B.aabb("bois_gris", xp - EP_MUR - 0.06, xp + 0.03, PLAN_Y - 2.3, PLAN_Y + 2.3, zb + 4.0, zb + 4.32)


def barn_doors(xg, zb, mat="rouge"):
    """Grandes portes coulissantes du pignon ouest (ouvertes), rail et linteau."""
    wg = Wall((xg, 0, zb), "y", inward=-1)
    for (a, b) in ((6.6, 10.4), (14.6, 18.4)):
        pu = a
        while pu < b - 0.01:
            pw = min(0.3, b - pu)
            wg.box(mat, pu + pw / 2, -0.12, 2.45, pw - 0.01, 0.04, 4.9)
            pu += pw
        for zz in (0.4, 2.45, 4.5):
            wg.box(mat, (a + b) / 2, -0.16, zz, b - a - 0.05, 0.04, 0.16)
        L = math.hypot(b - a - 0.3, 4.0)
        wg.box(mat, (a + b) / 2, -0.17, 2.45, L, 0.04, 0.15, roll=math.atan2(4.0, b - a - 0.3) * (1 if a < 12 else -1))
    wg.box("pieu", 12.5, -0.2, 5.0, 12.5, 0.1, 0.12)                 # rail
    wg.box("bois_gris", 12.5, -0.06, 4.9, 4.4, 0.12, 0.22)           # linteau


def end_truss(x, z0, ridge, mat="bois_gris", broken=None, rnd=None):
    """Ferme de bout : entrait, arbalétriers, poinçon, contrefiches. broken : "S" ou "N" (arbalétrier rompu)."""
    ym = (Y0 + Y1) / 2
    ze, zr = z0 + EAVE - 0.1, z0 + ridge - 0.38
    B.aabb(mat, x - 0.1, x + 0.1, Y0 + 0.05, Y1 - 0.05, ze - 0.24, ze)
    for yw, side in ((Y0 + 0.1, "S"), (Y1 - 0.1, "N")):
        if broken == side:
            mid = Vector((x, yw, ze)).lerp(Vector((x, ym, zr)), 0.45)
            brace((x, yw, ze), mid, mat, 0.2)
            brace(mid, mid + Vector((rnd.uniform(-0.4, 0.4), (ym - yw) * 0.15, -rnd.uniform(1.8, 3.0))), mat, 0.2)
        else:
            brace((x, yw, ze), (x, ym, zr), mat, 0.2)
    post(x, ym, ze - 0.2, zr, mat, 0.18)
    for sgn in (-1, 1):
        if broken != ("S" if sgn < 0 else "N"):
            brace((x, ym, ze), (x, ym + sgn * (ym - Y0) * 0.55, ze + (zr - ze) * 0.45), mat, 0.12)


def build_collapsed():
    """Partie C, entre les halles A et B : murs pleine hauteur et toit, sauf un trou de 4,4 m (TROU). Par le trou on
    voit la charpente restée en place, en partie cassée (un arbalétrier rompu, une panne brisée, une tombée) ; les
    tôles manquantes sont en bas, sur le plancher, sous le trou. Le reste est intact."""
    zb = ZD
    rnd = random.Random(77)
    ym = (Y0 + Y1) / 2
    hx0, hx1 = TROU
    # --- murs : bardage pleine hauteur, doublage, porte ouverte sur le quai, fenêtre condamnée
    wf = Wall((0, Y0, zb), "x")
    ops = [(xm(805), xm(850), 0.02, 2.3), (xm(893), xm(950), 0.95, 2.6)]
    board_batten(wf, XC0, XC1, 0.0, EAVE, "rouge", ops)
    doublage(wf, XC0, XC1 - 0.05, 0.0, EAVE, "int_planches", ops, caps=(False, False))
    open_door(wf, *ops[0], mat="bois_gris", angle=2.3)
    win_grid(wf, *ops[1], boarded=True)
    wb = Wall((0, Y1, zb), "x", inward=-1)
    board_batten(wb, XC0, XC1, 0.0, EAVE, "rouge")
    doublage(wb, XC0, XC1 - 0.05, 0.0, EAVE, "int_planches", caps=(False, False))
    # --- toit : deux morceaux de part et d'autre du trou ; côté nord, seul le bas reste au-dessus du trou
    mats = [IA_MATS["toiture_c"]] if "toiture_c" in IA_MATS else ["toit_rouille", "toit_mixte"]
    ov = 0.5
    zr, ze = zb + RIDGE, zb + EAVE - 0.25
    yf, yb = Y0 - ov, Y1 + ov
    xe1 = XB0 - 0.5                                           # le toit de B commence ici
    for a, b in ((XC0, hx0), (hx1, xe1)):
        roof_sheets((a, yf, ze), (b, yf, ze), (a, ym, zr), (b, ym, zr), mats, 0.0)
        roof_sheets((b, yb, ze), (a, yb, ze), (b, ym, zr), (a, ym, zr), mats, 0.0)
        ridge_cap(a, b, ym, zr, math.atan((RIDGE - EAVE + 0.25) / ((Y1 - Y0) / 2 + ov)), mats[0])
    half = 0.45                                               # côté nord : le bas du pan tient encore
    ymid = yb + (ym - yb) * half
    roof_sheets((hx1, yb, ze), (hx0, yb, ze), (hx1, ymid, ze + (zr - ze) * half), (hx0, ymid, ze + (zr - ze) * half),
                mats, 0.0)
    for y in (yf, yb):
        B.aabb("bois_gris", XC0, xe1, y - 0.03, y + 0.03, ze - 0.2, ze)
    closoir(XC0, xe1, Y0, Y1, zb, EAVE, RIDGE, ov)
    # --- charpente visible par le trou
    def roof_z(y):
        return zb + EAVE - 0.1 + (RIDGE - EAVE) * (1 - abs(y - ym) / (ym - Y0)) - 0.12
    end_truss(XC0 + 0.1, zb, RIDGE)
    end_truss(-3.8, zb, RIDGE, broken="S", rnd=rnd)          # arbalétrier sud rompu, qui pend
    end_truss(-1.0, zb, RIDGE)
    end_truss(XB0 + 0.15, zb, RIDGE + 0.1)
    zrb = zb + RIDGE - 0.3
    # faîtage rompu au-dessus du trou (dans le plan de jeu : on passe entre les deux bouts) ; le morceau du milieu
    # est tombé côté nord, hors de la voie
    brace((XC0 - 0.2, ym, zrb), (hx0 + 0.55, ym + 0.03, zrb - 0.14), "bois_gris", 0.22)
    brace((hx1 - 0.5, ym - 0.03, zrb - 0.1), (XB0 + 0.3, ym, zrb), "bois_gris", 0.22)
    for xe, sg in ((hx0 + 0.55, 1), (hx1 - 0.5, -1)):          # bouts éclatés
        for k in range(3):
            B.box("bois_gris", (xe + sg * rnd.uniform(0.02, 0.12), ym + rnd.uniform(-0.07, 0.07), zrb - 0.12 + rnd.uniform(-0.06, 0.06)),
                  (rnd.uniform(0.15, 0.35), 0.05, 0.06), Matrix.Rotation(rnd.uniform(-0.4, 0.4), 3, "Y"))
    brace((hx0 + 0.3, VOIE[1] + 1.6, zb + 0.13), (hx1 - 0.2, VOIE[1] + 2.9, zb + 0.13), "bois_gris", 0.22)
    # échelle clouée sur la ferme rompue (entrait puis poinçon) : du plancher jusqu'au-dessus du faîtage
    echelle(-3.8 + 0.155, zb, zb + RIDGE + 0.5, "bois_gris")
    for zz in (zb + EAVE - 0.22, zb + EAVE + 1.6, zb + EAVE + 3.4):
        B.aabb("bois_gris", -3.71, -3.59, PLAN_Y - 0.33, PLAN_Y + 0.33, zz - 0.07, zz + 0.07)     # tasseaux cloués
    for j, f in enumerate((0.2, 0.42, 0.64, 0.86)):           # pannes du pan sud, dans le trou
        y = ym - (ym - Y0) * (1 - f)
        z = roof_z(y)
        if j == 1:                                            # brisée au milieu, les deux bouts pendent
            brace((hx0 - 0.3, y, z), (-3.9, y + 0.1, z - 1.3), "bois_gris", 0.13)
            brace((hx1 + 0.3, y, z), (-3.6, y - 0.1, z - 0.9), "bois_gris", 0.13)
        elif j == 2:                                          # décrochée d'un côté, l'autre bout au sol
            brace((hx1 + 0.3, y, z), (hx0 + 0.6, min(y + 1.6, VOIE[0] - 0.1), zb + 0.12), "bois_gris", 0.13)
        else:
            brace((hx0 - 0.3, y, z), (hx1 + 0.3, y, z), "bois_gris", 0.13)
    pannes(XC0, hx0 - 0.3, zb, RIDGE, faitage=False)          # pannes hors du trou
    pannes(hx1 + 0.3, XB0, zb, RIDGE, faitage=False)
    for f in (0.62, 0.84):                                    # pannes du haut du pan nord
        y = ym + (ym - Y0) * (1 - f)
        brace((hx0 - 0.3, y, roof_z(y)), (hx1 + 0.3, y, roof_z(y)), "bois_gris", 0.13)
    for x in (-5.3, -2.4):                                    # deux chevrons encore cloués (le haut est parti)
        brace((x, Y0 + 0.1, zb + EAVE - 0.05), (x, ym - 1.3, roof_z(ym - 1.3) + 0.08), "bois_gris", 0.1)
    # --- bords du trou : tôles pliées qui pendent
    for k, (x, side) in enumerate(((hx0 + 0.1, 1), (hx1 - 0.9, -1), (hx0 + 1.0, 1))):
        y = ym - (ym - Y0) * rnd.uniform(0.25, 0.7)
        p0 = Vector((x, y, roof_z(y) + 0.14))
        d = Vector((side * 0.3, rnd.uniform(-0.2, 0.2), -rnd.uniform(1.0, 1.6)))
        corrugated(f"tole_bord_trou_{k}", p0, p0 + Vector((0.84, 0, 0)), p0 + d, p0 + d + Vector((0.84, 0, 0.05)),
                   "tole_rouille_forte", sag=0.08)
    # --- les tôles tombées, sous le trou
    for k in range(9):                                        # de part et d'autre de la voie (plan de jeu libre)
        x = rnd.uniform(hx0 - 0.5, hx1 + 0.5)
        ang = rnd.choice((0.0, math.pi / 2)) + rnd.gauss(0, 0.3)
        u = Vector((math.cos(ang), math.sin(ang), 0))
        v = Vector((-math.sin(ang), math.cos(ang), 0))
        L = rnd.uniform(1.8, 2.8)
        ext = abs(v.y) * L / 2 + abs(u.y) * 0.42 + 0.1
        y = (rnd.uniform(Y0 + 0.4 + ext, VOIE[0] - ext) if k % 3 != 2 else
             rnd.uniform(VOIE[1] + ext, Y1 - 0.4 - ext))
        c = Vector((x, y, zb + 0.03 + 0.02 * (k % 4)))
        p00, p10 = c - v * L / 2 - u * 0.42, c - v * L / 2 + u * 0.42
        p01, p11 = c + v * L / 2 - u * 0.42, c + v * L / 2 + u * 0.42
        if k % 3 == 0:
            p01 += Vector((0, 0, 0.35))
            p11 += Vector((0, 0, 0.35))
        corrugated(f"tole_tombee_{k}", p00, p10, p01, p11, rnd.choice(["tole_rouille_forte", "toit_rouille"]),
                   sag=rnd.uniform(0.0, 0.1))
    for k, x in enumerate((-5.4, -2.6)):                      # deux appuyées contre le mur sud
        foot = Vector((x, Y0 + EP_MUR + 1.2, zb + 0.02))
        top = Vector((x + 0.2, Y0 + EP_MUR + 0.15, zb + 2.5))
        corrugated(f"tole_appuyee_{k}", foot, foot + Vector((0.84, 0, 0)), top, top + Vector((0.84, 0, 0)),
                   "tole_rouille_forte", sag=0.05)
    for k in range(4):                                        # quelques bouts de bois
        B.box("bois_gris", (rnd.uniform(hx0, hx1), rnd.uniform(Y0 + 1.5, VOIE[0] - 1.2), zb + 0.07),
              (0.12, rnd.uniform(0.9, 2.2), 0.1), Matrix.Rotation(rnd.uniform(0, 6.3), 3, "Z"))


# ----------------------------------------------------------------------------
# Parcours de jeu (coupe A) : pont, cale, porche, auvent, échelles de profil, trappes, passerelle sous le quai
# ----------------------------------------------------------------------------
def echelle(x, z0, z1, mat="bois_gris", y=None, larg=0.46, pas=0.3, fer=False):
    """Échelle de profil : montants à y ± larg/2, barreaux le long de y. La caméra la voit de côté ; on y grimpe
    sans quitter le plan de jeu (jamais d'échelle face à la caméra)."""
    y = PLAN_Y if y is None else y
    d, t = (0.07, 0.025) if fer else (0.1, 0.065)
    for s in (-1, 1):
        B.aabb(mat, x - d / 2, x + d / 2, y + s * larg / 2 - t / 2, y + s * larg / 2 + t / 2, z0, z1)
    z = z0 + pas * 0.9
    while z < z1 - 0.25:
        if fer:
            B.cyl(mat, (x, y, z), 0.016, larg, Matrix.Rotation(math.pi / 2, 3, "X"), seg=6)
        else:
            B.aabb(mat, x - 0.035, x + 0.035, y - larg / 2 - 0.02, y + larg / 2 + 0.02, z - 0.025, z + 0.025)
        z += pas


def crinoline(x, z0, z1, cote=1, y=None, larg=0.46, r=0.36, mat="fer"):
    """Crinoline (cage de protection) d'une échelle de fer : arceaux tous les 0,9 m, cinq lisses verticales."""
    y = PLAN_Y if y is None else y
    c = Vector((x + cote * r, y))
    R = math.hypot(r, larg / 2)
    a0 = math.atan2(larg / 2, -cote * r)
    a1 = math.atan2(-larg / 2, -cote * r)
    span = -((a0 - a1) % (2 * math.pi)) if cote > 0 else (a1 - a0) % (2 * math.pi)     # par le côté opposé au mur
    pts = [c + R * Vector((math.cos(a0 + span * k / 8), math.sin(a0 + span * k / 8))) for k in range(9)]
    z = z0
    while z <= z1 + 0.01:
        for p, q in zip(pts, pts[1:]):
            brace((p.x, p.y, z), (q.x, q.y, z), mat, 0.035)
        z += 0.9
    for k in (1, 3, 4, 5, 7):
        p = pts[k]
        B.aabb(mat, p.x - 0.02, p.x + 0.02, p.y - 0.02, p.y + 0.02, z0, z1)


def pattes(x_mur, x, zs, y=None, larg=0.46, mat="fer"):
    """Pattes de fixation d'une échelle de fer au mur."""
    y = PLAN_Y if y is None else y
    a, b = min(x_mur, x), max(x_mur, x)
    for z in zs:
        for s in (-1, 1):
            B.aabb(mat, a, b, y + s * larg / 2 - 0.015, y + s * larg / 2 + 0.015, z - 0.03, z + 0.03)


def porche_ouest(zb):
    """Porche sur la grande porte du pignon ouest : deux poteaux hors de la voie, sablière, chevrons, tôle. Une
    échelle de bois monte du quai au porche ; une échelle de fer fixée au pignon monte du porche au faîtage."""
    x1 = XA0 - 0.04
    x0 = XA0 - 1.65
    ya, yb = PLAN_Y - 2.65, PLAN_Y + 2.65
    zw, zo = zb + 5.62, zb + 5.38                       # dessus de la charpente au mur / au bord
    for y in (ya + 0.12, yb - 0.12):
        post(x0 + 0.1, y, zb, zo - 0.22, "bois_gris", 0.2)
        brace((x0 + 0.1, y, zo - 1.0), (x0 + 0.1, y + (0.75 if y < PLAN_Y else -0.75), zo - 0.3), "bois_gris", 0.1)
        B.aabb("fer", x0 + 0.0, x0 + 0.2, y - 0.12, y + 0.12, zb, zb + 0.05)         # sabot
    B.aabb("bois_gris", x0, x0 + 0.2, ya, yb, zo - 0.44, zo - 0.2)                # sablière
    B.aabb("bois_gris", x1 - 0.14, x1, ya, yb, zw - 0.3, zw - 0.1)                # lambourde contre le pignon
    for y in (ya + 0.1, PLAN_Y - 1.3, PLAN_Y, PLAN_Y + 1.3, yb - 0.1):          # chevrons
        brace((x0 - 0.15, y, zo - 0.13), (x1, y, zw - 0.05), "bois_gris", 0.1)
    roof_sheets((x0 - 0.2, yb + 0.15, zo), (x0 - 0.2, ya - 0.15, zo), (x1, yb + 0.15, zw), (x1, ya - 0.15, zw),
                ["toit_rouille", "toit_mixte"], 0.0)
    B.aabb("bois_gris", x0 - 0.25, x0 - 0.19, ya - 0.15, yb + 0.15, zo - 0.16, zo + 0.04)   # planche de rive
    echelle(x0 - 0.31, zb, zo + 1.0, "bois_gris")                                  # quai -> porche
    xl = XA0 - 0.75                                                                 # porche -> faîtage
    zp = zo + (zw - zo) * (xl - (x0 - 0.2)) / (x1 - (x0 - 0.2)) + 0.03
    echelle(xl, zp, zb + RIDGE + 1.0, "fer", fer=True)
    pattes(XA0 - 0.03, xl, (zb + 7.0, zb + 8.6, zb + 10.4, zb + 11.0))


def porte_coulissante_est(zb):
    """Façade est de la chaufferie : porte coulissante de 4 m (sortie des véhicules vers la cale), poussée sur le
    côté (le vantail cache l'ancienne porte peinte) ; auvent assez bas pour qu'on y saute depuis le quai, d'où
    part l'échelle à crinoline qui monte au toit."""
    x = XR1
    ya, yb = PLAN_Y - 2.0, PLAN_Y + 2.0
    v0, v1 = ya - 4.05, ya + 0.1                        # vantail ouvert
    u = v0
    while u < v1 - 0.01:
        B.aabb("bois_gris", x + 0.07, x + 0.11, u + 0.004, u + 0.196, zb + 0.05, zb + 2.84)
        u += 0.2
    for zz in (zb + 0.35, zb + 1.45, zb + 2.55):
        B.aabb("bois_gris", x + 0.11, x + 0.16, v0 + 0.05, v1 - 0.05, zz - 0.08, zz + 0.08)
    L = math.hypot(v1 - v0 - 0.3, 2.2)
    B.box("bois_gris", (x + 0.135, (v0 + v1) / 2, zb + 1.45), (0.04, L, 0.15),
          Matrix.Rotation(math.atan2(2.2, v1 - v0 - 0.3), 3, "X"))
    B.aabb("fer", x + 0.02, x + 0.17, v0 - 0.2, yb + 0.25, zb + 2.86, zb + 2.93)   # rail
    for uu in (v0 + 0.45, v1 - 0.45):                                              # galets
        B.cyl("fer", (x + 0.09, uu, zb + 2.895), 0.07, 0.05, Matrix.Rotation(math.pi / 2, 3, "Y"), seg=10)
    B.aabb("fer", x + 0.12, x + 0.2, v0 + 0.1, v0 + 0.22, zb, zb + 0.16)            # butée
    # auvent sur la porte : chevrons, tôle, tirants de fer accrochés au mur entre les fenêtres
    a, b = ya - 0.35, yb + 0.75
    zw, zo = zb + 3.12, zb + 2.99
    B.aabb("bois_gris", x, x + 0.12, a, b, zw - 0.17, zw - 0.02)                  # lambourde, au-dessus du rail
    for y in (a + 0.08, PLAN_Y - 0.9, PLAN_Y, PLAN_Y + 0.9, b - 0.08):
        brace((x, y, zw - 0.06), (x + 1.08, y, zo - 0.08), "bois_gris", 0.09)
    B.aabb("bois_gris", x + 1.06, x + 1.12, a - 0.05, b + 0.05, zo - 0.16, zo + 0.03)   # planche de rive
    roof_sheets((x + 1.15, b + 0.05, zo), (x + 1.15, a - 0.05, zo), (x, b + 0.05, zw), (x, a - 0.05, zw),
                ["toit_rouille"], 0.0)
    for y in (a + 0.08, b - 0.08):
        brace((x + 1.06, y, zo - 0.02), (x + 0.02, y, zb + 4.6), "fer", 0.03)
    # échelle à crinoline : de l'auvent (3,1 m) au toit, 1,1 m au-dessus de la rive
    xl = x + 0.65
    zp = zw + (zo - zw) * 0.65 / 1.15 + 0.04
    zt = zb + 8.8 + 1.1
    echelle(xl, zp, zt, "fer", fer=True)
    crinoline(xl, zp + 2.2, zt - 0.1, cote=1)
    pattes(x - 0.02, xl, (zb + 3.4, zb + 6.6, zb + 8.3))


def pont_chevalets():
    """Pont sur chevalets (accès ouest, dans le plan de jeu), à plat au niveau du quai : palées de quatre pieux,
    chapeaux, croix dans les travées extérieures seulement (le dessous reste libre dans le plan), cinq longerons,
    platelage, chasse-roues, garde-corps, culée en caisson de bois."""
    yb0, yb1 = PLAN_Y - LARG_VOIE / 2, PLAN_Y + LARG_VOIE / 2
    zc = ZD - 0.68                                       # tête des pieux
    rnd = random.Random(31)
    xb = [XQ0 - 3.1 * k for k in range(1, 6)]           # quatre palées, la cinquième est la culée (PONT_X0)
    ys = (PLAN_Y - 2.0, PLAN_Y - 0.8, PLAN_Y + 0.8, PLAN_Y + 2.0)
    for i, x in enumerate(xb[:-1]):
        for y in ys:
            pile(x, y, zc, 0.15)
        B.aabb("pieu", x - 0.17, x + 0.17, yb0 - 0.25, yb1 + 0.25, zc, zc + 0.3)        # chapeau
        for y in ys:
            bolt((x + 0.19, y, zc + 0.15), "X", 0.035)
        zlo = max(H(x, ys[0]), H(x, ys[-1])) + 0.5
        if zc - 0.5 - zlo > 1.2:
            xbrace((x, ys[0]), (x, ys[1]), zlo, zc - 0.45, Vector((0.22, 0, 0)))
            xbrace((x, ys[2]), (x, ys[3]), zlo, zc - 0.45, Vector((0.22, 0, 0)))
        xn = xb[i + 1]
        zlo2 = max(zlo, H(xn, ys[0]) + 0.5)
        if i % 2 == 0 and i + 1 < len(xb) - 1 and zc - 0.5 - zlo2 > 1.2:
            xbrace((x, ys[0]), (xn, ys[0]), zlo2, zc - 0.45, Vector((0, -0.22, 0)))
            xbrace((x, ys[3]), (xn, ys[3]), zlo2, zc - 0.45, Vector((0, 0.22, 0)))
    # chevêtre boulonné aux pieux de rive du quai, culée
    B.aabb("pieu", XQ0 - 0.3, XQ0 + 0.02, yb0 - 0.2, yb1 + 0.2, zc, zc + 0.3)
    xc = xb[-1]
    zbas = H(xc, PLAN_Y) - 0.5
    z = min(zbas, zc - 0.3)
    while z < ZD - 0.08 - 0.05:                          # caisson : rondins couchés, face et murs en retour
        h = min(0.3, ZD - 0.08 - z)
        B.aabb("pieu", xc - 0.3, xc, yb0 - 0.4, yb1 + 0.4, z, z + h - 0.01)
        for y in (yb0 - 0.4, yb1 + 0.1):
            B.aabb("pieu", xc - 3.2, xc - 0.3, y, y + 0.3, z, z + h - 0.01)
        z += h
    for y in (yb0 - 0.25, yb1 + 0.25):
        pile(xc + 0.1, y, ZD - 0.1, 0.16, extras=False)
    # longerons, platelage, chasse-roues, garde-corps
    for y in (yb0 + 0.3, PLAN_Y - 1.0, PLAN_Y, PLAN_Y + 1.0, yb1 - 0.3):
        B.aabb("pieu", xc - 3.1, XQ0 - 0.02, y - 0.1, y + 0.1, ZD - 0.38, ZD - 0.08)
    x = xc - 3.2
    while x < XQ0 - 0.01:
        w = min(rnd.uniform(0.22, 0.27), XQ0 - x)
        B.box("bois_quai", (x + w / 2, PLAN_Y + rnd.gauss(0, 0.03), ZD - 0.04 + rnd.gauss(0, 0.005)),
              (w - 0.012, LARG_VOIE + rnd.uniform(-0.05, 0.08), 0.08), Matrix.Rotation(rnd.gauss(0, 0.004), 3, "Z"))
        x += w
    for y, s in ((yb0 + 0.12, 1), (yb1 - 0.12, -1)):
        B.aabb("bois_gris", xc - 3.2, XQ0, y - 0.11, y + 0.11, ZD + 0.06, ZD + 0.26)          # chasse-roue
        xx = xc - 2.9
        while xx < XQ0:
            B.aabb("bois_gris", xx - 0.12, xx + 0.12, y - 0.1, y + 0.1, ZD, ZD + 0.06)        # cales
            xx += 1.4
        rail2((xc - 3.2, y - s * 0.08), (XQ0, y - s * 0.08), ZD + 0.2, step=3.1, missing=0.02)


def cale_halage():
    """Cale de halage (sortie est, dans le plan de jeu) : plan incliné à 15 % du quai jusqu'au banc de sable,
    platelage sur longerons et palées, deux rails de halage encastrés, chasse-roues ; treuil en tête, hors de la
    voie."""
    a = math.atan(PENTE_CALE)
    R = Matrix.Rotation(a, 3, "Y")
    t = Vector((math.cos(a), 0, -math.sin(a)))           # le long de la pente
    n = Vector((math.sin(a), 0, math.cos(a)))            # normale
    yb0, yb1 = PLAN_Y - LARG_VOIE / 2, PLAN_Y + LARG_VOIE / 2
    rnd = random.Random(37)
    p0 = Vector((XQ1, PLAN_Y, ZD))
    Ltot = (CALE_X1 - XQ1) / math.cos(a)

    def zdeck(x):
        return ZD - PENTE_CALE * (x - XQ1)
    s = 0.0
    while s < Ltot - 0.01:                               # platelage
        w = min(rnd.uniform(0.22, 0.27), Ltot - s)
        c = p0 + t * (s + w / 2) - n * 0.04
        c.y += rnd.gauss(0, 0.03)
        B.box("bois_quai", tuple(c), (w - 0.012, LARG_VOIE + rnd.uniform(-0.05, 0.08), 0.08),
              R @ Matrix.Rotation(rnd.gauss(0, 0.004), 3, "Z"))
        s += w
    mid = p0 + t * (Ltot / 2)
    for y in (yb0 + 0.3, PLAN_Y - 1.0, PLAN_Y, PLAN_Y + 1.0, yb1 - 0.3):           # longerons
        c = mid - n * 0.23
        B.box("pieu", (c.x, y, c.z), (Ltot + 0.3, 0.2, 0.3), R)
    for y in (PLAN_Y - 1.1, PLAN_Y + 1.1):                                          # rails de halage
        c = mid + n * 0.005
        B.box("fer", (c.x, y, c.z), (Ltot, 0.07, 0.03), R)
    for y in (yb0 + 0.12, yb1 - 0.12):                                              # chasse-roues
        c = mid + n * 0.1
        B.box("bois_gris", (c.x, y, c.z), (Ltot, 0.22, 0.2), R)
    x = XQ1 + 1.6
    while x < CALE_X1 - 0.5:                                                         # palées
        zt = zdeck(x) - 0.38 - 0.3 * 1.0
        if zt > 2.6 and zt - H(x, PLAN_Y) > 1.0:            # pieux (plus bas, la croûte de balanes passerait au travers)
            for y in (PLAN_Y - 2.0, PLAN_Y - 0.8, PLAN_Y + 0.8, PLAN_Y + 2.0):
                pile(x, y, zt, 0.15)
            B.aabb("pieu", x - 0.17, x + 0.17, yb0 - 0.25, yb1 + 0.25, zt, zt + 0.32)
            zlo = H(x, PLAN_Y) + 0.5
            if zt - 0.5 - zlo > 1.2:
                xbrace((x, PLAN_Y - 2.0), (x, PLAN_Y - 0.8), zlo, zt - 0.45, Vector((0.22, 0, 0)))
                xbrace((x, PLAN_Y + 0.8), (x, PLAN_Y + 2.0), zlo, zt - 0.45, Vector((0.22, 0, 0)))
        else:                                                    # potelets courts et chapeau, ou traverse sur le sable
            zg = H(x, PLAN_Y) - 0.4
            if zt - zg > 0.5:
                for y in (PLAN_Y - 2.0, PLAN_Y - 0.8, PLAN_Y + 0.8, PLAN_Y + 2.0):
                    B.aabb("pieu_v", x - 0.13, x + 0.13, y - 0.13, y + 0.13, zg, zt)
                B.aabb("pieu", x - 0.17, x + 0.17, yb0 - 0.25, yb1 + 0.25, zt, zt + 0.32)
            else:
                B.aabb("pieu", x - 0.15, x + 0.15, yb0 - 0.15, yb1 + 0.15, min(zg, zt), zt + 0.32)
        x += 3.4
    B.aabb("pieu", CALE_X1 - 0.3, CALE_X1 + 0.1, yb0 - 0.2, yb1 + 0.2, H(CALE_X1, PLAN_Y) - 0.6, 1.0 - 0.05)   # seuil
    # treuil en tête de cale, sur le quai est, hors de la voie
    tx, ty = XR1 + 1.45, VOIE[1] + 2.0
    for y in (ty - 0.85, ty + 0.85):
        B.aabb("pieu", tx - 0.6, tx + 0.6, y - 0.12, y + 0.12, ZD, ZD + 0.14)           # semelles
        B.box("pieu", (tx, y, ZD + 0.6), (0.9, 0.1, 1.0))                               # flasques
    B.cyl("fer", (tx, ty, ZD + 0.82), 0.24, 1.6, Matrix.Rotation(math.pi / 2, 3, "X"), seg=14)     # tambour
    B.cyl("pieu", (tx, ty, ZD + 0.82), 0.3, 1.2, Matrix.Rotation(math.pi / 2, 3, "X"), seg=14)     # câble enroulé
    B.cyl("fer", (tx, ty + 0.98, ZD + 0.82), 0.5, 0.05, Matrix.Rotation(math.pi / 2, 3, "X"), seg=20)  # roue dentée
    for y in (ty - 1.0, ty + 1.05):                                                    # manivelles
        B.aabb("fer", tx - 0.03, tx + 0.03, y - 0.02, y + 0.02, ZD + 0.82, ZD + 1.25)
        B.aabb("fer", tx - 0.03, tx + 0.03, y - 0.02, y + 0.22, ZD + 1.22, ZD + 1.27)


def passerelle_sous_quai():
    """Passerelle de visite sous le quai, à +4 m, entre les deux files de pieux qui encadrent le plan de jeu :
    traverses boulonnées aux pieux, deux longerons, planches. On y descend par les trappes, et une échelle descend
    à la plage à l'ouest, sous le pont."""
    xs = [XQ0 + 0.3 + i * 3.5 for i in range(int((XQ1 - XQ0) / 3.5) + 1)]
    ya, yb = 10.8, 14.3                                  # files de pieux
    x0, x1 = XQ0 - 0.05, TRAPPES[1][1] + 0.45
    rnd = random.Random(41)
    for x in xs:
        if not (in_deck(x, ya) and in_deck(x, yb)) or x > x1 + 0.5:
            continue
        B.aabb("pieu", x + 0.17, x + 0.37, ya - 0.2, yb + 0.2, Z_PASS - 0.44, Z_PASS - 0.16)
        for y in (ya, yb):
            bolt((x + 0.39, y, Z_PASS - 0.3), "X", 0.035)
    for y in (PLAN_Y - 0.55, PLAN_Y + 0.55):
        B.aabb("pieu", x0, x1, y - 0.09, y + 0.09, Z_PASS - 0.16, Z_PASS - 0.05)
    x = x0
    while x < x1 - 0.01:
        w = min(rnd.uniform(0.22, 0.26), x1 - x)
        B.box("bois_passerelle", (x + w / 2, PLAN_Y + rnd.gauss(0, 0.03), Z_PASS - 0.02),
              (w - 0.02, 1.4, 0.06), Matrix.Rotation(rnd.gauss(0, 0.01), 3, "Z"))
        x += w
    # trappes de visite : chevêtres, couvercle rabattu à plat sur le quai, échelle jusqu'à la passerelle
    for a, b in TRAPPES:
        for y in (PLAN_Y - 0.5, PLAN_Y + 0.5):
            B.aabb("pieu", a - 0.1, b + 0.1, y - 0.06, y + 0.06, ZD - 0.32, ZD - 0.08)
        for xx in (a - 0.05, b + 0.05):
            B.aabb("pieu", xx - 0.05, xx + 0.05, PLAN_Y - 0.5, PLAN_Y + 0.5, ZD - 0.32, ZD - 0.08)
        for k in range(4):
            B.aabb("bois_passerelle", a + 0.01 + k * 0.22, a + 0.21 + k * 0.22, PLAN_Y + 0.5, PLAN_Y + 1.38,
                   ZD, ZD + 0.04)
        for yy in (PLAN_Y + 0.7, PLAN_Y + 1.2):
            B.aabb("bois_passerelle", a + 0.05, b - 0.05, yy - 0.05, yy + 0.05, ZD + 0.04, ZD + 0.07)
        for xx in (a + 0.2, b - 0.2):
            B.aabb("fer", xx - 0.03, xx + 0.03, PLAN_Y + 0.35, PLAN_Y + 0.65, ZD, ZD + 0.03)       # charnières
        echelle(a + 0.1, Z_PASS, ZD - 0.01, "bois_gris")
    # échelle de la plage, au bout ouest
    echelle(XQ0 - 0.2, H(XQ0 - 0.2, PLAN_Y) - 0.3, Z_PASS + 1.0, "bois_gris")


def repere_plan():
    """Objet vide PLAN_DE_JEU : origine sur l'axe du plan, au niveau du quai (aide à caler le plan dans le moteur)."""
    ob = bpy.data.objects.new("PLAN_DE_JEU", None)
    ob.empty_display_type = "ARROWS"
    ob.empty_display_size = 3.0
    ob.location = (0.0, PLAN_Y, ZD)
    ob["plan_y"] = PLAN_Y
    ob["quai_z"] = ZD
    SCENE.collection.objects.link(ob)


def build_parcours():
    porche_ouest(ZD)
    pont_chevalets()
    cale_halage()
    passerelle_sous_quai()


def build_back_ruins():
    """Hangar effondré derrière la halle B : pieux, poutres, plancher partiel."""
    x0, x1, y0, y1 = 9.8, 32.6, 20.4, 28.0
    zt = ZD - 0.3
    for x in [x0 + k * 3.2 for k in range(8)]:
        for y in (y0 + 0.4, (y0 + y1) / 2, y1 - 0.4):
            if random.random() < 0.85:
                h = zt + random.uniform(0.5, 4.5)
                pile(x + random.gauss(0, 0.2), y, h if random.random() < 0.5 else zt, 0.15)
    for k in range(10):
        y = random.uniform(y0, y1)
        brace((x0 + random.uniform(0, 4), y, zt), (x1 - random.uniform(0, 4), y + random.uniform(-0.5, 0.5), zt), "pieu", 0.18)
    x = x0
    while x < x1:
        if random.random() < 0.45:
            B.box("bois_passerelle", (x, random.uniform(y0 + 1, y1 - 1), zt + 0.1), (0.24, random.uniform(1, 5), 0.05),
                  Matrix.Rotation(random.gauss(0, 0.1), 3, "Z") @ Matrix.Rotation(random.gauss(0, 0.08), 3, "X"))
        x += 0.26
    for k in range(22):
        a = Vector((random.uniform(x0, x1), random.uniform(y0, y1), random.uniform(H(x0, y0) + 0.2, zt)))
        b = a + Vector((random.uniform(-4, 4), random.uniform(-3, 3), random.uniform(1, 5)))
        brace(a, b, random.choice(["bois_gris", "pieu"]), random.uniform(0.12, 0.2))


def mat_tank(name):
    """Tôle de cuve : galvanisé clair, rouille en plaques et coulures verticales, plus forte en bas."""
    m, t = new_mat(name)
    REF[name] = "a8a49c"
    g = t.n("ShaderNodeNewGeometry")
    z = t.sep(pos_ref(t)).outputs[2]
    r = t.objrand()
    gv = t.noise(1.5, 5.0, 0.55, t.coord())
    base = t.mix(t.maprange(gv, 0.3, 0.7, 0.0, 1.0), srgb("a29e96"), srgb("767470"))
    rcol = t.ramp(t.noise(4.0, 8.0, 0.6, t.coord()), [(0.25, srgb("3a1e0e")), (0.5, srgb("7e4220")), (0.78, srgb("b2682c"))])
    streak = t.noise(2.0, 6.0, 0.62, t.coord((9.0, 9.0, 0.45)))
    n2 = t.noise(1.4, 10.0, 0.68, t.coord())
    low = t.maprange(z, ZD + 0.7, ZD + 2.6, 0.18, 0.0)
    up = t.maprange(t.sep(g.outputs["Normal"]).outputs[2], 0.3, 0.9, 0.0, 0.22)          # toits coniques plus rouillés
    rm = t.math("ADD", t.math("ADD", n2, t.math("MULTIPLY", streak, 0.45)), t.math("ADD", low, t.math("MULTIPLY", r, 0.1)))
    rm = t.math("ADD", rm, up)
    rmask = t.maprange(rm, 0.8, 0.9, 0.0, 1.0)
    c = t.mix(rmask, base, rcol)
    c = t.mix(t.maprange(streak, 0.58, 0.8, 0.0, 0.4), c, srgb("7a4420"))
    c = weather(t, c, ao_dist=0.25, ground=0.0001, strength=0.6, dust=0.05, edges=0.0, streaks=0.3)
    c = haze(t, c)
    metal = t.maprange(rmask, 0.0, 1.0, 0.5, 0.0)
    rough = t.maprange(rmask, 0.0, 1.0, 0.5, 0.92)
    h = t.math("ADD", t.math("MULTIPLY", rmask, 0.6), t.math("MULTIPLY", t.noise(30.0, 8.0, 0.7, t.coord()), 0.3))
    t.out(t.o(t.bsdf(c, rough, metal, normal=t.bump(h, 0.4, 0.002))))
    return m


def tank(cx, cy, z0, idx, R=2.0, Hc=4.2):
    """Cuve rivetée (planche de détail) : berceau en bois à croix, viroles à couvre-joints et rivets,
    ceintures, toit conique à nervures rayonnantes, trou d'homme central, trappe de visite, tuyau latéral."""
    rnd = random.Random(300 + idx)
    hs = 0.8
    for dx in (-1.35, 1.35):
        for dy in (-1.35, 1.35):
            B.box("pieu", (cx + dx, cy + dy, z0 + hs / 2), (0.26, 0.26, hs))
    for dx in (-1.35, 1.35):
        B.aabb("pieu", cx + dx - 0.13, cx + dx + 0.13, cy - 1.7, cy + 1.7, z0 + hs - 0.5, z0 + hs - 0.26)
    for dy in (-1.35, -0.45, 0.45, 1.35):
        B.aabb("pieu", cx - 1.9, cx + 1.9, cy + dy - 0.12, cy + dy + 0.12, z0 + hs - 0.26, z0 + hs)
    for (p, q, off) in ((( -1.35, -1.35), (1.35, -1.35), Vector((0, -0.18, 0))), ((-1.35, 1.35), (1.35, 1.35), Vector((0, 0.18, 0))),
                        ((-1.35, -1.35), (-1.35, 1.35), Vector((-0.18, 0, 0))), ((1.35, -1.35), (1.35, 1.35), Vector((0.18, 0, 0)))):
        a = Vector((cx + p[0], cy + p[1], z0 + 0.05))
        b2 = Vector((cx + q[0], cy + q[1], z0 + hs - 0.5))
        plank_brace(a, b2, off, "pieu", 0.06, 0.16)
        plank_brace(Vector((a.x, a.y, b2.z)), Vector((b2.x, b2.y, a.z)), off * 1.5, "pieu", 0.06, 0.16)
    zt = z0 + hs
    bands = (0.06, 1.42, 2.82, 4.14)
    prof = [(0.0, 0.0), (R, 0.0)]
    for zb_ in bands:
        prof += [(R, zb_ - 0.07), (R + 0.022, zb_ - 0.06), (R + 0.022, zb_ + 0.06), (R, zb_ + 0.07)]
    prof += [(R, Hc), (R + 0.05, Hc + 0.02), (R + 0.05, Hc + 0.06)]
    prof += [(R + 0.02, Hc + 0.07), (0.42, Hc + 0.58), (0.0, Hc + 0.6)]
    lathe(f"cuve_{idx}", prof, "cuve", (cx, cy, zt), segs=72)
    nseam = 12
    for k in range(nseam):
        a0 = 2 * math.pi * (k + 0.5) / nseam                     # aligné sur le gabarit de texture
        u = Vector((math.cos(a0), math.sin(a0), 0))
        p = Vector((cx, cy, zt + Hc / 2)) + u * (R + 0.006)
        B.box("cuve", tuple(p), (0.012, 0.075, Hc - 0.1), Matrix.Rotation(a0, 3, "Z"))
        z = 0.12
        while z < Hc - 0.05:
            for side in (-0.022, 0.022):
                q = Vector((cx, cy, zt + z)) + u * (R + 0.017) + Vector((-u.y, u.x, 0)) * side
                B.box("cuve", tuple(q), (0.018, 0.02, 0.02), Matrix.Rotation(a0, 3, "Z"))
            z += 0.15
    for zb_ in bands:
        nr = 96
        for k in range(nr):
            a0 = 2 * math.pi * k / nr
            u = Vector((math.cos(a0), math.sin(a0), 0))
            for dz in (-0.035, 0.035):
                q = Vector((cx, cy, zt + zb_ + dz)) + u * (R + 0.032)
                B.box("cuve", tuple(q), (0.018, 0.02, 0.02), Matrix.Rotation(a0, 3, "Z"))
    for k in range(16):                                 # nervures du toit
        a0 = 2 * math.pi * k / 16                      # calées sur les nervures peintes (tex_cuve_toit)
        u = Vector((math.cos(a0), math.sin(a0), 0))
        p0 = Vector((cx, cy, zt + Hc + 0.09)) + u * (R - 0.02)
        p1 = Vector((cx, cy, zt + Hc + 0.6)) + u * 0.44
        brace(p0, p1, "cuve", 0.045)
    B.cyl("cuve", (cx, cy, zt + Hc + 0.66), 0.38, 0.16, seg=24)          # trou d'homme
    B.cyl("cuve", (cx, cy, zt + Hc + 0.76), 0.43, 0.05, seg=24)
    for k in range(10):
        a0 = 2 * math.pi * k / 10
        B.box("fer", (cx + 0.39 * math.cos(a0), cy + 0.39 * math.sin(a0), zt + Hc + 0.8), (0.04, 0.04, 0.04))
    ah = -math.pi / 2                                    # trappe de visite côté eau (alignée sur le gabarit)
    u = Vector((math.cos(ah), math.sin(ah), 0))
    p = Vector((cx, cy, zt + 0.72)) + u * (R + 0.03)
    B.box("cuve", tuple(p), (0.03, 0.62, 0.7), Matrix.Rotation(ah, 3, "Z"))
    for i in range(6):
        for j in range(6):
            if 0 < i < 5 and 0 < j < 5:
                continue
            q = p + u * 0.02 + Vector((-u.y, u.x, 0)) * (-0.26 + i * 0.104) + Vector((0, 0, -0.3 + j * 0.12))
            B.box("fer", tuple(q), (0.02, 0.025, 0.025), Matrix.Rotation(ah, 3, "Z"))
    B.box("fer", tuple(p + u * 0.06 + Vector((0, 0, 0.12))), (0.04, 0.22, 0.04), Matrix.Rotation(ah, 3, "Z"))
    ap = ah + 1.15                                       # tuyau latéral avec col de cygne
    u = Vector((math.cos(ap), math.sin(ap), 0))
    rp = R + 0.17
    p_lo = Vector((cx, cy, zt + 0.35)) + u * rp
    p_hi = Vector((cx, cy, zt + Hc + 0.45)) + u * rp
    brace(p_lo, p_hi, "fer", 0.13)
    p_in = Vector((cx, cy, zt + Hc + 0.45)) + u * (R - 0.35)
    brace(p_hi + Vector((0, 0, 0.0)), p_in, "fer", 0.13)
    brace(p_in, p_in + Vector((0, 0, -0.32)), "fer", 0.13)
    B.cyl("fer", tuple(p_hi), 0.1, 0.16, seg=10)
    for zz in (1.0, 2.2, 3.4):
        q = Vector((cx, cy, zt + zz)) + u * (R + 0.08)
        B.box("fer", tuple(q), (0.16, 0.05, 0.05), Matrix.Rotation(ap, 3, "Z"))
    B.cyl("fer", tuple(Vector((cx, cy, zt + 0.25)) + u * rp + Vector((0, 0, 0))), 0.1, 0.14, seg=10)


def build_tanks():
    for i, x in enumerate((16.1, 20.9, 25.3)):
        tank(x, 2.2, ZD, i)


def build_chimney():
    """Cheminée en brique (planche de détail) : socle, fût conique, couronne à bandeaux et niches sombres,
    échelle à crinoline absente, deux montants et barreaux fixés par pattes."""
    x, y = 37.3, 19.2
    zb = H(x, y) - 0.3
    top = ZD + 23.9
    Hh = top - zb
    r_b, r_t = 1.42, 1.06
    z_crown = Hh - 2.4

    def rad(z):
        return r_b + (r_t - r_b) * max(0.0, min(1.0, (z - 1.4) / (z_crown - 1.4)))
    prof = [(1.62, 0.0), (1.62, 1.2), (1.5, 1.3), (r_b, 1.4)]
    for k in range(1, 9):
        z = 1.4 + k / 8 * (z_crown - 1.4)
        prof.append((rad(z), z))
    prof += [(r_t + 0.12, z_crown), (r_t + 0.12, z_crown + 0.3), (r_t, z_crown + 0.32), (r_t, Hh - 0.75),
             (r_t + 0.1, Hh - 0.7), (r_t + 0.2, Hh - 0.55), (r_t + 0.2, Hh - 0.08), (r_t + 0.08, Hh), (0.9, Hh), (0.9, Hh - 0.4)]
    ch = lathe("cheminee", prof, "brique", (0, 0, 0), segs=48, cap=False)
    ch.location = (x, y, zb)
    B.cyl("suie", (x, y, top - 0.45), 0.89, 0.7, seg=24)
    for k in range(16):                                 # niches sombres de la couronne
        a0 = 2 * math.pi * (k + 0.5) / 16
        u = Vector((math.cos(a0), math.sin(a0), 0))
        p = Vector((x, y, zb + Hh - 1.5)) + u * (r_t + 0.002)
        B.box("suie", tuple(p), (0.01, 0.26, 0.62), Matrix.Rotation(a0, 3, "Z"))
    # échelle côté est (légèrement tournée vers l'eau)
    ang = -0.35
    u = Vector((math.cos(ang), math.sin(ang), 0))
    v = Vector((-u.y, u.x, 0))
    z0, z1 = ZD + 9.4 - zb, Hh - 0.8
    for s in (-0.22, 0.22):
        a = Vector((x, y, zb + z0)) + u * (rad(z0) + 0.24) + v * s
        b = Vector((x, y, zb + z1)) + u * (rad(z1) + 0.24) + v * s
        brace(a, b, "fer", 0.045)
    z = z0 + 0.15
    while z < z1:
        c = Vector((x, y, zb + z)) + u * (rad(z) + 0.24)
        B.box("fer", tuple(c), (0.025, 0.46, 0.025), Matrix.Rotation(ang, 3, "Z"))
        z += 0.3
    z = z0 + 0.5
    while z < z1:
        for s in (-0.22, 0.22):
            c = Vector((x, y, zb + z)) + u * (rad(z) + 0.12) + v * s
            B.box("fer", tuple(c), (0.26, 0.03, 0.04), Matrix.Rotation(ang, 3, "Z"))
        z += 1.6


def build_boarding_house():
    """Pension du personnel (planche de détail) : 2 niveaux en clin blanc écaillé, 8 travées alternant
    portes vertes vitrées et fenêtres à petits carreaux, galeries superposées sur 7 travées, 3 souches
    de cheminée, sur pilotis à jambes de force."""
    x0, x1, y0, y1 = PX0, PX1, PY0, PY1
    zb = P_ZB
    st = 2.85 * P_K
    eave, ridge = (2 * 2.85 + 0.3) * P_K, (2 * 2.85 + 3.4) * P_K
    nb = 8
    bw = (x1 - x0) / nb
    xg1 = x0 + 7 * bw                                   # fin des galeries
    # pilotis, sablières et jambes de force
    for k in range(nb + 1):
        x = x0 + 0.25 + k * (bw - 0.5 / nb)
        for y in (YG, y0 + 0.3, (y0 + y1) / 2, y1 - 0.3):
            if y == YG and x > xg1 + 0.3:
                continue
            pile(x, y, zb - 0.35, 0.15)
            for sx in (-1, 1):
                if (k == 0 and sx < 0) or (k == nb and sx > 0):
                    continue
                plank_brace((x, y, zb - 1.5), (x + sx * 1.1, y, zb - 0.4), Vector((0, 0.17, 0)), "pieu", 0.07, 0.16)
    for y in (YG, y0 + 0.3, (y0 + y1) / 2, y1 - 0.3):
        B.aabb("pieu", x0 - 0.1, (xg1 + 0.2) if y == YG else x1 + 0.1, y - 0.14, y + 0.14, zb - 0.6, zb - 0.3)
    B.aabb("bois_passerelle", x0 - 0.2, x1 + 0.2, y0, y1 + 0.2, zb - 0.3, zb)
    B.aabb("bois_passerelle", x0 - 0.2, xg1 + 0.2, YG0, y0, zb - 0.3, zb)
    # façade avant : porte, fenêtre, porte, fenêtre... Ouvertures relevées sur les textures peintes par l'IA
    # (tex_p_facade_sud.png, même méthode que pour le bâtiment de la cheminée) pour que bois et peinture coïncident.
    wf = Wall((0, y0, zb), "x")
    wins, doors = [], []
    k = P_K                                             # hauteurs relevées sur les murs de 6 m, ramenées à 5,2 m
    for (ua, ub) in ((-40.22, -39.06), (-33.76, -32.6), (-27.54, -26.38), (-21.21, -20.05)):
        doors += [(ua, ub, 0.02, 2.44 * k), (ua, ub, st + 0.02, 5.65 * k)]
    for (ua, ub) in ((-37.12, -35.86), (-30.85, -29.58), (-24.39, -23.13), (-18.41, -17.15)):
        wins += [(ua, ub, 0.68 * k, 2.58 * k), (ua, ub, 3.81 * k, 5.7 * k)]
    m_ps, m_pn = IA_MATS.get("p_facade_sud", "blanc_bardage"), IA_MATS.get("p_facade_nord", "blanc_bardage")
    plank_wall(wf, x0, x1, 0.0, eave, m_ps, wins + doors, plank=0.16, horizontal=True, jitter=0.005)
    DP = EP_MUR + 0.03
    doublage(wf, x0 + DP, x1 - DP, 0.0, eave, "int_planches", wins + doors, caps=(False, False))
    for o in wins:
        win_grid(wf, *o, nx=4, ny=4, frame="cadre_blanc", broken=0.3)
    for o in doors:
        u0, u1, z0, z1 = o
        h = z1 - z0
        plank_door(wf, u0, u1, z0, z1, mat=m_ps if m_ps != "blanc_bardage" else "vert_porte")
        win_grid(wf, u0 + 0.2, u1 - 0.2, z1 - 0.43 * h, z1 - 0.08 * h, nx=2, ny=2, frame="vert_porte", broken=0.25)
    for xg, inward in ((x0, -1), (x1, 1)):
        m_pg = IA_MATS.get("p_pignon_ouest" if inward < 0 else "p_pignon_est", "blanc_bardage")
        wg = Wall((xg, 0, zb), "y", inward=inward)
        ow = [(ya, yb, za, zb_) for (ya, yb) in (((31.91, 32.87), (28.59, 29.56)) if inward < 0 else ((28.63, 29.59), (31.94, 32.91)))
              for (za, zb_) in ((1.1 * P_K, 2.53 * P_K), (4.28 * P_K, eave - 0.08))]   # relevées sur les pignons peints
        plank_wall(wg, y0, y1, 0.0, eave, m_pg, ow, plank=0.16, horizontal=True)
        doublage(wg, y0 + 0.02, y1 - 0.02, 0.0, eave, "int_planches", ow, caps=(False, False))
        for o in ow:
            win_grid(wg, *o, nx=3, ny=4, frame="cadre_blanc", broken=0.4)
        ym = (y0 + y1) / 2
        z = eave
        while z < ridge - 0.05:
            half = (y1 - y0) / 2 * (1 - (z - eave) / (ridge - eave))
            B.aabb(m_pg, xg - 0.03 if inward < 0 else xg, xg if inward < 0 else xg + 0.03, ym - half, ym + half,
                   zb + z, zb + z + 0.16)
            z += 0.16
    wb = Wall((0, y1, zb), "x", inward=-1)
    ob = [(ua, ub, za, zb_) for (ua, ub) in ((-18.57, -17.36), (-25.8, -24.59), (-32.81, -31.6), (-40.04, -38.83))
          for (za, zb_) in ((0.77 * P_K, 2.54 * P_K), (3.86 * P_K, 5.63 * P_K))]   # relevées sur la façade nord peinte
    plank_wall(wb, x0, x1, 0.0, eave, m_pn, ob, plank=0.16, horizontal=True)
    doublage(wb, x0 + DP, x1 - DP, 0.0, eave, "int_planches", ob, caps=(False, False))
    for o in ob:
        win_grid(wb, *o, nx=3, ny=4, frame="cadre_blanc", broken=0.4)
    B.aabb("interieur", x0 + 0.3, x1 - 0.3, y0 + 0.3, y1 - 0.3, zb + 0.05, zb + eave - 0.1)
    for xc in (x0, x1):                                 # planches d'angle
        B.aabb("blanc_bardage", xc - 0.08, xc + 0.08, y0 - 0.06, y0 + 0.1, zb, zb + eave)
    # galeries superposées sur 7 travées
    for lvl in (0, 1):
        z = zb + lvl * st
        if lvl:
            B.aabb("bois_passerelle", x0, xg1, YG0, y0, z - 0.18, z)
            B.aabb("pieu", x0, xg1, YG0, YG0 + 0.18, z - 0.4, z - 0.15)
        for k in range(8):
            px = x0 + 0.06 + k * bw if k < 7 else xg1
            post(px, YG, z, z + st - 0.12, "blanc_bardage", 0.15)
        rail2((x0, YG), (xg1, YG), z, "blanc_bardage", step=bw, h=0.95, posts=False, missing=0.04)
        rail2((x0 + 0.05, YG), (x0 + 0.05, y0), z, "blanc_bardage", step=2.0, h=0.95, posts=False, missing=0.0)
    B.aabb("pieu", x0, xg1, YG - 0.1, YG + 0.1, zb + 2 * st - 0.3, zb + 2 * st - 0.1)      # sablière des galeries
    for k in range(8):
        px = x0 + 0.06 + k * bw if k < 7 else xg1
        B.aabb("pieu", px - 0.06, px + 0.06, YG, y0, zb + 2 * st - 0.3, zb + 2 * st - 0.14)  # entretoises vers le mur
    # toiture (la vue de dessus montre les galeries à découvert) et souches
    ov = 0.4
    ym = (y0 + y1) / 2
    for (pa, pb, pc, pd) in (((x0 - ov, y0 - ov, zb + eave - 0.2), (x1 + ov, y0 - ov, zb + eave - 0.2), (x0 - ov, ym, zb + ridge),
                              (x1 + ov, ym, zb + ridge)),
                             ((x1 + ov, y1 + ov, zb + eave - 0.2), (x0 - ov, y1 + ov, zb + eave - 0.2), (x1 + ov, ym, zb + ridge),
                              (x0 - ov, ym, zb + ridge))):
        roof_sheets(pa, pb, pc, pd, [IA_MATS["p_toiture"]] if "p_toiture" in IA_MATS else ["toit_mixte", "toit_rouille"],
                    0.0 if "p_toiture" in IA_MATS else 0.015)
    for x in P_CHEMINEES:
        B.aabb("brique_souche", x - 0.32, x + 0.32, ym - 0.38, ym + 0.38, zb + ridge - 0.6, zb + ridge + 1.15)
        B.aabb("brique_souche", x - 0.4, x + 0.4, ym - 0.46, ym + 0.46, zb + ridge + 1.05, zb + ridge + 1.22)
        B.aabb("suie", x - 0.2, x + 0.2, ym - 0.24, ym + 0.24, zb + ridge + 1.15, zb + ridge + 1.24)


# ----------------------------------------------------------------------------
# Décor naturel
# ----------------------------------------------------------------------------
def build_terrain():
    verts, faces = [], []
    xs = [x for x in range(-170, 231, 2)]
    ys = [y for y in range(-140, 271, 2)]
    for y in ys:
        for x in xs:
            verts.append((x, y, H(x, y)))
    nx = len(xs)
    for j in range(len(ys) - 1):
        for i in range(nx - 1):
            a = j * nx + i
            faces.append((a, a + 1, a + nx + 1, a + nx))
    ob = mesh_object("terrain", verts, faces, "terrain", smooth=True)
    md = ob.modifiers.new("detail", "DISPLACE")
    tx = bpy.data.textures.new("relief", "CLOUDS")
    tx.noise_scale = 3.0
    md.texture = tx
    md.strength = 0.25
    sd = ob.modifiers.new("sub", "SUBSURF")
    sd.levels = 0
    sd.render_levels = 1
    # eau
    mesh_object("eau", [(-1500, -3000, 0.0), (1800, -3000, 0.0), (1800, 900, 0.0), (-1500, 900, 0.0)], [(0, 1, 2, 3)], "eau")
    verts, faces = [], []
    for j in range(40):
        for i in range(80):
            x = 130 + i * 20
            y = -400 + j * 25
            z = (50 + 90 * smooth(260, 900, x)) * (0.55 + 0.45 * math.sin(y * 0.006) * math.sin(x * 0.004 + 0.5))
            verts.append((x, y, max(z * smooth(125, 230, x) * smooth(-400, -300, y) * (1 - smooth(500, 600, y)), 0.0) - 2))
    for j in range(39):
        for i in range(79):
            a = j * 80 + i
            faces.append((a, a + 1, a + 81, a + 80))
    mesh_object("rive_est", verts, faces, "canopee", smooth=True)


TREE_PROTOS = []


def conifer_proto(name, h, seed, needles):
    """Résineux (sapin de Douglas / épicéa) : tronc conique, verticilles de branches tombantes
    couvertes de cartes d'aiguilles, branches mortes en bas du tronc."""
    rnd = random.Random(seed)
    verts, faces, mats = [], [], []

    def quad(p, a, b, mi):
        base = len(verts)
        verts.extend([p - a - b, p + a - b, p + a + b, p - a + b])
        faces.append((base, base + 1, base + 2, base + 3))
        mats.append(mi)

    segs = 9
    r0 = 0.012 * h + 0.08
    rings = 8
    for j in range(rings + 1):
        z = h * j / rings
        r = r0 * (1 - j / rings) + 0.02
        for i in range(segs):
            a = 2 * math.pi * i / segs
            verts.append(Vector((r * math.cos(a), r * math.sin(a), z)))
    for j in range(rings):
        for i in range(segs):
            a = j * segs + i
            b = j * segs + (i + 1) % segs
            faces.append((a, b, b + segs, a + segs))
            mats.append(0)
    crown0 = h * rnd.uniform(0.18, 0.3)
    z = h * 0.08
    while z < crown0:                                   # branches mortes basses
        for _ in range(rnd.randint(1, 3)):
            az = rnd.uniform(0, 6.28)
            L = rnd.uniform(0.6, 1.8)
            d = Vector((math.cos(az), math.sin(az), rnd.uniform(-0.3, 0.1))).normalized()
            p = Vector((0, 0, z)) + d * (L / 2)
            side = Vector((-d.y, d.x, 0)) * 0.025
            quad(p, d * (L / 2), side + Vector((0, 0, 0.02)), 0)
        z += rnd.uniform(0.4, 0.8)
    z = crown0
    while z < h - 0.3:
        frac = (h - z) / (h - crown0)
        whorl = rnd.uniform(0.55, 1.15)                 # verticilles irréguliers : silhouette déchiquetée
        Lmax = ((h - crown0) * 0.24 * frac ** 0.8 + 0.7) * whorl
        for _ in range(rnd.randint(6, 9)):
            if rnd.random() < 0.12:
                continue
            az = rnd.uniform(0, 6.28)
            L = Lmax * rnd.uniform(0.6, 1.15)
            droop = rnd.uniform(0.2, 0.5)
            n = max(2, int(L / 0.3))
            for k in range(n):
                t = (k + 0.5) / n
                d = Vector((math.cos(az), math.sin(az), 0))
                p = Vector((0, 0, z)) + d * (t * L) + Vector((0, 0, -droop * L * t * t))
                s = (0.75 + 0.45 * (1 - t)) * rnd.uniform(0.8, 1.25) * min(1.0, 0.55 + frac)
                tilt = rnd.uniform(-0.5, 0.3)
                a_vec = d * (s * 0.5)
                b_vec = Vector((-d.y, d.x, 0)) * (s * 0.38)
                b_vec = Matrix.Rotation(tilt, 3, d) @ b_vec
                a_vec.z -= droop * s * 0.4
                quad(p, a_vec, b_vec, 1)
                if rnd.random() < 0.5:
                    quad(p + Vector((0, 0, 0.08)), Matrix.Rotation(1.2, 3, "Z") @ a_vec * 0.7,
                         Matrix.Rotation(1.2, 3, "Z") @ b_vec * 0.7, 1)
        z += rnd.uniform(0.35, 0.55)
    for k in range(6):                                  # flèche sommitale
        quad(Vector((0, 0, h - 0.3 + k * 0.08)), Vector((0.2, 0, 0.3)), Vector((0, 0.2, 0)), 1)
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.materials.append(MATS["ecorce"])
    me.materials.append(MATS[needles])
    me.polygons.foreach_set("material_index", mats)
    me.update()
    me.use_fake_user = True
    TREE_PROTOS.append(me)
    return me


def build_forest():
    protos = [conifer_proto(f"resineux_{k}", h, 100 + k, "aiguilles" if k % 2 else "aiguilles_2")
              for k, h in enumerate((11, 14, 17, 21, 25, 29))]
    rnd = random.Random(5)
    placed = 0
    for _ in range(30000):
        x = rnd.uniform(-130, 140)
        y = rnd.uniform(-40, 170)
        z = H(x, y)
        if z < 2.2:
            continue
        if -46 <= x <= -14 and 24 <= y <= 38:          # pension
            continue
        if -14 <= x <= 42 and y < 33 + 4 * math.sin(x * 0.2):
            continue
        if (-50 < x < 48 and y < 36 + 3 * math.sin(x * 0.2)) or (-80 < x <= -50 and y < 18):
            continue
        dens = 0.85 if y > 30 or x < -50 or x > 52 else 0.45
        if rnd.random() > dens:
            continue
        if placed > 3600:
            break
        me = rnd.choice(protos)
        ob = bpy.data.objects.new(f"arbre_{placed}", me)
        ob.location = (x, y, z - 0.3)
        ob.rotation_euler = (rnd.gauss(0, 0.03), rnd.gauss(0, 0.03), rnd.uniform(0, 6.28))
        s = rnd.uniform(0.75, 1.15)
        ob.scale = (s, s, s * rnd.uniform(0.9, 1.15))
        SCENE.collection.objects.link(ob)
        placed += 1
    print("ARBRES", placed)


def rock_proto(name, seed):
    """Rocher procédural : icosphère aplatie, déformée par un bruit fractal, base écrasée."""
    import mathutils.noise as mn
    rnd = random.Random(seed)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
    sx, sy, sz = rnd.uniform(0.85, 1.4), rnd.uniform(0.65, 1.05), rnd.uniform(0.38, 0.8)
    planes = [(Vector((rnd.gauss(0, 1), rnd.gauss(0, 1), rnd.gauss(0, 0.6))).normalized(), rnd.uniform(0.55, 0.85))
              for _ in range(7)]
    off = Vector((rnd.uniform(0, 100), rnd.uniform(0, 100), rnd.uniform(0, 100)))
    for v in bm.verts:
        p = v.co.copy()
        d = 1 + 0.22 * mn.fractal(p * 1.1 + off, 0.6, 2.0, 5) + 0.06 * mn.fractal(p * 4.0 + off, 0.5, 2.0, 3)
        q = p * d
        for nrm, dist in planes:                       # facettes de cassure
            e = q.dot(nrm) - dist
            if e > 0:
                q -= nrm * e * 0.85
        q = Vector((q.x * sx, q.y * sy, q.z * sz))
        if q.z < -0.12:
            q.z = -0.12 + (q.z + 0.12) * 0.25
        v.co = q
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for f in me.polygons:
        f.use_smooth = True
    me.materials.append(MATS["roche"])
    me.use_fake_user = True
    return me


def scatter_rocks():
    protos = [rock_proto(f"rocher_{k}", 40 + k) for k in range(8)]
    rnd = random.Random(21)
    zones = [  # (x0, x1, y0, y1, nombre, taille min, taille max)
        (-78, -36, -26, 12, 1400, 0.08, 1.3),    # plage rocheuse avant gauche
        (-40, 44, -14, 22, 600, 0.08, 0.7),      # sous et devant le quai
        (40, 62, -20, 14, 700, 0.3, 1.5),        # enrochement côté droit
        (-62, -40, 12, 30, 120, 0.2, 1.2),       # rive gauche, sous la pension
        (0, 40, 20, 32, 120, 0.15, 0.8),         # derrière les ruines
    ]
    n = 0
    for x0, x1, y0, y1, count, smin, smax in zones:
        for _ in range(count):
            x, y = rnd.uniform(x0, x1), rnd.uniform(y0, y1)
            z = H(x, y)
            if z < -1.0 or z > 6.0:
                continue
            if x1 == 62 and not (-14 < y < 10 and 44 < x < 58 + 0.3 * y):
                if rnd.random() < 0.7:
                    continue
            sc = smin + (smax - smin) * rnd.random() ** 2.2
            ob = bpy.data.objects.new(f"rocher_{n}", rnd.choice(protos))
            ob.location = (x, y, z - 0.25 * sc)
            ob.rotation_euler = (rnd.gauss(0, 0.15), rnd.gauss(0, 0.15), rnd.uniform(0, 6.28))
            ob.scale = (sc, sc * rnd.uniform(0.8, 1.1), sc * rnd.uniform(0.8, 1.2))
            SCENE.collection.objects.link(ob)
            n += 1
    print("ROCHERS", n)


def build_shore():
    """Rochers scannés, troncs flottés, fougères et arbustes sur les rives."""
    rnd = random.Random(8)
    spots = [("rock_moss_set_01", -58, -12, 0), ("rock_moss_set_02", -50, -8, 40), ("rock_moss_set_01", -66, 4, 120),
             ("coast_rocks_03", -64, -22, 10), ("rock_moss_set_02", 62, -6, 200), ("coast_rocks_05", 60, -1, 30),
             ("rock_moss_set_01", 66, 6, 70)]
    for mid, x, y, r in spots:
        A(mid, x, y, H(x, y) - 0.3, r, rnd.uniform(0.9, 1.4))
    scatter_rocks()
    for k in range(10):
        x, y = rnd.uniform(-60, 30), rnd.uniform(-5, 26)
        if H(x, y) > -0.2:
            A(rnd.choice(["dead_tree_trunk", "dead_tree_trunk_02"]), x, y, H(x, y) - 0.1, rnd.uniform(0, 360),
              rnd.uniform(1.5, 3.0))
    n = 0
    for k in range(2500):
        x, y = rnd.uniform(-100, 90), rnd.uniform(-30, 80)
        z = H(x, y)
        if z < 2.6 or (-46 < x < 46 and y < 38):
            continue
        A(rnd.choice(["fern_02", "shrub_02", "fern_02", "grass_medium_01", "fern_02"]), x, y, z - 0.1,
          rnd.uniform(0, 360), rnd.uniform(0.8, 1.7))
        n += 1
        if n > 450:
            break
    for k in range(25):
        x, y = rnd.uniform(-90, 80), rnd.uniform(-20, 70)
        if H(x, y) > 3 and not (-46 < x < 46 and y < 38):
            A(rnd.choice(["tree_stump_01", "tree_stump_02", "dead_tree_trunk_02"]), x, y, H(x, y) - 0.1, rnd.uniform(0, 360))
    # objets abandonnés sur le quai
    A("wooden_barrels_01", -37.5, 3.5, ZD, 20)
    A("Barrel_01", 31.0, 2.8, ZD, 0)
    A("wooden_crate_02", -20.0, 2.6, ZD, 75)
    A("lifebuoy", 12.0, 0.18, ZD + 0.25, 0)
    A("wooden_ladder_02", 38.5, 0.3, ZD - 1.6, 180)


# ----------------------------------------------------------------------------
# Caméras et rendu
# ----------------------------------------------------------------------------
VUES = {
    # nom : (position, cible, focale, ortho, ratio)
    "vue_3_4": ((-137.73, -131.33, 33.67), (-72.35, -56.73, 20.93), 80.4, None, 1672 / 941, 0.25),
    "dessus": ((4.8, -99.2, 277.5), (4.8, 14.68, 0.0), 50.0, 122.6, 1672 / 941, 0.0),   # recalée (13 points, 12 px)
    "face": ((-22.1, -325.7, 30.1), (-13.21, -226.29, 23.87), 100.0, None, 1774 / 887, 0.41),
    "face_rapprochee": ((-49.61, -391.7, 65.84), (-38.53, -293.27, 52.11), 150.8, None, 1672 / 941, 0.97),
    # intérieur de la halle A, vers le pignon ouest et sa porte de grange (pas de photo de référence)
    "interieur": ((-17.0, 15.2, ZD + 1.7), (-35.1, 11.2, ZD + 3.9), 19.0, None, 1672 / 941, 0.0),
}
VUES_INTERIEURES = {"interieur"}      # exposition réglée sur l'intérieur, comme une photo prise dedans


def build():
    build_materials()
    build_site_materials()
    TEX_USE.clear()
    TEX_USE.update({
        "rouge": (["bois"], 1.6, 0.25, 0.5), "blanc_bardage": (["peinture"], 1.6, 0.3, 0.5),
        "bois_quai": (["bois"], 1.4, 0.8, 0.5), "bois_passerelle": (["bois"], 1.4, 0.8, 0.5),
        "bois_gris": (["bois"], 1.2, 0.8, 0.5), "pieu": (["bois"], 1.0, 0.25, 0.4),
        "tole_rouille": (["tole"], 1.6, 0.8, 0.35), "tole_rouille_forte": (["rouille"], 1.6, 0.55, 0.35),
        "tole_vieille": (["tole"], 1.6, 0.8, 0.35), "tole_bleue": (["tole"], 1.6, 0.5, 0.3),
        "tole_rouille_moy": (["tole"], 1.6, 0.55, 0.35),
        "toit_rouille": (["rouille"], 1.7, 0.18, 0.3), "toit_mixte": (["tole"], 1.7, 0.25, 0.3),
        "toit_bleu": (["tole"], 1.7, 0.3, 0.3),
        "cuve": (["tole"], 1.2, 0.25, 0.3), "brique": (["brique"], 2.0, 0.2, 0.3),
    })
    apply_textures(os.path.join(ASSET_DIR, "textures"))
    # textures IA répétables ou cylindriques : elles remplacent les matériaux procéduraux correspondants
    MATS["pieu_v"] = MATS.get("ia_pieux", MATS["pieu"])
    if "plancher_quai" in IA_MATS:
        MATS["bois_quai"] = MATS["ia_plancher"]
    if "cuve" in IA_MATS:
        MATS["cuve"] = MATS["ia_cuve"]
    decor = os.environ.get("SANS_DECOR") != "1"         # SANS_DECOR=1 : conserverie seule (sans relief, eau ni forêt)
    if decor:
        build_terrain()
    build_pier()
    build_walkways()
    build_collapse_ramp()
    build_halls()
    build_collapsed()
    build_back_ruins()
    build_tanks()
    build_chimney()
    build_boarding_house()
    build_parcours()
    B.finish()
    repere_plan()
    if decor:
        build_shore()
    build_barnacles()
    if decor:
        build_forest()
    setup_world()
    for name, (loc, tgt, lens, ortho, ratio, roll) in VUES.items():
        cam = add_camera("cam_" + name, loc, tgt, lens, ortho)
        q = cam.rotation_euler.to_quaternion() @ Quaternion((0, 0, 1), math.radians(roll))
        cam.rotation_euler = q.to_euler()
        bpy.data.objects["cam_" + name].data.clip_end = 4000
    root = racine()
    for ob in SCENE.objects:                            # tout est rattaché à l'objet vide CONSERVERIE
        if ob is not root and ob.parent is None:
            ob.parent = root


# ----------------------------------------------------------------------------
# Version jeu : une image par matériau, posée par de vraies coordonnées UV
# ----------------------------------------------------------------------------
JEU_GAIN = 2.2          # les textures peintes sont utilisées telles quelles : on éclaircit les couleurs cuites
JEU_TUILE = 3.0         # m couverts par une tuile cuite (matériaux procéduraux)
JEU_RUGO = {"toit": 0.7, "tole": 0.7, "fer": 0.75, "cuve": 0.6, "verre": 0.08, "brique": 0.9}
JEU_UNI = {"verre": "6a7472", "vitre_noire": "141516", "interieur": "1c1a17", "suie": "1e1b18", "fer": "4a3a30"}


def _image_unie(name, hexcol, outdir):
    from PIL import Image as PImage
    path = os.path.join(outdir, f"{name}.png")
    PImage.new("RGB", (16, 16), "#" + hexcol).save(path)
    return bpy.data.images.load(path, check_existing=True)


def _jeu_mat(name, image=None, color=(0.5, 0.5, 0.5), rough=0.85, repeat=True, cull=False):
    """Matériau standard : Principled BSDF, couleur de base = une seule image, rugosité fixe."""
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_backface_culling = cull
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bs.inputs["Base Color"].default_value = (*color, 1.0)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = 0.0
    nt.links.new(bs.outputs[0], out.inputs[0])
    if image is not None:
        tx = nt.nodes.new("ShaderNodeTexImage")
        tx.image = image
        tx.extension = "REPEAT" if repeat else "EXTEND"
        nt.links.new(tx.outputs["Color"], bs.inputs["Base Color"])
    if name == "jeu_verre":                                   # vitres sales translucides (sinon damier noir et blanc)
        bs.inputs["Alpha"].default_value = 0.4
        if hasattr(m, "surface_render_method"):
            m.surface_render_method = "BLENDED"
        if hasattr(m, "blend_method"):
            try:
                m.blend_method = "BLEND"
            except (TypeError, AttributeError):
                pass
    return m


def _rugo(name):
    for k, v in JEU_RUGO.items():
        if k in name:
            return v
    return 0.88


def _cuire_tuiles(names, outdir, res=1024):
    """Cuit la couleur des matériaux procéduraux sur un plan vertical de JEUTUILE m, puis éclaircit."""
    from PIL import Image as PImage
    import numpy as np
    SCENE.render.engine = "CYCLES"
    SCENE.cycles.samples = 1
    SCENE.cycles.use_denoising = False
    import bmesh
    T = JEU_TUILE
    me_ = bpy.data.meshes.new("_cuisson")
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    y0 = -60.0
    grid = [-T * 1.5, -T * 0.5, T * 0.5, T * 1.5]
    for i in range(3):                                     # face avant en 3 x 3 cases ; seule la case centrale
        for j in range(3):                                 # a ses UV dans l'image (pas d'arête dans la tuile)
            xa, xb, za, zb_ = grid[i], grid[i + 1], ZD + 2.5 + grid[j], ZD + 2.5 + grid[j + 1]
            vs = [bm.verts.new(p) for p in ((xa, y0, za), (xb, y0, za), (xb, y0, zb_), (xa, y0, zb_))]
            f = bm.faces.new(vs)                           # normale vers -y (vers l'extérieur de la dalle)
            off = 0.0 if (i, j) == (1, 1) else 10.0
            for lp_ in f.loops:
                lp_[uvl].uv = ((lp_.vert.co.x - xa) / (xb - xa) + off, (lp_.vert.co.z - za) / (zb_ - za) + off)
    # dalle pleine juste derrière : l'occlusion « intérieure » (détection des arêtes) voit un volume, pas un plan
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, y0 + 0.16, ZD + 2.5)) @ Matrix.Diagonal((3 * T, 0.3, 3 * T, 1)))
    for f in bm.faces:
        for lp_ in f.loops:
            if lp_[uvl].uv.length == 0 and abs(lp_.vert.co.y - y0) > 1e-3:
                lp_[uvl].uv = (20.0, 20.0)
    bm.normal_update()
    bm.to_mesh(me_)
    bm.free()
    pl = bpy.data.objects.new("_cuisson", me_)
    SCENE.collection.objects.link(pl)
    tiles = {}
    for n in names:
        m = bpy.data.materials.get(n)
        if m is None or not m.use_nodes or n in JEU_UNI:
            continue
        pl.data.materials.clear()
        pl.data.materials.append(m)
        img = bpy.data.images.new(f"_cuit_{n}", res, res)
        node = m.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = img
        m.node_tree.nodes.active = node
        bpy.ops.object.select_all(action="DESELECT")
        pl.select_set(True)
        bpy.context.view_layer.objects.active = pl
        try:
            bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, margin=2, use_clear=True)
        except RuntimeError as e:
            print("CUISSON impossible", n, e)
            m.node_tree.nodes.remove(node)
            continue
        m.node_tree.nodes.remove(node)
        a = np.array(img.pixels[:], dtype=np.float32).reshape(res, res, 4)[::-1, :, :3]
        lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4) if img.colorspace_settings.name == "sRGB" \
            and not img.is_float else a
        lin = np.clip(lin * JEU_GAIN, 0, 0.8)
        srgb_ = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
        path = os.path.join(outdir, f"jeu_{n}.jpg")
        PImage.fromarray((srgb_ * 255 + 0.5).astype(np.uint8)).save(path, quality=90)
        bpy.data.images.remove(img)
        tiles[n] = path
    bpy.data.objects.remove(pl, do_unlink=True)
    print("CUISSON", len(tiles), "matériaux")
    return tiles


def _uv_planar(P, prm):
    au, av, u0, u1, v0, v1 = prm
    k = {"x": 0, "y": 1, "z": 2}
    return np.stack([(P[:, k[au]] - u0) / (u1 - u0), (P[:, k[av]] - v0) / (v1 - v0)], 1)


def version_jeu(outdir):
    """Transforme la scène pour un moteur de jeu : chaque surface reçoit des UV calculées comme les projections
    du rendu (façades peintes, cuves, pieux, plancher, bardage intérieur) ou une projection cubique à l'échelle
    réelle (bois, tôles, fer… cuits en tuiles), et un matériau standard à une seule image de couleur."""
    global np
    import numpy as np
    os.makedirs(outdir, exist_ok=True)
    root = racine()
    Rinv = root.matrix_world.inverted()
    meshes = [o for o in SCENE.objects if o.type == "MESH" and o.data.polygons]
    used = {s.material.name for o in meshes for s in o.material_slots if s.material}
    procs = sorted(n for n in used if n not in JEU and not n.startswith("jeu_"))
    tiles = _cuire_tuiles(procs, outdir)
    img_cache = {}

    def img(path):
        if path not in img_cache:
            img_cache[path] = bpy.data.images.load(path, check_existing=True)
        return img_cache[path]

    def tex(face):
        return img(os.path.join(TEX_IA, f"tex_{face}.png"))

    new_mats = {}

    def jm(key, **kw):
        if key not in new_mats:
            new_mats[key] = _jeu_mat("jeu_" + key, **kw)
        return new_mats[key]

    import bmesh
    for ob in meshes:                                          # tôles ouvertes (une seule face) au dessous peint
        me = ob.data
        if me.users > 1 or not any(JEU.get(s.material.name, {}).get("inner") for s in ob.material_slots if s.material):
            continue
        ei = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("edge_index", ei)
        if len(me.edges) == 0 or np.bincount(ei, minlength=len(me.edges)).min() > 1:
            continue                                           # volume fermé : ses faces intérieures existent déjà
        bm = bmesh.new()
        bm.from_mesh(me)
        dup = bmesh.ops.duplicate(bm, geom=list(bm.faces))
        fs = [g for g in dup["geom"] if isinstance(g, bmesh.types.BMFace)]
        bmesh.ops.reverse_faces(bm, faces=fs)
        bm.normal_update()
        for v in {v for f in fs for v in f.verts}:
            v.co += v.normal * 0.004                          # sous la tôle : chaque côté reste devant le sien
        bm.to_mesh(me)
        bm.free()
    done = set()
    for ob in meshes:
        me = ob.data
        if me.name in done:
            continue
        done.add(me.name)
        shared = me.users > 1
        M = (Rinv @ ob.matrix_world) if not shared else Matrix.Identity(4)
        nv, nl, npo = len(me.vertices), len(me.loops), len(me.polygons)
        co = np.empty(nv * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        M3 = np.array(M.to_3x3(), np.float32)
        co = co @ M3.T + np.array(M.translation, np.float32)
        lv = np.empty(nl, np.int32)
        me.loops.foreach_get("vertex_index", lv)
        ls = np.empty(npo, np.int32)
        me.polygons.foreach_get("loop_start", ls)
        lt = np.empty(npo, np.int32)
        me.polygons.foreach_get("loop_total", lt)
        pm = np.empty(npo, np.int32)
        me.polygons.foreach_get("material_index", pm)
        pn = np.empty(npo * 3, np.float32)
        me.polygons.foreach_get("normal", pn)
        Nn = np.array(M.to_3x3().inverted_safe().transposed(), np.float32)
        pn = pn.reshape(-1, 3) @ Nn.T
        pn /= np.maximum(np.linalg.norm(pn, axis=1, keepdims=True), 1e-9)
        order = np.argsort(ls)
        lp = np.empty(nl, np.int32)
        for p in order:                                        # polygone de chaque coin (boucle)
            lp[ls[p]:ls[p] + lt[p]] = p
        P = co[lv]
        N = pn[lp]
        uv = np.zeros((nl, 2), np.float32)
        old = [s.material for s in ob.material_slots]
        slots, slot_of = [], {}

        def slot(mat):
            if mat.name not in slot_of:
                slot_of[mat.name] = len(slots)
                slots.append(mat)
            return slot_of[mat.name]

        new_pm = pm.copy()
        for si, mat in enumerate(old):
            sel_p = pm == si
            if not sel_p.any() or mat is None:
                continue
            sel = sel_p[lp]
            spec = JEU.get(mat.name)
            Ps, Ns = P[sel], N[sel]
            if spec and spec["kind"] == "planar":
                face = spec["face"]
                out = _uv_planar(Ps, planar_params(face, spec.get("shift", 0.0)))
                two = "inner" in spec
                key = face + ("_c" if spec.get("shift") else "")
                tgt = np.full(len(Ps), slot(jm(key, image=tex(face), rough=_rugo(face), repeat=False, cull=two)))
                if "inner" in spec:
                    f2, ax, sg, sh = spec["inner"]
                    inside = Ns[:, {"x": 0, "y": 1, "z": 2}[ax]] * sg > 0.3
                    if inside.any():
                        out[inside] = _uv_planar(Ps[inside], planar_params(f2, sh))
                        tgt[inside] = slot(jm(f2 + ("" if not sh else "_b"), image=tex(f2), rough=0.88, repeat=False, cull=True))
                uv[sel] = out
                pol_t = np.zeros(npo, np.int32)
                pol_t[lp[sel]] = tgt                       # même valeur pour tous les coins d'un polygone
                new_pm[sel_p] = pol_t[sel_p]
                continue
            if spec and spec["kind"] == "tank":
                a_, b_, c_ = TANK_X
                cx = np.where(Ps[:, 0] > (b_ + c_) / 2, c_, np.where(Ps[:, 0] > (a_ + b_) / 2, b_, a_))
                dx, dy = Ps[:, 0] - cx, Ps[:, 1] - TANK_Y
                pz = co[lv][:, 2]
                pc = np.zeros(npo, np.float32)
                np.add.at(pc, lp, pz)
                pc /= np.maximum(lt, 1)
                roof = (pc[lp] > TANK_Z0 + TANK_H + 0.04)[sel]
                U = (np.arctan2(dy, dx) + math.pi) / (2 * math.pi)
                V = (Ps[:, 2] - TANK_Z0) / TANK_H
                # raccord : un polygone à cheval sur u = 0/1 reçoit u + 1 sur ses coins du début
                lps = lp[sel]
                umax = np.full(npo, -1.0, np.float32)
                umin = np.full(npo, 2.0, np.float32)
                np.maximum.at(umax, lps, U)
                np.minimum.at(umin, lps, U)
                wrap = (umax - umin > 0.5)[lps]
                U = np.where(wrap & (U < 0.5), U + 1.0, U)
                out = np.stack([U, V], 1)
                out[roof] = np.stack([(dx[roof] + 2.15) / 4.3, (dy[roof] + 2.15) / 4.3], 1)
                uv[sel] = out
                s_body = slot(jm("cuve_corps", image=tex("cuve_corps"), rough=0.6))
                s_roof = slot(jm("cuve_toit", image=tex("cuve_toit") if os.path.exists(os.path.join(TEX_IA, "tex_cuve_toit.png"))
                                 else tex("cuve_corps"), rough=0.6, repeat=False))
                pol_t = np.zeros(npo, np.int32)
                pol_t[lps] = np.where(roof, s_roof, s_body)
                new_pm[sel_p] = pol_t[sel_p]
                continue
            if spec and spec["kind"] == "repeat":
                ax = spec["axes"]
                k = {"x": 0, "y": 1, "z": 2}
                cu = Ps[:, 0] + Ps[:, 1] if spec["mix_xy"] else Ps[:, k[ax[0]]]
                uv[sel] = np.stack([cu / spec["su"], (Ps[:, k[ax[1]]] - spec["v_off"]) / spec["sv"]], 1)
                new_pm[sel_p] = slot(jm(spec["face"] + ("" if spec["face"] != "plancher_quai" else ""), image=tex(spec["face"]),
                                        rough=0.88))
                continue
            if spec and spec["kind"] == "wall_repeat":
                along_x = np.abs(Ns[:, 1]) > np.abs(Ns[:, 0])
                cu = np.where(along_x, Ps[:, 0], Ps[:, 1])
                uv[sel] = np.stack([cu / spec["su"], (Ps[:, 2] - ZD) / spec["sv"]], 1)
                new_pm[sel_p] = slot(jm(mat.name, image=tex(spec["face"]), rough=0.88))
                continue
            # matériau procédural : projection cubique à l'échelle réelle, tuile cuite
            ax = np.argmax(np.abs(Ns), 1)
            u_ = np.where(ax == 0, Ps[:, 1], Ps[:, 0])
            v_ = np.where(ax == 2, Ps[:, 1], Ps[:, 2])
            uv[sel] = np.stack([u_, v_], 1) / JEU_TUILE
            if mat.name in tiles:
                jmat = jm(mat.name, image=img(tiles[mat.name]), rough=_rugo(mat.name))
            else:
                hexcol = JEU_UNI.get(mat.name, REF.get(mat.name, "6e675c")).lstrip("#")[:6]
                jmat = jm(mat.name, image=_image_unie("jeu_uni_" + mat.name, hexcol, outdir), rough=_rugo(mat.name))
            new_pm[sel_p] = slot(jmat)
        while me.uv_layers:
            me.uv_layers.remove(me.uv_layers[0])
        lay = me.uv_layers.new(name="UVMap")
        lay.data.foreach_set("uv", uv.ravel())
        me.materials.clear()
        for mat in slots:
            me.materials.append(mat)
        me.polygons.foreach_set("material_index", new_pm)
        me.update()
    for m in list(bpy.data.materials):                       # ménage : il ne reste que les matériaux du jeu
        if not m.name.startswith("jeu_") and m.users == 0:
            bpy.data.materials.remove(m)
    SCENE.world = SCENE.world
    print("VERSION JEU :", len(new_mats), "matériaux,", len(done), "maillages")


def sauver_blend(path):
    """Fichier .blend autonome : images empaquetées (grandes PNG passées en JPEG), compressé."""
    from PIL import Image as PImage
    tmp = os.path.join(os.path.dirname(path), "_images_jpeg")
    os.makedirs(tmp, exist_ok=True)
    for img in bpy.data.images:
        fp = bpy.path.abspath(img.filepath) if img.source == "FILE" else ""
        if fp.lower().endswith(".png") and os.path.exists(fp) and os.path.getsize(fp) > 1_500_000 and img.users:
            jp = os.path.join(tmp, os.path.splitext(os.path.basename(fp))[0] + ".jpg")
            PImage.open(fp).convert("RGB").save(jp, quality=92)
            img.filepath = jp
            img.reload()
    bpy.ops.file.pack_all()
    setup_render(32)                                    # réglages des rendus (Cycles, AgX, vue 3/4)
    SCENE.cycles.transparent_max_bounces = 16
    SCENE.view_settings.look = "AgX - Medium High Contrast"
    SCENE.view_settings.exposure = ARGS_EXPO
    SCENE.camera = bpy.data.objects["cam_vue_3_4"]
    SCENE.render.resolution_x, SCENE.render.resolution_y = 1672, 941
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)
    print("BLEND", path, round(os.path.getsize(path) / 1e6, 1), "Mo")


ARGS_EXPO = float(os.environ.get("EXPO", "1.5"))


REF_W = {"face": 1774}


def auto_exposure(name, target=0.36):
    """Petits rendus d'essai : l'exposition est ajustée jusqu'à une luminosité médiane donnée (vue intérieure)."""
    sc = SCENE.render
    keep = (sc.resolution_x, sc.resolution_y, sc.filepath, SCENE.cycles.samples, SCENE.cycles.use_denoising)
    sc.resolution_x, sc.resolution_y = 320, int(320 / VUES[name][4])
    SCENE.cycles.samples, SCENE.cycles.use_denoising = 24, True        # débruité : sinon presque tout est noir
    tmp = os.path.join("/tmp", "_expo_" + name + ".png")
    for _ in range(3):
        sc.filepath = tmp
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(tmp, check_existing=False)
        px = list(im.pixels)
        bpy.data.images.remove(im)
        lum = sorted(0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2] for i in range(0, len(px), 4))
        core = lum[len(lum) // 10:len(lum) * 9 // 10]                # moyenne sans les 10 % extrêmes
        med = max(sum(core) / max(1, len(core)), 1e-3)
        step = max(-2.0, min(2.5, 2.2 * math.log2(target / med)))
        print(f"EXPOSITION {name} : luminosité {med:.3f}, exposition {SCENE.view_settings.exposure:.2f} -> {SCENE.view_settings.exposure + step:.2f}")
        SCENE.view_settings.exposure += step
        if abs(step) < 0.15:
            break
    sc.resolution_x, sc.resolution_y, sc.filepath, SCENE.cycles.samples, SCENE.cycles.use_denoising = keep


def render_views(view, samples, res, outdir):
    setup_render(samples)
    SCENE.cycles.transparent_max_bounces = 16
    SCENE.cycles.volume_bounces = 1
    SCENE.view_settings.look = "AgX - Medium High Contrast"
    SCENE.view_settings.exposure = ARGS_EXPO
    os.makedirs(outdir, exist_ok=True)
    names = list(VUES) if view == "all" else view.split(",")
    for name in names:
        SCENE.camera = bpy.data.objects["cam_" + name]
        SCENE.view_settings.exposure = ARGS_EXPO
        SCENE.cycles.samples = samples
        SCENE.cycles.diffuse_bounces = 4
        if name in VUES_INTERIEURES:
            SCENE.cycles.samples = samples * 2
            SCENE.cycles.diffuse_bounces = 6
            auto_exposure(name)
        w = res if res > 0 else REF_W.get(name, 1672)     # --res 0 : largeur de la photo de référence
        SCENE.render.resolution_x = w
        SCENE.render.resolution_y = int(round(w / VUES[name][4]))
        SCENE.render.filepath = os.path.join(outdir, f"{name}{ARGS.suffix}.png")
        bpy.ops.render.render(write_still=True)
        print("RENDU", SCENE.render.filepath)


if __name__ == "__main__":
    build()
    if ARGS.blend:
        if os.environ.get("JEU") == "1":                 # JEU=1 : version pour moteur de jeu (UV + une image)
            version_jeu(os.path.join(os.path.dirname(os.path.abspath(ARGS.blend)), "_textures_jeu"))
        sauver_blend(os.path.abspath(ARGS.blend))
    if ARGS.view != "none":
        render_views(ARGS.view, ARGS.samples, ARGS.res, ARGS.out)
