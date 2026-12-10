"""
Intérieur du bâtiment : boutiques au rez-de-chaussée, logements meublés aux étages.
Chargé par build_batiment.py (exec dans le même espace de noms : B, Wall, MATS, opening...).

Programme
---------
Rez-de-chaussée  : céréales (x 0,55–3,95), hall + escalier A (3,95–6,6), tissus (6,6–10,04),
                   quincaillerie (10,04–13,6), tailleur (13,6–15,75), épicerie (15,75–19,7).
1er étage        : logement A en duplex (0–3,95, escalier B vers le 2e), palier commun (3,95–6,6),
                   logement B (6,6–12,1), cage de l'escalier C vers la terrasse (12,1–13,2),
                   logement C (13,2–19,7) avec douche/WC.
2e étage         : chambres du logement A (0–6,9), studio (6,9–12,1), terrasse (12,1–19,7).
Accès            : porte du hall -> escalier A -> palier -> galerie de façade (dessert B, C et
                   l'escalier C) -> terrasse -> galerie du 2e -> studio.
"""

GL, GR = 0.74, 0.60                 # sols du RDC : partie gauche, boutiques
F1, F2L, F2M = 3.23, 5.83, 6.43     # sols finis des étages
C0, C1L, C1R, C2L, C2M = 2.98, 5.58, 6.15, 7.55, 8.45   # sous-faces des plafonds

TREMIE_A = (5.45, 6.45, 2.66, 6.30)   # escalier A : RDC -> 1er (monte vers la façade)
TREMIE_B = (0.15, 0.95, 1.30, 4.94)   # escalier B : 1er -> 2e gauche (monte vers l'arrière)
YB = D - 0.03                         # face intérieure des murs arrière en planches (étages)

COLS = []          # boîtes de collision (centre, taille, rotation)
LIGHTS = []


# ----------------------------------------------------------------------------
# Matériaux intérieurs
# ----------------------------------------------------------------------------
def mat_int_paint(name, col, fade="e6e0d0"):
    """Enduit peint intérieur : teinte légèrement nuancée, salissures basses et traces de mains."""
    m, t = new_mat(name)
    REF[name] = col
    v = t.noise(1.2, 5.0, 0.55, t.coord())
    c = t.mix(t.maprange(v, 0.3, 0.75, 0.0, 0.35), srgb(col), srgb(fade))
    patch = t.noise(2.5, 8.0, 0.62, t.coord())
    c = t.mix(t.maprange(patch, 0.58, 0.68, 0.0, 0.35), c, srgb("6e5a44"))
    crack = t.n("ShaderNodeTexVoronoi")
    crack.feature = "DISTANCE_TO_EDGE"
    crack.inputs["Scale"].default_value = 2.0
    t.link(t.coord(), crack.inputs["Vector"])
    cm = t.math("MULTIPLY", t.maprange(crack.outputs["Distance"], 0.0, 0.008, 1.0, 0.0),
                t.maprange(t.noise(1.5, 3.0, 0.5, t.coord()), 0.5, 0.6, 0.0, 1.0))
    c = t.mix(t.math("MULTIPLY", cm, 0.5), c, srgb("4a3c2e"))
    c = weather(t, c, ao_dist=0.4, ground=0.0001, strength=0.55, dust=0.0, edges=0.25, edge_col="cfc6b4",
                streaks=0.12)
    fine = t.noise(70.0, 8.0, 0.7, t.coord())
    h = t.math("SUBTRACT", t.math("MULTIPLY", fine, 0.6), cm)
    t.out(t.o(t.bsdf(c, 0.88, normal=t.bump(h, 0.3, 0.003), spec=0.3)))
    return m


def mat_tiles(name, c1, c2, joint, size=0.3, rough=0.3):
    m, t = new_mat(name)
    REF[name] = c1
    b = t.n("ShaderNodeTexBrick")
    t.link(t.coord(), b.inputs["Vector"])
    b.inputs["Scale"].default_value = 1.0 / size
    b.inputs["Brick Width"].default_value = 1.0
    b.inputs["Row Height"].default_value = 1.0
    b.inputs["Mortar Size"].default_value = 0.025
    b.inputs["Bias"].default_value = 0.0
    b.offset = 0.0
    b.inputs["Color1"].default_value = srgb(c1)
    b.inputs["Color2"].default_value = srgb(c2)
    b.inputs["Mortar"].default_value = srgb(joint)
    c = b.outputs["Color"]
    c = weather(t, c, ao_dist=0.4, ground=0.0001, strength=0.5, dust=0.15, edges=0.0, streaks=0.0)
    stain = t.noise(2.0, 6.0, 0.6, t.coord())
    c = t.mix(t.maprange(stain, 0.55, 0.75, 0.0, 0.35), c, srgb("6b5a45"))
    r = t.maprange(b.outputs["Fac"], 0.0, 1.0, rough, 0.9)
    t.out(t.o(t.bsdf(c, r, normal=t.bump(t.math("SUBTRACT", 1.0, b.outputs["Fac"]), 0.4, 0.004), spec=0.5)))
    return m


def mat_checker(name, c1, c2, scale=3.0):
    m, t = new_mat(name)
    REF[name] = c1
    ch = t.n("ShaderNodeTexChecker")
    t.link(t.coord(), ch.inputs["Vector"])
    ch.inputs["Scale"].default_value = scale
    ch.inputs["Color1"].default_value = srgb(c1)
    ch.inputs["Color2"].default_value = srgb(c2)
    c = weather(t, ch.outputs["Color"], ao_dist=0.4, ground=0.0001, strength=0.5, dust=0.2, edges=0.0, streaks=0.0)
    wear = t.noise(1.5, 6.0, 0.6, t.coord())
    c = t.mix(t.maprange(wear, 0.55, 0.7, 0.0, 0.5), c, srgb("5a4a3a"))
    t.out(t.o(t.bsdf(c, 0.45, spec=0.4)))
    return m


def mat_stripes(name, cols, scale=6.0, rough=0.8):
    """Rayures tissées (nattes plastique, pagnes rayés)."""
    m, t = new_mat(name)
    REF[name] = cols[0]
    w = t.n("ShaderNodeTexWave")
    w.wave_type = "BANDS"
    w.bands_direction = "X"
    w.inputs["Scale"].default_value = scale
    w.inputs["Distortion"].default_value = 0.5
    t.link(t.coord(), w.inputs["Vector"])
    stops = [(i / (len(cols) - 1) * 0.9 + 0.05, srgb(c)) for i, c in enumerate(cols)]
    rr = t.n("ShaderNodeValToRGB")
    rr.color_ramp.interpolation = "CONSTANT"
    cr = rr.color_ramp
    cr.elements[0].position = 0.0
    cr.elements[0].color = srgb(cols[0])
    cr.elements[1].position = 0.99
    cr.elements[1].color = srgb(cols[-1])
    for p, c in stops[1:-1]:
        e = cr.elements.new(p)
        e.color = c
    t.link(w.outputs["Fac"], rr.inputs["Fac"])
    weave = t.noise(300.0, 2.0, 0.5, t.coord())
    c = t.mix(1.0, rr.outputs["Color"], t.maprange(weave, 0.3, 0.7, 0.8, 1.05), "MULTIPLY")
    c = weather(t, c, ao_dist=0.3, ground=0.0001, strength=0.4, dust=0.1, edges=0.0, streaks=0.0)
    t.out(t.o(t.bsdf(c, rough, normal=t.bump(weave, 0.2, 0.001), spec=0.3)))
    return m


def mat_wax(name, cols, scale=4.0):
    """Pagne wax : motifs ronds et vagues très colorés."""
    m, t = new_mat(name)
    REF[name] = cols[0]
    vo = t.n("ShaderNodeTexVoronoi")
    vo.inputs["Scale"].default_value = scale
    t.link(t.coord(), vo.inputs["Vector"])
    w = t.n("ShaderNodeTexWave")
    w.wave_type = "RINGS"
    w.inputs["Scale"].default_value = scale * 0.7
    w.inputs["Distortion"].default_value = 3.0
    t.link(t.coord(), w.inputs["Vector"])
    f = t.math("ADD", t.math("MULTIPLY", t.o(vo, "Distance"), 0.6), t.math("MULTIPLY", w.outputs["Fac"], 0.4))
    c = t.ramp(f, [(0.0, srgb(cols[0])), (0.3, srgb(cols[1])), (0.55, srgb(cols[2])), (0.8, srgb(cols[3]))])
    c = weather(t, c, ao_dist=0.25, ground=0.0001, strength=0.45, dust=0.05, edges=0.0, streaks=0.0)
    p = t.bsdf(c, 0.85, spec=0.25)
    if "Sheen Weight" in p.inputs:
        p.inputs["Sheen Weight"].default_value = 0.4
    t.out(t.o(p))
    return m


def mat_rainbow(name, sat=0.65, val=0.75, rough=0.5, label=False):
    """Couleur aléatoire par pièce (marchandises, rouleaux de tissu)."""
    m, t = new_mat(name)
    REF[name] = "a06a4a"
    hsv = t.n("ShaderNodeCombineColor")
    hsv.mode = "HSV"
    t.link(t.island(), hsv.inputs[0])
    hsv.inputs[1].default_value = sat
    v = t.maprange(t.objrand(), 0.0, 1.0, val * 0.8, val)
    t.link(v, hsv.inputs[2])
    c = hsv.outputs[0]
    if label:
        # étiquette imprimée : bande claire, petits caractères sombres, logo de couleur
        z = t.sep(t.coord()).outputs[2]
        band = t.n("ShaderNodeTexWave")
        band.bands_direction = "Z"
        band.inputs["Scale"].default_value = 9.0
        t.link(t.coord(), band.inputs["Vector"])
        bm = t.maprange(band.outputs["Fac"], 0.55, 0.6, 0.0, 1.0)
        c = t.mix(t.math("MULTIPLY", bm, 0.85), c, srgb("ece6d6"))
        txt = t.noise(160.0, 1.0, 0.5, t.coord((1, 1, 3)))
        c = t.mix(t.math("MULTIPLY", t.maprange(txt, 0.55, 0.6, 0.0, 0.8), bm), c, srgb("1a1a1a"))
        logo = t.n("ShaderNodeCombineColor")
        logo.mode = "HSV"
        t.link(t.math("FRACT", t.math("ADD", t.island(), 0.37)), logo.inputs[0])
        logo.inputs[1].default_value = 0.9
        logo.inputs[2].default_value = 0.55
        lm = t.maprange(t.noise(9.0, 2.0, 0.5, t.coord()), 0.62, 0.66, 0.0, 1.0)
        c = t.mix(t.math("MULTIPLY", lm, 0.9), c, logo.outputs[0])
    c = weather(t, c, ao_dist=0.3, ground=0.0001, strength=0.5, dust=0.25, edges=0.0, streaks=0.0)
    t.out(t.o(t.bsdf(c, rough, spec=0.4)))
    return m


def mat_metal_simple(name, col, rough=0.35, metal=1.0):
    m, t = new_mat(name)
    REF[name] = col
    v = t.noise(4.0, 6.0, 0.6, t.coord())
    c = t.mix(t.maprange(v, 0.4, 0.7, 0.0, 0.4), srgb(col), srgb("5a554c"))
    c = weather(t, c, ao_dist=0.25, ground=0.0001, strength=0.5, dust=0.35, edges=0.0, streaks=0.1)
    r = t.maprange(v, 0.3, 0.7, rough, rough + 0.25)
    t.out(t.o(t.bsdf(c, r, metal, spec=0.5)))
    return m


def mat_emit(name, col, strength):
    m, t = new_mat(name)
    REF[name] = col
    e = t.n("ShaderNodeEmission")
    e.inputs["Color"].default_value = srgb(col)
    e.inputs["Strength"].default_value = strength
    t.out(e.outputs[0])
    return m


def mat_net(name):
    m, t = new_mat(name)
    REF[name] = "e8e8e8"
    tr = t.n("ShaderNodeBsdfTransparent")
    p = t.bsdf(srgb("e6e6e0"), 0.9)
    ms = t.n("ShaderNodeMixShader")
    ms.inputs[0].default_value = 0.22
    t.link(tr.outputs[0], ms.inputs[1])
    t.link(t.o(p), ms.inputs[2])
    t.out(ms.outputs[0])
    return m


def build_interior_materials():
    mat_int_paint("int_creme", "d2c4a0")
    mat_int_paint("int_vert", "9db49a")
    mat_int_paint("int_bleu", "8fb0c2")
    mat_int_paint("int_rose", "d0a594")
    mat_int_paint("int_jaune", "d8c27e")
    mat_int_paint("int_blanc", "d6d3c8")
    mat_concrete("chape", "8e887d")
    mat_tiles("carrelage", "d8d0c0", "cdc3b0", "77706a", 0.3, 0.25)
    mat_tiles("carrelage_bleu", "6f9cc0", "86afcf", "d0d0c8", 0.15, 0.2)
    mat_checker("lino", "8a6448", "5f7a5e", 3.3)
    mat_stripes("natte", ["b8322a", "e2c23a", "2f7a46", "e8e2d0", "2a4f8a"], 5.0)
    mat_stripes("natte_2", ["2a7a8a", "e8d8a0", "8a2a5a", "e8d8a0"], 7.0)
    mat_wax("pagne_1", ["e0662a", "1d3f8a", "f2c84a", "2a8a5a"], 4.0)
    mat_wax("pagne_2", ["2a7a3a", "f0d040", "c02a2a", "1a1a1a"], 5.0)
    mat_wax("pagne_3", ["6a2a8a", "e8b84a", "2a2a6a", "e86a8a"], 3.5)
    mat_fabric("mousse", "d8cfb8", stain="a89878")
    mat_fabric("fauteuil", "6e2f2a", stain="4a2420")
    mat_fabric("fauteuil_2", "3a4f6a", stain="2a3448")
    mat_rainbow("produits", 0.85, 0.62, 0.35, label=True)
    mat_rainbow("tissus_varies", 0.8, 0.6, 0.85)
    mat_wood("bois_meuble", "6a3f24", "3a2214", "8f5a36", rough=0.45, grime_s=0.45, dust=0.2)
    mat_wood("plafond", "b8a07a", "8a7454", "cdb894", rough=0.8, grime_s=0.4, dust=0.0)
    mat_painted("porte_int", "7a4a2a", fade="a07858", peel=0.3, scale=3.0, grime_s=0.5)
    mat_painted("armoire", "6f8a8f", base="4a4a48", fade="a3b0ae", peel=0.25, scale=4.0, grime_s=0.5)
    mat_metal_simple("metal_alu", "b9b9b6", 0.3)
    mat_metal_simple("metal_noir", "1c1c1e", 0.45, 0.6)
    mat_plastic("metal_blanc", "dcdad2", 0.35, dust=0.4)
    mat_plastic("ecran", "050506", 0.08, dust=0.1)
    mat_plastic("bouteille_gaz", "2f5c8f", 0.4)
    mat_fabric("sac_ciment", "a59f90", stain="7a7468")
    mat_concrete("grain", "c9b27a")
    mat_emit("ampoule", "fff1d8", 40.0)
    mat_emit("neon", "eef6ff", 25.0)
    mat_net("moustiquaire")
    mat_wax("poster", ["2a6ab0", "e8e0d0", "c03030", "f0c030"], 2.0)


# ----------------------------------------------------------------------------
# Structure
# ----------------------------------------------------------------------------
def col_box(x0, x1, y0, y1, z0, z1):
    COLS.append((Vector(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)), (abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)), None))


def _cuts(a0, a1, holes):
    return sorted({a0, a1, *[h for hh in holes for h in hh if a0 < h < a1]})


def slab(x0, x1, y0, y1, z0, z1, mat, holes=(), collide=True):
    """Plancher découpé autour des trémies (x0, x1, y0, y1)."""
    xs = _cuts(x0, x1, [(h[0], h[1]) for h in holes])
    for a, b in zip(xs, xs[1:]):
        hy = [(h[2], h[3]) for h in holes if h[0] < b - 1e-3 and h[1] > a + 1e-3]
        for c, d in _subtract(y0, y1, hy):
            B.aabb(mat, a, b, c, d, z0, z1)
            if collide:
                col_box(a, b, c, d, z0, z1)


def joists(x0, x1, y0, y1, ztop, holes=(), step=0.6, mat="bois_sombre"):
    x = x0 + step / 2
    while x < x1:
        hy = [(h[2] - 0.05, h[3] + 0.05) for h in holes if h[0] - 0.06 < x < h[1] + 0.06]
        for c, d in _subtract(y0, y1, hy):
            B.aabb(mat, x - 0.04, x + 0.04, c, d, ztop - 0.17, ztop)
        x += step


def partition(axis, fixed, a0, a1, z0, z1, mat, doors=(), t=0.1, door_mat="porte_int", opened=(), curtains=(),
              hd=2.05):
    """Cloison droite. axis 'x' : le long de x à y = fixed ; axis 'y' : le long de y à x = fixed.
    doors : intervalles (s0, s1) ; opened : angles d'ouverture (degrés) pour chaque porte ;
    curtains : indices des portes fermées par un rideau au lieu d'un vantail."""
    def wbox(m, s0, s1, za, zb, th=t):
        if axis == "x":
            B.aabb(m, s0, s1, fixed - th / 2, fixed + th / 2, za, zb)
            return (s0, s1, fixed - th / 2, fixed + th / 2, za, zb)
        B.aabb(m, fixed - th / 2, fixed + th / 2, s0, s1, za, zb)
        return (fixed - th / 2, fixed + th / 2, s0, s1, za, zb)

    for s0, s1 in _subtract(a0, a1, list(doors)):
        col_box(*wbox(mat, s0, s1, z0, z1))
    wall = Wall((0, fixed, 0), "x") if axis == "x" else Wall((fixed, 0, 0), "y", inward=1)
    for i, (s0, s1) in enumerate(doors):
        top = min(z0 + hd, z1)
        if top < z1:
            col_box(*wbox(mat, s0, s1, top, z1))
        for s in (s0 - 0.03, s1 + 0.03):   # chambranle
            wbox("bois_meuble", s - 0.03, s + 0.03, z0, top + 0.04, t + 0.03)
        wbox("bois_meuble", s0 - 0.06, s1 + 0.06, top, top + 0.06, t + 0.03)
        if i in curtains:
            mat_c = random.choice(["pagne_1", "pagne_2", "pagne_3", "rideau_rouge"])
            cloth(f"rideau_porte_{axis}_{fixed:.2f}_{s0:.2f}", s0, s1, fixed, top - 0.02, hd - 0.12, mat_c, axis=axis,
                  folds=0.03, sag=0.02, nu=24, nv=20)
        else:
            ob = door_leaf(wall, s0 + 0.005, s1 - 0.005, z0 + 0.01, top - 0.01, door_mat, 0.0, hinge="left",
                           panel=False)
            ang = opened[i] if i < len(opened) else 0
            if ang:
                ob.rotation_euler.z = math.radians(ang) * (1 if ob["angle_ouverture_deg"] > 0 else -1)


def stair(x0, x1, yb, yt, zb, zt, n, mat="bois_meuble", rail=None, solid=False, stringer_mat="bois_sombre"):
    """Escalier droit le long de y. n hauteurs de marche ; la dernière arrive au plancher en yt."""
    sgn = 1 if yt > yb else -1
    rise = (zt - zb) / n
    going = abs(yt - yb) / (n - 1)
    w = x1 - x0
    if solid:
        # escalier maçonné : un seul volume = profil en marches extrudé sur la largeur
        prof = [(yb, zb), (yb, zb + rise)]
        for i in range(n - 1):
            y_next = yb + sgn * (i + 1) * going
            prof += [(y_next, zb + (i + 1) * rise), (y_next, zb + (i + 2) * rise)]
        prof += [(yt, zb)]
        bm = bmesh.new()
        left = [bm.verts.new((x0, y, z)) for y, z in prof]
        right = [bm.verts.new((x1, y, z)) for y, z in prof]
        bm.faces.new(left)
        bm.faces.new(list(reversed(right)))
        k = len(prof)
        for i in range(k):
            j = (i + 1) % k
            bm.faces.new((left[i], left[j], right[j], right[i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new(f"escalier_{x0:.2f}")
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(f"escalier_{x0:.2f}", me)
        ob.data.materials.append(MATS[mat])
        SCENE.collection.objects.link(ob)
        md = ob.modifiers.new("bevel", "BEVEL")
        md.width = 0.01
        md.limit_method = "ANGLE"
    for i in range(n - 1 if not solid else 0):
        ya = yb + sgn * i * going
        yc = ya + sgn * going
        ztop = zb + (i + 1) * rise
        lo, hi = min(ya, yc), max(ya, yc)
        if True:
            B.aabb(mat, x0 + 0.04, x1 - 0.04, lo - (0.025 if sgn > 0 else 0), hi + (0.025 if sgn < 0 else 0),
                   ztop - 0.04, ztop)
            B.aabb(mat, x0 + 0.05, x1 - 0.05, ya - 0.01, ya + 0.01, ztop - rise, ztop - 0.04)
    L = math.hypot(yt - yb, zt - zb)
    ang = math.atan2(zt - zb, (yt - yb))
    Rr = Matrix.Rotation(ang, 3, "X")
    mid = Vector(((x0 + x1) / 2, (yb + yt) / 2, (zb + zt) / 2))
    if not solid:
        for x in (x0 + 0.025, x1 - 0.025):
            B.box(stringer_mat, (x, mid.y, mid.z - 0.06), (0.05, L, 0.28), Rr)
    COLS.append((Vector((mid.x, mid.y, mid.z - rise / 2)), (w, L, 0.12), Rr))
    if rail:
        xr = x0 + 0.03 if rail == "x0" else x1 - 0.03
        B.box("bois_meuble", (xr, mid.y, mid.z + 0.9), (0.06, L, 0.06), Rr)
        for i in range(n - 1):
            y = yb + sgn * (i + 0.5) * going
            zt_i = zb + (i + 1) * rise
            B.aabb("bois_meuble", xr - 0.015, xr + 0.015, y - 0.015, y + 0.015, zt_i, zt_i + 0.88)
        for y, z in ((yb, zb + rise), (yt, zt)):
            B.aabb("bois_meuble", xr - 0.045, xr + 0.045, y - 0.045, y + 0.045, z, z + 1.0)
        COLS.append((Vector((xr, mid.y, mid.z + 0.5)), (0.06, L, 1.0), Rr))


def rail_line(p0, p1, z, h=0.95, mat="bois_meuble"):
    railing(p0, p1, z, h, mat, spacing=0.12, post_every=1.2)
    p0, p1 = Vector(p0), Vector(p1)
    col_box(min(p0.x, p1.x) - 0.03, max(p0.x, p1.x) + 0.03, min(p0.y, p1.y) - 0.03, max(p0.y, p1.y) + 0.03, z, z + h)


# ----------------------------------------------------------------------------
# Mobilier (repère local : origine au sol, l'objet « regarde » vers -y local)
# ----------------------------------------------------------------------------
class F:
    def __init__(self, x, y, z, rot=0.0):
        self.o = Vector((x, y, z))
        self.R = Matrix.Rotation(math.radians(rot), 3, "Z")

    def p(self, lx, ly, lz):
        return self.o + self.R @ Vector((lx, ly, lz))

    def b(self, mat, lx, ly, lz, sx, sy, sz, rx=0.0, ry=0.0, rz=0.0):
        B.box(mat, self.p(lx, ly, lz), (sx, sy, sz), self.R @ Euler((rx, ry, rz)).to_matrix())

    def c(self, mat, lx, ly, lz, r, h, rx=0.0, ry=0.0, seg=12):
        B.cyl(mat, self.p(lx, ly, lz), r, h, self.R @ Euler((rx, ry, 0)).to_matrix(), seg)


def bed(x, y, z, rot=0.0, w=1.4, l=1.95, cover="pagne_1"):
    f = F(x, y, z, rot)
    f.b("bois_meuble", 0, 0, 0.26, w + 0.08, l + 0.08, 0.08)
    for sx in (-1, 1):
        for sy in (-1, 1):
            f.b("bois_meuble", sx * (w / 2), sy * (l / 2), 0.13, 0.07, 0.07, 0.26)
    f.b("bois_meuble", 0, l / 2 + 0.05, 0.6, w + 0.14, 0.06, 1.0)
    f.b("bois_meuble", 0, -l / 2 - 0.05, 0.38, w + 0.14, 0.05, 0.5)
    f.b("mousse", 0, 0, 0.4, w, l, 0.2)
    f.b(cover, 0, -0.18, 0.515, w + 0.05, l * 0.72, 0.03)
    f.b(cover, w / 2 + 0.02, -0.18, 0.4, 0.02, l * 0.72, 0.25)
    f.b(cover, -w / 2 - 0.02, -0.18, 0.4, 0.02, l * 0.72, 0.25)
    n = 2 if w > 1.1 else 1
    for i in range(n):
        f.b("linge_blanc", (i - (n - 1) / 2) * w / 2, l / 2 - 0.25, 0.56, w / n - 0.12, 0.34, 0.12)


def mosquito_net(name, x, y, zc, zb, w=1.6, l=2.1):
    """Moustiquaire accrochée au plafond : cône tronqué ouvert."""
    prof = [(0.12, 0.0), (0.18, -0.12)]
    for k in range(1, 9):
        t = k / 8
        prof.append((0.18 + t * (max(w, l) / 2 - 0.1), -0.12 - t * (zc - zb - 0.12)))
    ob = lathe(name, [(r, z) for r, z in prof], "moustiquaire", (x, y, zc), segs=32, cap=False)
    ob.scale = (w / max(w, l), l / max(w, l), 1.0)
    return ob


def table(x, y, z, rot=0.0, w=1.2, d=0.7, h=0.75, mat="bois_meuble", nappe=None):
    f = F(x, y, z, rot)
    f.b(mat, 0, 0, h - 0.02, w, d, 0.04)
    for sx in (-1, 1):
        for sy in (-1, 1):
            f.b(mat, sx * (w / 2 - 0.05), sy * (d / 2 - 0.05), (h - 0.04) / 2, 0.05, 0.05, h - 0.04)
    f.b(mat, 0, d / 2 - 0.05, h - 0.1, w - 0.1, 0.02, 0.08)
    if nappe:
        f.b(nappe, 0, 0, h + 0.003, w + 0.1, d + 0.1, 0.006)
        f.b(nappe, 0, -d / 2 - 0.05, h - 0.12, w + 0.1, 0.006, 0.24)


def chair_w(x, y, z, rot=0.0, mat="bois_meuble"):
    f = F(x, y, z, rot)
    f.b(mat, 0, 0, 0.45, 0.42, 0.42, 0.03)
    for sx in (-1, 1):
        for sy in (-1, 1):
            f.b(mat, sx * 0.18, sy * 0.18, 0.22, 0.035, 0.035, 0.45)
    for sx in (-1, 1):
        f.b(mat, sx * 0.18, 0.18, 0.7, 0.035, 0.035, 0.5)
    for zz in (0.62, 0.78, 0.92):
        f.b(mat, 0, 0.18, zz, 0.38, 0.02, 0.06)


def stool(x, y, z, mat="bois_meuble"):
    B.cyl(mat, (x, y, z + 0.3), 0.15, 0.04, seg=14)
    for a in (0, 2.1, 4.2):
        B.box(mat, (x + 0.1 * math.cos(a), y + 0.1 * math.sin(a), z + 0.14), (0.03, 0.03, 0.28))


def sofa(x, y, z, rot=0.0, w=1.9, mat="fauteuil", seats=3):
    f = F(x, y, z, rot)
    f.b("bois_meuble", 0, 0, 0.1, w, 0.8, 0.2)
    f.b(mat, 0, 0.3, 0.62, w, 0.22, 0.65)
    for sx in (-1, 1):
        f.b(mat, sx * (w / 2 - 0.09), -0.02, 0.4, 0.18, 0.76, 0.42)
    cw = (w - 0.36) / seats
    for i in range(seats):
        f.b(mat, -w / 2 + 0.18 + cw * (i + 0.5), -0.07, 0.3, cw - 0.02, 0.62, 0.2)
        f.b(mat, -w / 2 + 0.18 + cw * (i + 0.5), 0.15, 0.55, cw - 0.04, 0.14, 0.38, rx=-0.15)
    f.b("pagne_2", 0, 0.38, 0.97, w * 0.6, 0.06, 0.02)


def coffee_table(x, y, z, rot=0.0):
    table(x, y, z, rot, 1.0, 0.55, 0.42, "bois_meuble")
    f = F(x, y, z, rot)
    f.b("verre", 0, 0, 0.425, 0.96, 0.5, 0.01)
    f.c("plastique_rouge", 0.25, 0.05, 0.5, 0.04, 0.12)
    f.c("metal_alu", -0.2, -0.05, 0.47, 0.12, 0.04, seg=16)


def tv_unit(x, y, z, rot=0.0):
    f = F(x, y, z, rot)
    f.b("bois_meuble", 0, 0, 0.27, 1.3, 0.42, 0.54)
    f.b("bois_sombre", -0.3, -0.212, 0.27, 0.55, 0.01, 0.4)
    f.b("bois_sombre", 0.3, -0.212, 0.27, 0.55, 0.01, 0.4)
    f.b("metal_noir", 0, 0.05, 0.56, 0.3, 0.2, 0.04)
    f.b("metal_noir", 0, 0.05, 0.62, 0.06, 0.06, 0.1)
    f.b("metal_noir", 0, 0.05, 0.98, 1.02, 0.06, 0.6)
    f.b("ecran", 0, 0.018, 0.98, 0.98, 0.01, 0.56)
    f.b("metal_noir", 0.45, 0.0, 0.58, 0.22, 0.16, 0.06)   # décodeur
    f.b("metal_alu", -0.45, 0.0, 0.62, 0.25, 0.12, 0.12)   # radio


def shelf(x, y, z, rot=0.0, w=1.6, d=0.4, h=2.0, n=5, mat="bois_meuble", fill=None):
    f = F(x, y, z, rot)
    for sx in (-1, 1):
        f.b(mat, sx * (w / 2 - 0.015), 0, h / 2, 0.03, d, h)
    f.b(mat, 0, d / 2 - 0.005, h / 2, w, 0.01, h)
    for i in range(n):
        zz = 0.1 + i * (h - 0.15) / (n - 1)
        f.b(mat, 0, 0, zz, w - 0.03, d, 0.025)
        if fill and i < n - 1:
            fill(f, zz + 0.0125, w - 0.06, d, (h - 0.15) / (n - 1) - 0.03, i)


def fill_boxes(f, z, w, d, hmax, i):
    x = -w / 2
    while x < w / 2 - 0.08:
        bw = random.uniform(0.06, 0.2)
        bh = random.uniform(0.08, min(0.3, hmax))
        if random.random() < 0.9:
            f.b("produits", x + bw / 2, random.uniform(-0.03, 0.03), z + bh / 2, bw - 0.008, d * random.uniform(0.5, 0.9), bh,
                rz=random.gauss(0, 0.05))
        x += bw


def fill_cans(f, z, w, d, hmax, i):
    x = -w / 2 + 0.05
    while x < w / 2 - 0.05:
        r = random.uniform(0.035, 0.06)
        h = random.uniform(0.08, min(0.22, hmax))
        mat = random.choice(["produits", "metal_alu", "produits"])
        for yy in (-d / 4, d / 4):
            if random.random() < 0.85:
                f.c(mat, x, yy, z + h / 2, r, h, seg=10)
        x += 2 * r + 0.01


def fill_bottles(f, z, w, d, hmax, i):
    x = -w / 2 + 0.04
    while x < w / 2 - 0.04:
        h = random.uniform(0.2, min(0.32, hmax))
        mat = random.choice(["plastique_rouge", "plastique_vert", "plastique_jaune", "verre", "produits"])
        f.c(mat, x, 0, z + h / 2, 0.035, h, seg=10)
        x += 0.08


def fill_rolls(f, z, w, d, hmax, i):
    """Rouleaux de tissu couchés."""
    n = int(w / 0.13)
    for k in range(n):
        r = 0.055
        f.c("tissus_varies", -w / 2 + 0.07 + k * 0.13, 0, z + r, r, d * 0.95, rx=math.pi / 2, seg=12)
        if hmax > 0.25 and random.random() < 0.6:
            f.c("tissus_varies", -w / 2 + 0.13 + k * 0.13, 0, z + 3 * r, r, d * 0.95, rx=math.pi / 2, seg=12)


def fill_paint(f, z, w, d, hmax, i):
    x = -w / 2 + 0.1
    while x < w / 2 - 0.1:
        r = random.choice([0.09, 0.12, 0.15])
        f.c("metal_alu", x, 0, z + 0.12 if r < 0.1 else z + 0.18, r, 0.24 if r < 0.1 else 0.34, seg=14)
        f.c("produits", x, -r + 0.01, z + 0.15, r * 0.6, 0.12, rx=math.pi / 2, seg=4)   # étiquette
        x += 2 * r + 0.03


def fill_pots(f, z, w, d, hmax, i):
    x = -w / 2 + 0.12
    while x < w / 2 - 0.1:
        r = random.uniform(0.08, 0.15)
        h = random.uniform(0.08, min(0.2, hmax))
        f.c(random.choice(["metal_alu", "metal_alu", "plastique_rouge", "plastique_bleu"]), x, 0, z + h / 2, r, h, seg=16)
        x += 2 * r + 0.03


def wardrobe(x, y, z, rot=0.0, w=1.0, d=0.55, h=1.9, mat="armoire"):
    f = F(x, y, z, rot)
    f.b(mat, 0, 0, h / 2 + 0.05, w, d, h)
    f.b("bois_sombre", 0, -d / 2 - 0.002, h / 2 + 0.05, 0.006, 0.004, h - 0.1)
    for sx in (-1, 1):
        f.b("metal_alu", sx * 0.05, -d / 2 - 0.015, h / 2 + 0.1, 0.02, 0.02, 0.18)
    for sx in (-1, 1):
        f.b("metal_noir", sx * (w / 2 - 0.05), 0, 0.025, 0.05, d - 0.1, 0.05)
    f.b("sac_jute", 0.1, 0, h + 0.17, w * 0.7, d * 0.8, 0.25)   # valise / sacs dessus


def counter(x, y, z, rot=0.0, w=1.8, d=0.6, h=1.0, mat="bois_meuble"):
    f = F(x, y, z, rot)
    f.b(mat, 0, 0, h / 2, w, d, h)
    f.b("bois_sombre", 0, 0.02, h + 0.02, w + 0.08, d + 0.1, 0.04)
    for k in range(int(w / 0.12)):
        f.b(mat, -w / 2 + 0.06 + k * 0.12, -d / 2 - 0.006, h / 2, 0.1, 0.01, h - 0.05)


def fridge(x, y, z, rot=0.0, h=1.5):
    f = F(x, y, z, rot)
    f.b("metal_blanc", 0, 0, h / 2, 0.6, 0.65, h)
    f.b("metal_noir", 0, -0.326, h * 0.68, 0.58, 0.005, 0.006)
    f.b("metal_alu", 0.24, -0.34, h * 0.8, 0.03, 0.03, 0.3)
    f.b("metal_alu", 0.24, -0.34, h * 0.4, 0.03, 0.03, 0.3)


def freezer(x, y, z, rot=0.0):
    f = F(x, y, z, rot)
    f.b("metal_blanc", 0, 0, 0.43, 1.1, 0.62, 0.86)
    f.b("metal_blanc", 0, 0, 0.89, 1.12, 0.64, 0.06)
    f.b("metal_alu", 0, -0.33, 0.84, 0.3, 0.03, 0.04)


def gas_cooker(x, y, z):
    B.cyl("bouteille_gaz", (x, y, z + 0.25), 0.15, 0.5, seg=16)
    B.cyl("bouteille_gaz", (x, y, z + 0.52), 0.1, 0.04, seg=16)
    B.cyl("metal_noir", (x, y, z + 0.58), 0.16, 0.06, seg=16)
    B.cyl("metal_alu", (x, y, z + 0.72), 0.17, 0.22, seg=18)    # marmite
    B.cyl("metal_alu", (x, y, z + 0.84), 0.175, 0.015, seg=18)


def charcoal_stove(x, y, z):
    B.cyl("metal_noir", (x, y, z + 0.14), 0.16, 0.28, seg=12)
    B.cyl("metal_alu", (x, y, z + 0.36), 0.15, 0.16, seg=16)


def basin(x, y, z, r=0.25, h=0.14, mat="plastique_bleu"):
    B.cyl(mat, (x, y, z + h / 2), r, h, seg=18)


def kettle(x, y, z, mat="plastique_vert"):
    B.cyl(mat, (x, y, z + 0.1), 0.09, 0.2, seg=12)
    B.box(mat, (x + 0.12, y, z + 0.14), (0.14, 0.02, 0.02), Matrix.Rotation(0.6, 3, "Y"))
    B.box(mat, (x - 0.06, y, z + 0.24), (0.1, 0.02, 0.02))


def natte(x0, x1, y0, y1, z, mat="natte"):
    B.aabb(mat, x0, x1, y0, y1, z, z + 0.008)


def poster(x, y, z, axis, w=0.5, h=0.7, mat="poster"):
    if axis == "x":
        B.aabb(mat, x - w / 2, x + w / 2, y - 0.004, y + 0.004, z - h / 2, z + h / 2)
    else:
        B.aabb(mat, x - 0.004, x + 0.004, y - w / 2, y + w / 2, z - h / 2, z + h / 2)


def fan(x, y, zc):
    B.aabb("metal_blanc", x - 0.012, x + 0.012, y - 0.012, y + 0.012, zc - 0.35, zc)
    B.cyl("metal_blanc", (x, y, zc - 0.4), 0.1, 0.12, seg=16)
    a0 = random.uniform(0, 2)
    for k in range(3):
        a = a0 + k * 2 * math.pi / 3
        B.box("metal_blanc", (x + 0.38 * math.cos(a), y + 0.38 * math.sin(a), zc - 0.4), (0.6, 0.12, 0.008),
              Matrix.Rotation(a, 3, "Z") @ Matrix.Rotation(0.12, 3, "X"))


def bulb(name, x, y, zc, power=35.0, drop=0.35):
    B.aabb("cable", x - 0.004, x + 0.004, y - 0.004, y + 0.004, zc - drop, zc)
    B.cyl("metal_noir", (x, y, zc - drop - 0.03), 0.018, 0.05, seg=10)
    B.cyl("ampoule", (x, y, zc - drop - 0.09), 0.03, 0.08, seg=12)
    li = bpy.data.lights.new(name, "POINT")
    li.energy = power * 12.0         # ampoule « 35 » ≈ 420 W Blender : pièce éclairée comme par une ampoule de 75-100 W
    li.shadow_soft_size = 0.03
    li.color = (1.0, 0.82, 0.6)
    ob = bpy.data.objects.new("Lum_" + name, li)
    ob.location = (x, y, zc - drop - 0.16)   # sous l'ampoule : la lampe ne doit pas être enfermée dans son maillage
    SCENE.collection.objects.link(ob)
    LIGHTS.append(ob)


def neon(name, x, y, zc, length=1.2, power=55.0, rot=0.0):
    R = Matrix.Rotation(math.radians(rot), 3, "Z")
    B.box("metal_blanc", (x, y, zc - 0.03), (length + 0.06, 0.1, 0.04), R)
    B.cyl("neon", (x, y, zc - 0.07), 0.016, length, R @ Matrix.Rotation(math.pi / 2, 3, "Y"), seg=8)
    li = bpy.data.lights.new(name, "AREA")
    li.shape = "RECTANGLE"
    li.size = length
    li.size_y = 0.05
    li.energy = power * 4.0
    li.color = (0.92, 0.97, 1.0)
    ob = bpy.data.objects.new("Lum_" + name, li)
    ob.location = (x, y, zc - 0.09)
    ob.rotation_euler = (0, 0, math.radians(rot))
    SCENE.collection.objects.link(ob)
    LIGHTS.append(ob)


def moto(x, y, z, rot=0.0):
    f = F(x, y, z, rot)
    for ly in (-0.65, 0.62):
        f.c("cable", 0, ly, 0.3, 0.3, 0.09, ry=math.pi / 2, seg=20)
        f.c("metal_alu", 0, ly, 0.3, 0.12, 0.1, ry=math.pi / 2, seg=12)
    f.b("plastique_rouge", 0, -0.62, 0.62, 0.14, 0.35, 0.05, rx=0.3)    # garde-boue
    f.b("metal_noir", 0, 0.0, 0.55, 0.12, 1.0, 0.12, rx=-0.15)
    f.b("plastique_rouge", 0, 0.1, 0.62, 0.32, 0.6, 0.22)
    f.b("metal_noir", 0, 0.25, 0.82, 0.28, 0.55, 0.08)                   # selle
    f.b("metal_noir", 0, -0.55, 0.75, 0.05, 0.05, 0.55, rx=0.35)
    f.b("metal_noir", 0, -0.66, 1.02, 0.7, 0.04, 0.04)                   # guidon
    f.b("plastique_rouge", 0, -0.7, 0.92, 0.22, 0.12, 0.18)
    f.b("metal_alu", 0.14, 0.35, 0.35, 0.06, 0.6, 0.06, rx=0.2)         # pot d'échappement


def sewing_table(x, y, z, rot=0.0):
    f = F(x, y, z, rot)
    table(x, y, z, rot, 0.9, 0.5, 0.75, "bois_meuble")
    f.b("metal_noir", 0.0, 0.05, 0.86, 0.4, 0.17, 0.16)
    f.b("metal_noir", -0.16, 0.05, 1.0, 0.08, 0.17, 0.2)
    f.b("metal_noir", 0.05, 0.05, 1.12, 0.42, 0.13, 0.08)
    f.c("metal_alu", 0.24, 0.05, 1.02, 0.07, 0.025, ry=math.pi / 2, seg=16)
    f.b("tissus_varies", -0.2, -0.1, 0.78, 0.3, 0.25, 0.03)
    f.b("metal_noir", 0, 0.15, 0.08, 0.6, 0.3, 0.03, rx=0.2)            # pédale


def garment_rail(x0, x1, y, z, h=1.75):
    B.aabb("metal_alu", x0, x1, y - 0.012, y + 0.012, z + h - 0.012, z + h + 0.012)
    for xx in (x0, x1):
        B.aabb("metal_alu", xx - 0.015, xx + 0.015, y - 0.015, y + 0.015, z, z + h)
    x = x0 + 0.15
    k = 0
    while x < x1 - 0.2:
        w = random.uniform(0.3, 0.45)
        cloth(f"habit_{x0:.1f}_{k}", x, x + w, y, z + h - 0.03, random.uniform(0.7, 1.1),
              random.choice(["pagne_1", "pagne_2", "pagne_3", "linge_blanc", "linge_mauve"]), folds=0.02, sag=0.01,
              nu=10, nv=14)
        x += w * 0.55
        k += 1


def clothesline(x0, x1, y, z):
    B.aabb("cable", x0, x1, y - 0.004, y + 0.004, z - 0.004, z + 0.004)
    x = x0 + 0.1
    k = 0
    while x < x1 - 0.4:
        w = random.uniform(0.3, 0.55)
        cloth(f"linge_int_{x0:.1f}_{y:.1f}_{k}", x, x + w, y, z, random.uniform(0.35, 0.7),
              random.choice(["pagne_1", "pagne_2", "linge_blanc", "linge_lilas", "pagne_3"]), folds=0.02, sag=0.03,
              nu=10, nv=10)
        x += w + random.uniform(0.05, 0.2)
        k += 1


def cement_bags(x, y, z, n=8):
    for k in range(n):
        layer = k // 3
        i = k % 3
        B.box("sac_ciment", (x + (i - 1) * 0.42 + random.gauss(0, 0.02), y + (layer % 2) * 0.05, z + 0.07 + layer * 0.13),
              (0.4, 0.6, 0.13), Matrix.Rotation(random.gauss(0, 0.05), 3, "Z"))


def pipes(x, y, z, n=10, length=2.4, lean=0.35):
    for k in range(n):
        r = random.choice([0.02, 0.025, 0.04])
        B.cyl(random.choice(["metal_blanc", "plastique_bleu", "metal_alu"]),
              (x + random.uniform(-0.15, 0.15), y + random.uniform(-0.1, 0.1) + math.sin(lean) * length / 2,
               z + math.cos(lean) * length / 2), r, length, Matrix.Rotation(-lean, 3, "X"), seg=8)


def drinks_crates(x, y, z, n=4):
    for k in range(n):
        zz = z + k * 0.3
        B.aabb("plastique_rouge" if k % 2 else "plastique_jaune", x - 0.2, x + 0.2, y - 0.15, y + 0.15, zz, zz + 0.28)
        for i in range(4):
            for j in range(3):
                B.cyl("verre", (x - 0.15 + i * 0.1, y - 0.1 + j * 0.1, zz + 0.4), 0.03, 0.25, seg=8)


# ----------------------------------------------------------------------------
# Construction des pièces
# ----------------------------------------------------------------------------
def build_back_walls():
    wb = Wall((0, D, 0), "x", inward=-1)
    o0 = [(2.0, 2.8, 1.7, 2.5, "louvre"), (8.0, 8.8, 1.7, 2.5, "bars"), (11.4, 12.2, 1.7, 2.5, "louvre"),
          (14.3, 14.9, 1.7, 2.5, "bars"), (17.2, 18.0, 1.7, 2.5, "louvre"), (18.6, 19.4, GR + 0.02, 2.6, "door")]
    solid_wall(wb, 0.3, X1, 0.0, Z1 - 0.2, "enduit", [o[:4] for o in o0], thick=0.2)
    for o in o0:
        opening(wb, *o[:4], o[4], mat="turquoise" if o[4] == "door" else "bois_sombre", thick=0.03)
    o1 = [(2.2, 3.0, 4.0, 5.0, "louvre"), (7.5, 8.4, 4.0, 5.0, "shutter"), (10.4, 11.2, 4.0, 5.0, "louvre"),
          (14.3, 15.1, 4.0, 5.0, "louvre"), (17.0, 17.6, 4.2, 5.0, "louvre"), (18.6, 19.2, 4.6, 5.2, "louvre")]
    plank_wall(wb, 0.0, X1, Z1 - 0.2, Z2, "bois_gris", [o[:4] for o in o1], plank=0.2)
    for o in o1:
        opening(wb, *o[:4], o[4], mat="bois_brun")
    plank_wall(wb, -0.1, 6.9, Z2, 7.6, "bois_gris", [(3.3, 4.1, 6.5, 7.3)], plank=0.2)
    opening(wb, 3.3, 4.1, 6.5, 7.3, "louvre", mat="bois_brun")
    plank_wall(wb, 6.9, XM, Z2, 8.5, "bleu_mur", [(9.0, 9.9, 7.0, 7.9)], plank=0.21)
    opening(wb, 9.0, 9.9, 7.0, 7.9, "shutter", mat="bois_sombre")


def build_structure():
    # dalles du RDC
    slab(0.55, XL, 0.25, D - 0.2, 0.0, GL, "chape")
    slab(XL, X1, 0.0, D - 0.2, 0.0, GR, "chape")
    # plancher du 1er (trémie A) + solives
    slab(0.0, X1, 0.0, YB, Z1 - 0.22, Z1, "bois_sombre", [TREMIE_A])
    joists(0.6, X1, 0.25, D - 0.2, Z1 - 0.22, [TREMIE_A])
    # plancher du 2e gauche (trémie B), 2e milieu + terrasse (trémie C)
    slab(0.0, 6.9, 0.0, YB, Z2L - 0.22, Z2L, "bois_sombre", [TREMIE_B])
    joists(0.4, 6.9, 0.25, D - 0.2, Z2L - 0.22, [TREMIE_B])
    slab(6.9, X1, 0.0, YB, Z2 - 0.25, Z2, "bois_sombre", [TREMIE_C])
    joists(7.2, X1, 0.25, D - 0.2, Z2 - 0.25, [TREMIE_C])
    # plafonds sous toiture
    B.aabb("plafond", 0.0, 6.9, 0.0, YB, C2L, C2L + 0.02)
    B.aabb("plafond", 6.9, XM, 0.0, YB, C2M, C2M + 0.02)
    # escaliers
    stair(5.45, 6.45, 6.30, 2.66, GL, F1, 14, "beton", rail="x0", solid=True)
    stair(TREMIE_B[0], TREMIE_B[1], TREMIE_B[2], TREMIE_B[3], F1, F2L, 15, "bois_meuble", rail="x1")
    stair(TREMIE_C[0] + 0.02, TREMIE_C[1] - 0.02, TREMIE_C[2], TREMIE_C[3], F1, F2M, 18, "bois_meuble", rail=None)
    # garde-corps des trémies
    rail_line((TREMIE_A[0], TREMIE_A[2]), (TREMIE_A[0], TREMIE_A[3]), F1)
    rail_line((TREMIE_A[0], TREMIE_A[3]), (TREMIE_A[1], TREMIE_A[3]), F1)
    rail_line((TREMIE_C[1], TREMIE_C[2]), (TREMIE_C[1], TREMIE_C[3]), F2M + 0.035)
    rail_line((TREMIE_C[0], TREMIE_C[2]), (TREMIE_C[1], TREMIE_C[2]), F2M + 0.035)

    # ---- cloisons RDC
    partition("y", 3.95, 0.25, D - 0.2, GL, C0, "int_creme", t=0.15)
    partition("y", XL, 0.25, D - 0.2, 0.0, C0, "int_vert", t=0.15)
    for x, m in ((10.04, "int_blanc"), (13.6, "int_bleu"), (15.75, "int_blanc")):
        partition("y", x, 0.0, D - 0.2, GR, C0, m, t=0.12)
    # ---- cloisons 1er étage
    partition("y", 3.95, 0.0, YB, F1, C1L, "int_jaune", doors=[(1.0, 1.85)], opened=[75])
    partition("x", 3.6, 0.95, 3.95, F1, C1L, "int_jaune", doors=[(2.6, 3.4)], curtains=[0])
    partition("y", XL, 0.0, YB, F1, C1R, "int_rose")
    partition("x", 3.6, XL, XM, F1, C1R, "int_rose", doors=[(7.6, 8.4), (10.4, 11.2)], opened=[60], curtains=[1])
    partition("y", 9.6, 3.6, YB, F1, C1R, "int_bleu")
    partition("y", XM, 0.0, YB, F1, C1R, "int_blanc")
    partition("y", 13.2, 0.0, YB, F1, C1R, "int_vert")
    partition("x", 3.9, 13.2, X1, F1, C1R, "int_vert", doors=[(14.0, 14.8), (16.8, 17.6)], opened=[85], curtains=[1])
    partition("y", 16.35, 0.0, 3.9, F1, C1R, "int_vert", doors=[(2.5, 3.35)], opened=[50])
    partition("y", 16.4, 3.9, YB, F1, C1R, "int_bleu")
    partition("y", 18.2, 3.9, YB, F1, C1R, "carrelage_bleu", doors=[(4.15, 4.85)], opened=[30])
    # ---- cloisons 2e étage
    partition("y", 1.0, 0.0, YB, F2L, C2L, "int_bleu", doors=[(5.3, 6.1)], opened=[70])
    partition("x", 3.5, 1.0, 6.9, F2L, C2L, "int_bleu", doors=[(1.3, 2.1)], opened=[90])
    partition("y", 6.9, 0.0, YB, F2L, C2M, "int_creme", t=0.12)


def build_floors_finish():
    z = F1 + 0.002
    natte(1.2, 3.7, 0.4, 3.3, z)                        # salon A
    B.aabb("lino", 0.95, 3.95, 0.0, 3.55, F1, z)
    B.aabb("carrelage", XL + 0.05, XM - 0.05, 0.0, 3.55, F1, z)       # salon B
    B.aabb("lino", XL + 0.05, 9.55, 3.65, YB, F1, z)             # chambre B
    B.aabb("carrelage", 13.25, 16.3, 0.0, 3.85, F1, z)                # salon C
    B.aabb("lino", 16.4, X1, 0.0, 3.85, F1, z)                        # chambre C1
    B.aabb("lino", 13.25, 16.35, 3.95, YB, F1, z)                # chambre C2
    B.aabb("carrelage_bleu", 18.25, X1, 3.95, YB, F1, z)         # douche
    B.aabb("carrelage", 15.8, X1 - 0.05, 0.05, D - 0.25, GR, GR + 0.008)  #   # épicerie
    natte(7.6, 10.8, 0.6, 3.1, z + 0.004, "natte_2")
    natte(14.0, 15.9, 0.8, 3.2, z + 0.004)
    B.aabb("lino", 1.05, 6.8, 0.0, YB, F2L, F2L + 0.002)
    B.aabb("lino", 6.95, XM - 0.05, 0.0, YB, F2M, F2M + 0.002)


def furnish_rdc():
    # --- céréales et condiments
    z = GL
    counter(2.2, 1.55, z, 0, 2.2, 0.6, 0.95)
    B.box("metal_alu", (2.6, 1.55, z + 1.04), (0.3, 0.25, 0.06))         # balance
    B.cyl("metal_alu", (2.6, 1.55, z + 1.1), 0.14, 0.02, seg=16)
    for i, (x, y, zz) in enumerate([(0.85, 2.8, 0), (0.85, 3.5, 0), (0.85, 4.2, 0), (0.85, 4.9, 0), (0.85, 5.6, 0),
                                     (0.85, 3.15, 0.5), (0.85, 3.85, 0.5), (0.85, 4.55, 0.5), (0.85, 5.25, 0.5)]):
        sack(f"RDC_sac_{i}", x, y, z + zz, 0.34)
    for i, (x, y) in enumerate([(1.8, 3.0), (2.5, 3.0), (3.2, 3.0)]):
        B.cyl("sac_jute", (x, y, z + 0.3), 0.22, 0.6, seg=14)
        B.cyl("grain", (x, y, z + 0.61), 0.2, 0.02, seg=14)
    shelf(2.3, D - 0.42, z, 180, 2.6, 0.38, 2.0, 5, fill=fill_cans)
    for i, x in enumerate((1.5, 2.1)):
        basin(x, 2.2, z, 0.26, 0.12, "plastique_rouge")
        B.cyl("grain", (x, 2.2, z + 0.125), 0.24, 0.01, seg=16)
    bulb("cereales", 2.2, 3.4, C0)
    poster(2.2, 0.26, z + 1.9, "x", 0.6, 0.45)
    # --- hall
    z = GL
    moto(4.75, 2.2, z, 0)
    chair(4.35, 4.3, z, "plastique_blanc", 0.3)
    B.aabb("plastique_blanc", 4.0, 4.04, 0.6, 0.9, z + 1.6, z + 2.0)    # compteur
    bulb("hall", 4.9, 4.0, C0, 30)
    bulb("hall_2", 4.7, 1.2, C0, 20)
    jar("RDC_canari_hall", 4.2, 6.5, z, 1.3)
    # --- tissus
    z = GR
    shelf(XL + 0.3, 2.5, z, 90, 3.6, 0.45, 2.2, 6, fill=fill_rolls)
    shelf(8.3, D - 0.45, z, 180, 3.1, 0.45, 2.2, 6, fill=fill_rolls)
    counter(8.4, 2.1, z, 0, 2.2, 0.6, 0.95)
    for k in range(5):
        B.box("tissus_varies", (7.8 + k * 0.28, 2.1, z + 1.05 + 0.02), (0.25, 0.5, 0.06 + 0.02 * k))
    garment_rail(9.0, 9.95, 4.2, z, 1.9)
    chair(9.5, 1.2, z, "plastique_vert", 0.4)
    neon("tissus_1", 8.3, 2.0, C0 - 0.18, 1.2, 50, 0)
    neon("tissus_2", 8.3, 5.0, C0 - 0.18, 1.2, 45, 0)
    fan(8.3, 3.5, C0 - 0.18)
    # --- quincaillerie
    shelf(10.42, 2.8, z, 90, 4.2, 0.5, 2.2, 5, fill=fill_paint)
    shelf(13.2, 2.4, z, -90, 3.2, 0.45, 2.1, 6, fill=fill_boxes)
    pipes(11.8, D - 0.6, z, 12)
    cement_bags(11.9, 4.6, z, 9)
    counter(11.8, 1.6, z, 0, 1.8, 0.6, 0.95)
    for i, (x, y, m) in enumerate([(11.0, 5.9, "plastique_bleu"),
                                   (11.4, 6.0, "plastique_rouge"), (12.9, 5.9, "plastique_jaune")]):
        bucket(f"RDC_seau_q{i}", x, y, z, m)
    B.aabb("metal_noir", 10.15, 10.18, 4.5, 6.2, z + 1.4, z + 2.1)     # outils accrochés
    for k in range(6):
        B.box("metal_alu", (10.2, 4.7 + k * 0.25, z + 1.7), (0.03, 0.05, random.uniform(0.3, 0.6)))
    neon("quinc", 11.8, 3.0, C0 - 0.18, 1.2, 50, 0)
    # --- tailleur
    sewing_table(14.3, 1.6, z, 180)
    sewing_table(15.1, 2.9, z, 90)
    chair_w(14.3, 1.1, z, 0)
    chair_w(14.55, 2.9, z, -90)
    garment_rail(13.8, 15.6, D - 0.6, z, 1.8)
    table(14.6, 4.6, z, 0, 1.6, 0.8, 0.85, "bois_meuble", nappe="pagne_3")
    for k in range(6):
        B.box("tissus_varies", (14.0 + k * 0.22, 4.6, z + 0.9 + k * 0.012), (0.3, 0.45, 0.02))
    B.aabb("verre", 15.66, 15.68, 3.6, 4.2, z + 0.3, z + 1.9)            # miroir
    neon("tailleur", 14.7, 2.5, C0 - 0.18, 1.2, 50, 90)
    # --- épicerie
    shelf(16.1, 3.5, z, 90, 5.4, 0.45, 2.2, 6, fill=fill_boxes)
    shelf(18.0, D - 0.42, z, 180, 2.6, 0.42, 2.2, 6, fill=fill_bottles)
    counter(17.5, 1.5, z, 0, 2.0, 0.6, 1.0)
    for k in range(8):
        B.cyl("produits", (16.8 + k * 0.18, 1.45, z + 1.11), 0.05, 0.18, seg=10)
    fridge(19.3, 2.2, z, -90, 1.75)
    freezer(19.1, 4.4, z, -90)
    drinks_crates(18.9, 5.7, z, 4)
    drinks_crates(18.45, 5.75, z, 3)
    for i, (x, y) in enumerate([(17.2, 3.4), (17.6, 3.2)]):
        sack(f"RDC_riz_{i}", x, y, z, 0.32)
    neon("epicerie_1", 17.6, 2.0, C0 - 0.18, 1.2, 60, 0)
    neon("epicerie_2", 17.6, 4.8, C0 - 0.18, 1.2, 50, 0)
    poster(17.4, 0.02, z + 2.0, "x", 0.8, 0.4)


def furnish_e1():
    z = F1 + 0.01
    # --- logement A : salon
    sofa(2.2, 3.05, z, 0, 1.9, "fauteuil", 3)
    sofa(3.5, 1.7, z, -90, 0.85, "fauteuil", 1)
    coffee_table(2.2, 1.9, z)
    tv_unit(2.2, 0.35, z, 180)
    fan(2.3, 1.8, C1L)
    bulb("salon_A", 2.3, 2.6, C1L, 30, 0.25)
    poster(1.1, 3.52, z + 1.6, "x", 0.5, 0.65)
    # --- logement A : cuisine (derrière l'escalier B)
    table(2.4, 5.2, z, 0, 1.0, 0.6, 0.45)
    for x, y in ((1.8, 5.2), (3.0, 5.2), (2.4, 4.7)):
        stool(x, y, z)
    gas_cooker(3.55, 6.4, z)
    charcoal_stove(3.1, 6.45, z)
    shelf(1.9, D - 0.38, z, 180, 1.4, 0.35, 1.6, 4, fill=fill_pots)
    jar("E1_canari_A", 1.3, 5.9, z + 0.25, 1.4)
    B.cyl("bois_meuble", (1.3, 5.9, z + 0.12), 0.25, 0.24, seg=6)
    basin(2.9, 4.3, z, 0.28, 0.14, "plastique_vert")
    basin(3.35, 4.2, z, 0.22, 0.12, "plastique_rouge")
    jerrycan(1.15, 6.45, z, "plastique_jaune", 0.3)
    bulb("cuisine_A", 2.4, 5.2, C1L, 25, 0.25)
    # --- palier
    plant("E1_plante_palier", 4.3, 0.5, z, 1.1)
    for k in range(4):
        B.box("metal_noir", (4.1 + k * 0.12, 2.3, z + 0.03), (0.1, 0.28, 0.06))   # chaussures
    bulb("palier", 4.7, 1.5, C1L, 25, 0.25)
    # --- logement B : salon
    tv_unit(XL + 0.32, 1.9, z, 90)
    sofa(11.55, 1.9, z, -90, 2.0, "fauteuil_2", 3)
    sofa(9.3, 3.1, z, 0, 0.9, "fauteuil_2", 1)
    sofa(9.3, 0.55, z, 180, 0.9, "fauteuil_2", 1)
    coffee_table(9.3, 1.9, z, 90)
    table(7.6, 3.0, z, 0, 1.0, 0.7, 0.75, nappe="pagne_2")
    chair_w(7.25, 2.5, z, 160)
    fan(9.3, 1.9, C1R)
    bulb("salon_B", 8.0, 1.6, C1R, 35, 0.3)
    poster(10.2, 3.54, z + 1.7, "x", 0.6, 0.8)
    B.cyl("metal_blanc", (11.9, 3.0, z + 2.1), 0.15, 0.03, Matrix.Rotation(math.pi / 2, 3, "Y"), seg=20)  # horloge
    # --- logement B : chambre
    bed(8.1, 5.65, z, 0, 1.4, 1.95, "pagne_1")
    mosquito_net("E1_moustiquaire_B", 8.1, 5.6, C1R - 0.05, z + 0.5, 1.6, 2.1)
    wardrobe(XL + 0.33, 4.3, z, 90, 1.0, 0.55, 1.9)
    clothesline(6.7, 9.4, 3.75, z + 1.9)
    bulb("chambre_B", 8.1, 4.4, C1R, 25, 0.3)
    # --- logement B : cuisine
    gas_cooker(11.75, 6.4, z)
    table(10.8, 5.2, z, 0, 1.1, 0.6, 0.8)
    shelf(10.5, D - 0.38, z, 180, 1.4, 0.35, 1.7, 4, fill=fill_pots)
    fridge(11.75, 4.2, z, -90, 1.4)
    jar("E1_canari_B", 9.95, 6.3, z, 1.4)
    basin(10.3, 4.3, z, 0.28, 0.15, "plastique_bleu")
    bucket("E1_seau_B", 11.0, 4.1, z, "plastique_rouge")
    bulb("cuisine_B", 10.8, 5.2, C1R, 25, 0.3)
    # --- cage C
    bulb("cage_C", 12.65, 1.0, C1R, 20, 0.3)
    # --- logement C : salon
    sofa(13.65, 1.9, z, 90, 2.0, "fauteuil", 3)
    sofa(14.8, 3.45, z, 0, 0.9, "fauteuil", 1)
    coffee_table(14.8, 1.9, z, 90)
    tv_unit(16.05, 1.2, z, -90)
    fan(14.8, 1.9, C1R)
    bulb("salon_C", 15.5, 2.8, C1R, 35, 0.3)
    B.aabb("verre", 13.26, 13.28, 0.6, 1.4, z + 1.2, z + 1.9)            # miroir
    # --- logement C : chambre 1
    bed(18.55, 1.9, z, -90, 1.4, 1.95, "pagne_2")
    mosquito_net("E1_moustiquaire_C1", 18.6, 1.9, C1R - 0.05, z + 0.5, 2.1, 1.6)
    wardrobe(17.0, 3.55, z, 0, 1.0, 0.55, 1.9)
    natte(16.6, 17.6, 0.6, 2.8, z + 0.004)
    bulb("chambre_C1", 17.6, 1.6, C1R, 25, 0.3)
    # --- logement C : chambre 2
    bed(15.3, 5.75, z, 0, 1.4, 1.9, "pagne_3")
    bed(13.75, 5.8, z, 0, 0.9, 1.9, "pagne_1")
    wardrobe(13.55, 4.45, z, 90, 0.9, 0.55, 1.8)
    clothesline(13.4, 16.2, 4.15, z + 1.95)
    bulb("chambre_C2", 14.8, 5.0, C1R, 25, 0.3)
    # --- logement C : cuisine
    gas_cooker(17.95, 6.45, z)
    table(17.2, 5.3, z, 90, 1.0, 0.55, 0.8)
    shelf(17.3, D - 0.36, z, 180, 1.1, 0.32, 1.6, 4, fill=fill_pots)
    fridge(16.75, 4.3, z, 90, 1.3)
    basin(17.6, 4.3, z, 0.26, 0.14, "plastique_vert")
    bulb("cuisine_C", 17.3, 5.3, C1R, 25, 0.3)
    # --- douche / WC
    B.aabb("carrelage_bleu", 18.25, X1 - 0.02, D - 0.25, D - 0.2, F1, F1 + 1.4)
    B.aabb("carrelage_bleu", X1 - 0.05, X1 - 0.02, 3.95, D - 0.2, F1, F1 + 1.4)
    B.aabb("carrelage", 18.6, 19.4, 5.6, 6.6, z, z + 0.06)                 # WC à la turque
    B.aabb("interieur", 18.92, 19.08, 5.95, 6.25, z + 0.055, z + 0.062)
    B.cyl("metal_alu", (19.6, 4.8, F1 + 2.05), 0.06, 0.03, Matrix.Rotation(math.pi / 2, 3, "Y"), seg=12)   # pomme
    B.aabb("metal_alu", 19.62, 19.65, 4.78, 4.82, F1 + 1.0, F1 + 2.05)
    bucket("E1_seau_douche", 18.7, 4.3, z, "plastique_bleu")
    kettle(19.2, 5.2, z)
    bulb("douche", 18.95, 5.3, C1R, 15, 0.25)


def furnish_e2():
    z = F2L + 0.005
    # --- chambre des parents (logement A)
    bed(4.2, 2.45, z, 0, 1.6, 2.0, "pagne_3")
    mosquito_net("E2_moustiquaire_A", 4.2, 2.4, C2L - 0.05, z + 0.5, 1.8, 2.15)
    wardrobe(6.5, 1.0, z, -90, 1.0, 0.55, 1.6)
    natte(1.6, 3.0, 0.4, 2.8, z, "natte_2")
    fan(4.0, 1.6, C2L)
    bulb("chambre_A1", 2.4, 1.6, C2L, 25, 0.2)
    # --- chambre des enfants
    for i, x in enumerate((2.0, 3.3)):
        B.aabb("mousse", x - 0.45, x + 0.45, 4.5, 6.4, z, z + 0.14)
        B.aabb(random.choice(["pagne_1", "pagne_2"]), x - 0.47, x + 0.47, 4.5, 5.9, z + 0.14, z + 0.16)
        B.aabb("linge_blanc", x - 0.3, x + 0.3, 6.0, 6.35, z + 0.14, z + 0.24)
    table(5.6, 6.3, z, 180, 1.1, 0.55, 0.72)
    chair_w(5.6, 5.8, z, 180)
    for k in range(5):
        B.box("produits", (5.3 + k * 0.08, 6.35, z + 0.8), (0.05, 0.22, 0.16))     # cahiers
    clothesline(1.5, 6.5, 3.7, z + 1.5)
    bulb("chambre_A2", 3.8, 5.2, C2L, 25, 0.2)
    # --- studio
    z = F2M + 0.005
    bed(11.0, 5.6, z, -90, 1.4, 1.95, "pagne_2")
    mosquito_net("E2_moustiquaire_S", 11.0, 5.6, C2M - 0.05, z + 0.5, 2.1, 1.6)
    wardrobe(7.4, 6.35, z, 180, 1.0, 0.55, 1.9)
    sofa(7.4, 2.6, z, 90, 1.7, "fauteuil_2", 2)
    table(9.4, 2.6, z, 0, 1.0, 0.7, 0.75, nappe="pagne_1")
    chair_w(9.4, 3.15, z, 180)
    chair(9.95, 2.1, z, "plastique_blanc", 2.4)
    tv_unit(11.75, 2.4, z, -90)
    fridge(8.6, 6.4, z, 180, 1.2)
    gas_cooker(9.3, 6.45, z)
    fan(9.5, 3.4, C2M)
    bulb("studio", 9.5, 4.8, C2M, 35, 0.3)
    poster(8.3, 0.03, z + 1.8, "x", 0.6, 0.6)


def build_collisions_exterior():
    """Coques de collision simplifiées des façades (portes laissées libres), galeries, sols."""
    col_box(-30, 30, -30, 30, -0.1, 0.0)
    col_box(-1.6, X1 + 1.6, -3.3, 0.05, 0.0, 0.14)
    col_box(XL, X1, -0.7, 0.0, 0.14, 0.36)
    col_box(XL, X1, -0.35, 0.0, 0.36, 0.6)
    col_box(1.1, 5.6, -2.0, 0.0, 0.14, 0.74)                     # escalier extérieur (simplifié)
    fronts = [  # (x0, x1, y0, y1, z0, z1, portes)
        (0.5, XL, 0.0, 0.25, 0.0, Z1, [(2.99, 3.46), (4.98, 5.40)]),
        (XL, X1, -0.05, 0.0, 0.0, Z1, [(10.08, 10.53), (11.08, 11.6), (11.78, 12.32), (12.86, 13.4), (13.75, 14.28),
                                       (14.88, 15.45), (17.28, 17.8), (18.4, 18.95)]),
        (0.0, X1, -0.05, 0.0, Z1, Z2 - 0.25, [(5.0, 5.75), (7.4, 8.3), (12.25, 13.1), (14.7, 15.4)]),
        (0.0, 6.9, -0.05, 0.0, Z2L, 7.6, [(5.3, 6.2)]),
        (6.9, XM, -0.05, 0.0, Z2, 8.5, [(7.47, 8.4)]),
    ]
    for x0, x1, y0, y1, z0, z1, doors in fronts:
        for a, b in _subtract(x0, x1, doors):
            col_box(a, b, y0, y1, z0, z1)
        for a, b in doors:
            col_box(a, b, y0, y1, min(z1, z0 + 2.4), z1)
    for a, b in _subtract(0.3, X1, [(18.6, 19.4)]):
        col_box(a, b, D - 0.2, D, 0.0, Z1)
    col_box(0.0, X1, D - 0.05, D, Z1, Z2)
    col_box(0.0, 6.9, D - 0.05, D, Z2, 7.6)
    col_box(6.9, XM, D - 0.05, D, Z2, 8.5)
    col_box(0.3, 0.55, 0.0, D, 0.0, Z1)
    col_box(-0.05, 0.0, 0.0, D, Z1, 7.6)
    col_box(X1, X1 + 0.05, 0.0, D, 0.0, Z2)
    col_box(XM - 0.05, XM, 0.0, D, Z2, 8.5)
    # galeries et garde-corps
    col_box(0.0, XL, -0.95, 0.0, Z1 - 0.22, Z1)
    col_box(XL, X1, -1.65, 0.0, Z1 - 0.22, Z1)
    col_box(-0.15, XL, -1.55, 0.0, Z2L - 0.22, Z2L)
    col_box(XL, XM, -1.62, 0.0, Z2 - 0.05, Z2)
    for a, b, c, d in ((XM, X1, -1.6, TREMIE_C[2]), (XM, TREMIE_C[0], TREMIE_C[2], TREMIE_C[3]),
                       (TREMIE_C[1], X1, TREMIE_C[2], TREMIE_C[3]), (XM, X1, TREMIE_C[3], D)):
        col_box(a, b, c, d, Z2 - 0.05, Z2 + 0.035)
    col_box(0.0, XL, -0.95, -0.85, Z1, Z1 + 1.0)
    col_box(XL, X1, -1.57, -1.47, Z1, Z1 + 1.0)
    col_box(-0.1, XL, -1.5, -1.4, Z2L, Z2L + 1.0)
    col_box(XL, X1, -1.57, -1.47, Z2, Z2 + 1.0)
    col_box(X1 - 0.05, X1 + 0.05, -1.6, D, Z2, Z2 + 1.0)
    col_box(XM, X1, D - 0.05, D + 0.05, Z2, Z2 + 1.0)


def make_collisions():
    """Objets de collision pour moteur de jeu : suffixe Godot -colonly, cachés au rendu."""
    for i, (c, size, R) in enumerate(COLS):
        me = bpy.data.meshes.new(f"col_{i}")
        sx, sy, sz = (s / 2 for s in size)
        Rm = R if R is not None else Matrix.Identity(3)
        vs = [Rm @ Vector((dx * sx, dy * sy, dz * sz)) for dx, dy, dz in
              ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))]
        me.from_pydata([tuple(v) for v in vs], [],
                       [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
        ob = bpy.data.objects.new(f"COL_{i:03d}-colonly", me)
        ob.location = c
        ob.hide_render = True
        ob.display_type = "WIRE"
        ob["collision"] = 1
        ob["niveau"] = level_of(c.z)
        ob["facade"] = bool(c.y < 0.2)
        SCENE.collection.objects.link(ob)


def build_interior():
    build_back_walls()
    build_structure()
    build_floors_finish()
    furnish_rdc()
    furnish_e1()
    furnish_e2()
    build_collisions_exterior()
