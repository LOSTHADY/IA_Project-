"""Contrôle du plan de jeu : construit la conserverie (sans décor), cherche tout ce qui dépasse dans les volumes de
passage (véhicules au ras des planchers, personnage sous le quai et sur les toits), puis rend une coupe du modèle
dans le plan (tout ce qui est devant est retiré). Les échelles sont attendues dans la liste : elles sont dans le plan
et traversables par les véhicules dans le jeu.

    python level/controle_plan.py                          # rapport + coupe_ouest.png, coupe_est.png
    CUT=1.0 BACK=7.6 TILT=6 VUES_C=o2,e2 W=2000 python level/controle_plan.py
    python level/annoter_coupe.py <dossier> level/coupe_plan_de_jeu.jpg
Variables : OUT (dossier, /tmp/v5), COUPE=0 (rapport seul), CUT/BACK (tranche gardée autour du plan), TILT (degrés).
"""
import sys, os
sys.argv = ["x", "--view", "none"]
__file__ = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build_conserverie.py")
os.environ.setdefault("SANS_DECOR", "1")
exec(compile(open(__file__).read(), __file__, "exec"))
import numpy as np
from collections import defaultdict
OUT = os.environ.get("OUT", "/tmp/v5")
os.makedirs(OUT, exist_ok=True)
dg = bpy.context.evaluated_depsgraph_get()
polys = []                                    # (nom, mat, bbmin(3), bbmax(3)) en monde
for ob in SCENE.objects:
    if ob.type != "MESH":
        continue
    me = ob.evaluated_get(dg).to_mesh()
    n = len(me.vertices)
    if n == 0 or len(me.polygons) == 0:
        continue
    co = np.empty(n * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    M = np.array(ob.matrix_world)
    co = co @ M[:3, :3].T + M[:3, 3]
    li = np.empty(len(me.loops), dtype=np.int64); me.loops.foreach_get("vertex_index", li)
    ls = np.empty(len(me.polygons), dtype=np.int64); me.polygons.foreach_get("loop_start", ls)
    mi = np.empty(len(me.polygons), dtype=np.int64); me.polygons.foreach_get("material_index", mi)
    pc = co[li]
    mn = np.minimum.reduceat(pc, ls, axis=0); mx = np.maximum.reduceat(pc, ls, axis=0)
    mats = [s.material.name if s.material else "-" for s in ob.material_slots] or ["-"]
    polys.append((ob.name, mats, mi, mn, mx))
    ob.evaluated_get(dg).to_mesh_clear()

def floor(x):
    return np.where(x > XQ1, ZD - PENTE_CALE * (x - XQ1), ZD)

def check(label, x0, x1, ya, yb, zlo_fn, zhi_fn):
    hits = defaultdict(lambda: [1e9, -1e9, 1e9, -1e9, 1e9, -1e9, 0])
    for name, mats, mi, mn, mx in polys:
        xc = (mn[:, 0] + mx[:, 0]) / 2
        xl = np.where(mx[:, 0] - mn[:, 0] > 1.0, mn[:, 0], xc)     # longues faces de la cale : sol le plus haut
        m = ((mx[:, 0] > x0) & (mn[:, 0] < x1) & (mx[:, 1] > ya) & (mn[:, 1] < yb)
             & (mx[:, 2] > zlo_fn(xl)) & (mn[:, 2] < zhi_fn(xc)))
        for k in np.nonzero(m)[0]:
            key = (mats[mi[k]] if mi[k] < len(mats) else "-", round(float(xc[k]) / 2) * 2)
            h = hits[key]
            h[0] = min(h[0], mn[k, 0]); h[1] = max(h[1], mx[k, 0])
            h[2] = min(h[2], mn[k, 1]); h[3] = max(h[3], mx[k, 1])
            h[4] = min(h[4], mn[k, 2]); h[5] = max(h[5], mx[k, 2]); h[6] += 1
    print(f"\n== {label} : {len(hits)} groupes")
    for (mat, xr), h in sorted(hits.items(), key=lambda kv: kv[0][1]):
        print(f"  x~{xr:6.1f}  {mat:22s} x[{h[0]:6.2f},{h[1]:6.2f}] y[{h[2]:5.2f},{h[3]:5.2f}] z[{h[4]:5.2f},{h[5]:5.2f}] n={h[6]}")

check("VEHICULES (y ±0.95, 0.08..2.3 au-dessus du sol)", PONT_X0 - 3.0, CALE_X1, PLAN_Y - 0.95, PLAN_Y + 0.95,
      lambda x: floor(x) + 0.08, lambda x: floor(x) + 2.3)
check("PERSONNAGE sous le quai (y ±0.4, 0.08..1.9)", XQ0 - 0.1, TRAPPES[1][1] + 0.4, PLAN_Y - 0.4, PLAN_Y + 0.4,
      lambda x: Z_PASS + 0.08 + 0 * x, lambda x: Z_PASS + 1.9 + 0 * x)
check("PERSONNAGE sur les toits des halles (y ±0.4, faîtage+0.25..+1.9)", XA0 - 0.5, XB1 + 0.5, PLAN_Y - 0.4, PLAN_Y + 0.4,
      lambda x: ZD + RIDGE + 0.3 + 0 * x, lambda x: ZD + RIDGE + 1.9 + 0 * x)

# --- coupe dans le plan de jeu : on enlève tout ce qui est devant (y < PLAN_Y - 1), rendu Cycles de face
import bmesh
if os.environ.get("COUPE", "1") == "1":
    cut_y = PLAN_Y - float(os.environ.get("CUT", "1.0"))
    for ob in list(SCENE.objects):
        if ob.type != "MESH":
            continue
        if ob.data.users > 1:
            ob.data = ob.data.copy()
        M = ob.matrix_world
        Mi = M.inverted()
        bm = bmesh.new(); bm.from_mesh(ob.data)
        co = Mi @ Vector((0, cut_y, 0))
        no = (M.to_3x3().transposed() @ Vector((0, 1, 0))).normalized()
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=co, plane_no=no,
                               clear_inner=True)
        if os.environ.get("BACK"):
            co2 = Mi @ Vector((0, PLAN_Y + float(os.environ["BACK"]), 0))
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=co2, plane_no=no,
                                   clear_outer=True)
        bm.to_mesh(ob.data); bm.free()
    setup_render(int(os.environ.get("SPP", "12")))
    SCENE.view_settings.look = "AgX - Medium High Contrast"
    SCENE.view_settings.exposure = float(os.environ.get("EXPO", "1.2"))
    VUES_C = {"coupe_ouest": (-62.0, 2.0, -1.0, 23.0), "coupe_est": (-2.0, 88.0, -1.0, 23.0),
              "z_ouest": (-60.0, -28.0, 0.5, 21.0), "z_trou": (-12.0, 5.0, 6.5, 21.0), "z_est": (24.0, 46.0, 1.0, 19.5),
              "tout": (-62.0, 88.0, -2.0, 22.0), "o2": (-62.0, 14.0, -1.5, 22.0), "e2": (12.0, 88.0, -1.5, 22.0)}
    for nm in os.environ.get("VUES_C", "coupe_ouest,coupe_est").split(","):
        xa, xb, z0, z1 = VUES_C[nm]
        cam = bpy.data.objects.new("cam_" + nm, bpy.data.cameras.new(nm))
        SCENE.collection.objects.link(cam)
        cam.data.type = "ORTHO"; cam.data.ortho_scale = xb - xa
        tilt = math.radians(float(os.environ.get("TILT", "0")))
        cam.location = ((xa + xb) / 2, PLAN_Y - 80.0 * math.cos(tilt), (z0 + z1) / 2 + 80.0 * math.sin(tilt))
        cam.rotation_euler = (math.pi / 2 - tilt, 0, 0)
        cam.data.clip_start = 1.0; cam.data.clip_end = 300
        SCENE.camera = cam
        W = int(os.environ.get("W", "1800"))
        SCENE.render.resolution_x = W; SCENE.render.resolution_y = int(W * (z1 - z0) / (xb - xa))
        SCENE.render.filepath = f"{OUT}/{nm}.png"
        bpy.ops.render.render(write_still=True)
