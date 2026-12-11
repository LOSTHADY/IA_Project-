"""
Modèles 3D scannés, textures et ciel (Poly Haven, licence CC0) pour le décor de la conserverie.

    python assets.py                # télécharge modèles (glTF 1k), textures et ciel HDRI dans assets/
    python assets.py --res 2k       # textures des modèles en 2k (rendu final sur GPU)

Chargé aussi par build_conserverie.py (exec) : fonctions place() et asset_available().
Chaque modèle n'est importé qu'une fois ; les copies partagent le même maillage (instances).
"""
import json
import os
import subprocess
import sys

ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")

MODELES = [
    # rivage et sous-bois
    "dead_tree_trunk", "dead_tree_trunk_02", "tree_stump_01", "tree_stump_02", "fern_02", "shrub_02",
    "grass_medium_01", "coast_rocks_03", "coast_rocks_05", "rock_moss_set_01", "rock_moss_set_02",
    # objets de quai
    "wooden_barrels_01", "Barrel_01", "wooden_crate_02", "lifebuoy", "wooden_ladder_02",
]

TEXTURES = {
    "bois": "weathered_planks",
    "peinture": "weathered_peeling_timber",
    "tole": "rusty_metal_sheet",
    "rouille": "rust_coarse_01",
    "brique": "factory_brick",
    "vase": "brown_mud_rocks_01",
    "estran": "low_tide_rocks",
    "sol_foret": "forest_ground_04",
}
HDRI = "kloofendal_overcast_puresky"


def _curl_json(url):
    out = subprocess.run(["curl", "-s", "-m", "60", url], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def _curl_file(url, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return
    subprocess.run(["curl", "-s", "-m", "600", "-o", dst, url], check=True)


def download(res="1k", jobs=6):
    from concurrent.futures import ThreadPoolExecutor
    tasks = []
    for mid in MODELES:
        f = _curl_json(f"https://api.polyhaven.com/files/{mid}")
        g = f["gltf"].get(res) or f["gltf"]["1k"]
        g = g["gltf"]
        d = os.path.join(ASSET_DIR, "modeles", mid)
        tasks.append((g["url"], os.path.join(d, os.path.basename(g["url"]))))
        for rel, inc in g.get("include", {}).items():
            tasks.append((inc["url"], os.path.join(d, rel)))
    for role, tid in TEXTURES.items():
        f = _curl_json(f"https://api.polyhaven.com/files/{tid}")
        for short, key in (("diff", "Diffuse"), ("rough", "Rough"), ("disp", "Displacement")):
            if key in f:
                r = f[key].get("2k") or f[key][sorted(f[key])[0]]
                fmt = "jpg" if "jpg" in r else "png"
                tasks.append((r[fmt]["url"], os.path.join(ASSET_DIR, "textures", role, f"{short}.{fmt}")))
    f = _curl_json(f"https://api.polyhaven.com/files/{HDRI}")
    h = f["hdri"]["2k"]["hdr"]
    tasks.append((h["url"], os.path.join(ASSET_DIR, "hdri", "ciel.hdr")))
    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(lambda a: _curl_file(*a), tasks))
    with open(os.path.join(ASSET_DIR, "choix.json"), "w") as fh:
        json.dump({"modeles": MODELES, "textures": TEXTURES, "hdri": HDRI, "licence": "CC0 (polyhaven.com)"}, fh,
                  indent=1)
    print(f"{len(tasks)} fichiers dans {ASSET_DIR}")


# ----------------------------------------------------------------------------
# Côté Blender
# ----------------------------------------------------------------------------
PROTOS = {}
MAX_FACES = 80000
FRONT = {}        # rotation (degrés) pour que la face avant du modèle regarde -y
PLACED = []


def asset_available(mid):
    d = os.path.join(ASSET_DIR, "modeles", mid)
    return os.path.isdir(d) and any(f.endswith(".gltf") for f in os.listdir(d))


def _proto(mid):
    """Importe le modèle une fois, fusionne ses morceaux, origine au centre de la base."""
    if mid in PROTOS:
        return PROTOS[mid]
    import bpy
    from mathutils import Vector, Matrix
    d = os.path.join(ASSET_DIR, "modeles", mid)
    path = os.path.join(d, [f for f in os.listdir(d) if f.endswith(".gltf")][0])
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    parts = []
    for o in meshes:
        me = o.data.copy()
        me.transform(o.matrix_world)
        parts.append(me)
    import bmesh
    bm = bmesh.new()
    mats = []
    for me in parts:
        offset = len(mats)
        for m in me.materials:
            mats.append(m)
        tmp = bmesh.new()
        tmp.from_mesh(me)
        for f in tmp.faces:
            f.material_index += offset
        me2 = bpy.data.meshes.new("tmp")
        tmp.to_mesh(me2)
        tmp.free()
        bm.from_mesh(me2)
        bpy.data.meshes.remove(me2)
    me = bpy.data.meshes.new("proto_" + mid)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    if len(me.polygons) > MAX_FACES:
        # modèle très dense (rochers scannés) : simplification pour tenir en mémoire
        ob_tmp = bpy.data.objects.new("tmp_dec", me)
        bpy.context.scene.collection.objects.link(ob_tmp)
        md = ob_tmp.modifiers.new("dec", "DECIMATE")
        md.ratio = MAX_FACES / len(me.polygons)
        dg = bpy.context.evaluated_depsgraph_get()
        me2 = bpy.data.meshes.new_from_object(ob_tmp.evaluated_get(dg))
        bpy.data.objects.remove(ob_tmp, do_unlink=True)
        bpy.data.meshes.remove(me)
        me = me2
        me.name = "proto_" + mid
    vs = [v.co for v in me.vertices]
    mn = Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs)))
    mx = Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
    me.transform(Matrix.Translation(-Vector(((mn.x + mx.x) / 2, (mn.y + mx.y) / 2, mn.z))))
    me.use_fake_user = True
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    for me_old in parts:
        bpy.data.meshes.remove(me_old)
    PROTOS[mid] = (me, mx - mn)
    return PROTOS[mid]


def asset_dims(mid):
    return _proto(mid)[1]


def place(mid, x, y, z, rot=0.0, s=1.0, height=None, name=None):
    """Pose une instance du modèle : base au sol en (x, y, z), tournée de rot degrés (face avant vers -y
    à rot = 0), à l'échelle s, ou mise à la hauteur `height` (m)."""
    import bpy
    import math
    if not asset_available(mid):
        return None
    me, dims = _proto(mid)
    if height:
        s = height / max(dims.z, 1e-4)
    ob = bpy.data.objects.new(name or f"A_{mid}", me)
    ob.location = (x, y, z)
    ob.rotation_euler = (0, 0, math.radians(rot + FRONT.get(mid, 0.0)))
    ob.scale = (s, s, s)
    bpy.context.scene.collection.objects.link(ob)
    PLACED.append(ob)
    return ob


if __name__ == "__main__" and "bpy" not in sys.modules:
    res = sys.argv[sys.argv.index("--res") + 1] if "--res" in sys.argv else "1k"
    download(res)
