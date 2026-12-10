"""
Modèles 3D scannés / modélisés par des artistes (Poly Haven, licence CC0) pour habiller le bâtiment.

    python assets.py                # télécharge modèles (glTF 1k), textures et ciel HDRI dans assets/
    python assets.py --res 2k       # textures des modèles en 2k (rendu final sur GPU)

Chargé aussi par build_batiment.py (exec) : fonctions place() et asset_available().
Chaque modèle n'est importé qu'une fois ; les copies partagent le même maillage (instances).
"""
import json
import os
import subprocess
import sys

ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")

MODELES = [
    # mobilier
    "old_bed_frame", "painted_wooden_cabinet", "painted_wooden_cabinet_02", "painted_wooden_chair_01",
    "painted_wooden_chair_02", "painted_wooden_bench", "painted_wooden_nightstand", "painted_wooden_shelves",
    "painted_wooden_sofa", "painted_wooden_stool", "painted_wooden_table", "sofa_02", "sofa_03", "CoffeeTable_01",
    "wooden_table_02", "small_wooden_table_01", "WoodenChair_01", "wooden_stool_01", "wooden_stool_02",
    "folding_wooden_stool", "plastic_monobloc_chair_01", "steel_frame_shelves_01", "steel_frame_shelves_02",
    "worn_metal_rack", "wooden_display_shelves_01", "wooden_bookshelf_worn", "metal_office_desk", "SchoolDesk_01",
    "SchoolChair_01",
    # électricité, appareils
    "television_02", "ceiling_fan", "boombox", "wall_clock", "alarm_clock_01", "CashRegister_01", "power_box_01",
    "exterior_aircon_unit", "utility_box_01", "mounted_fluorescent_lights", "pull_chain_light_socket",
    "vintage_electric_kettle",
    # cuisine, contenants
    "pot_enamel_01", "brass_pot_01", "brass_pot_02", "brass_pan_01", "ceramic_pot", "planter_pot_clay",
    "wooden_bowl_01", "wooden_bowl_02", "metal_jug", "jug_01", "wooden_cutting_board", "plastic_thermos",
    "small_lpg_tank", "plastic_jerrycan", "metal_jerrycan", "plastic_bottle_gallon", "plastic_container", "Barrel_02",
    "barrel_03", "plastic_crate_01", "plastic_crate_02", "plastic_crate_03", "cardboard_box_01", "long_life_food",
    "russian_food_cans_01", "wicker_basket_01", "wicker_basket_02", "wooden_bucket_01", "cement_bag",
    "multi_cleaner_5_litre", "bleach_bottle", "all_purpose_cleaner", "oil_tin", "spray_paint_bottles", "metal_toolbox",
    "metal_tool_chest", "pipe_wrench", "wooden_ladder", "hand_truck", "trashbag", "old_tyre", "metal_trash_can",
    "bananas", "yellow_onion", "sweet_potato", "food_avocado_01", "throw_pillows_01", "vintage_suitcase",
    "wooden_broom", "plastic_broom", "dustpan", "watering_can_metal_01",
    # plantes, arbres
    "potted_plant_01", "potted_plant_02", "potted_plant_04", "island_tree_01", "island_tree_02", "jacaranda_tree",
    "tree_small_02", "shrub_01", "shrub_04", "grass_medium_02", "weed_plant_02", "dry_branches_medium_01",
]

TEXTURES = {
    # rôle (utilisé par build_batiment.py --textures) : texture Poly Haven
    "bois": "weathered_planks",
    "peinture": "wood_peeling_paint_weathered",
    "tole": "rusty_metal_sheet",
    "rouille": "rusty_metal_02",
    "enduit": "damaged_plaster",
    "beton": "concrete_floor_worn_001",
    "asphalte": "asphalt_02",
    "terre": "dry_ground_01",
}
HDRI = "kloofendal_48d_partly_cloudy_puresky"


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
