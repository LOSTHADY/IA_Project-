"""
Télécharge les textures scannées (Poly Haven, CC0) utilisées par build_batiment.py --textures.

    python textures.py --res 2k          # -> textures/<rôle>/{diff,rough,disp}.jpg

Pour chaque rôle, on choisit le premier asset Poly Haven dont l'identifiant contient un des
mots-clés (dans l'ordre). La liste choisie est écrite dans textures/choix.json.
Nécessite un accès internet à api.polyhaven.com et dl.polyhaven.org.
"""
import argparse
import json
import os
import urllib.request

ROLES = {
    # rôle : mots-clés dans l'ordre de préférence
    "bois": ["weathered_planks", "old_planks", "wood_planks_grey", "weathered_brown_planks", "plank", "wood_planks"],
    "peinture": ["peeling_painted_wall", "painted_planks", "blue_painted_planks", "painted_wood", "peeling", "painted"],
    "tole": ["corrugated_iron", "rusty_metal_sheet", "corrugated", "rusty_metal"],
    "rouille": ["rust_coarse", "rusty_metal_02", "rusty_metal", "rust"],
    "enduit": ["dirty_plaster", "plaster_wall", "painted_plaster_wall", "plaster", "stucco"],
    "beton": ["concrete_floor_worn", "dirty_concrete", "concrete_floor", "concrete"],
    "asphalte": ["asphalt_02", "asphalt", "road"],
    "terre": ["dry_ground", "brown_mud", "dirt", "ground"],
}
MAPS = {"diff": ["Diffuse", "diff"], "rough": ["Rough", "rough"], "disp": ["Displacement", "disp"]}
UA = {"User-Agent": "batiment-3d/1.0"}


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def download(url, dst):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(dst, "wb") as f:
        f.write(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="2k")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "textures"))
    a = ap.parse_args()
    assets = get_json("https://api.polyhaven.com/assets?t=textures")
    ids = sorted(assets)
    choice = {}
    for role, keys in ROLES.items():
        pick = next((i for k in keys for i in ids if k in i), None)
        if not pick:
            print(f"[{role}] aucun asset trouvé, le matériau procédural sera gardé")
            continue
        files = get_json(f"https://api.polyhaven.com/files/{pick}")
        d = os.path.join(a.out, role)
        os.makedirs(d, exist_ok=True)
        got = []
        for short, names in MAPS.items():
            key = next((n for n in names if n in files), None)
            if not key:
                continue
            res = files[key].get(a.res) or files[key][sorted(files[key])[0]]
            fmt = "jpg" if "jpg" in res else ("png" if "png" in res else sorted(res)[0])
            download(res[fmt]["url"], os.path.join(d, f"{short}.{fmt}"))
            got.append(short)
        choice[role] = {"asset": pick, "maps": got, "url": f"https://polyhaven.com/a/{pick}"}
        print(f"[{role}] {pick} : {', '.join(got)}")
    with open(os.path.join(a.out, "choix.json"), "w") as f:
        json.dump(choice, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
