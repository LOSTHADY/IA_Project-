"""
Recale une image peinte par l'IA sur son gabarit, puis découpe la face en texture prête à projeter.

    python textures_ia/recaler.py facade_sud image_ia.png      ->  textures_ia/tex_facade_sud.png
                                                                   textures_ia/controle_facade_sud.jpg

1. Repérage grossier : la face est la zone non blanche ; sa boîte englobante est alignée sur celle du gabarit.
2. Affinage ouverture par ouverture : chaque fenêtre ou porte peinte est retrouvée autour de sa position
   prévue (corrélation sur la forme sombre de l'ouverture), puis un champ de déformation lissé (plaque
   mince) ramène chacune exactement sur l'ouverture du modèle, sans déchirer le reste du mur.
3. Découpe du rectangle de la face (projection.json) : la texture couvre exactement la face en coordonnées monde.
"""
import json
import os
import sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def face_bbox(img_bgr, thr):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask = (g < thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        h, w = g.shape
        return 0, 0, w, h
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[k, :4]
    return x, y, x + w, y + h


def edges(img_bgr):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), 2.0)
    e = cv2.Canny(g, 30, 90)
    return cv2.GaussianBlur(e, (0, 0), 3.0).astype(np.float32) / 255.0


def main(face, src):
    proj = json.load(open(os.path.join(HERE, "projection.json"), encoding="utf-8"))[face]
    gab = cv2.imread(os.path.join(HERE, proj["image"]))
    W, H = proj["taille"]
    ia = cv2.imread(src)
    if ia is None:
        sys.exit(f"image illisible : {src}")
    # 1. boîtes englobantes
    gx0, gy0, gx1, gy1 = face_bbox(gab, 250)
    ix0, iy0, ix1, iy1 = face_bbox(ia, 238)
    sx, sy = (gx1 - gx0) / max(1, ix1 - ix0), (gy1 - gy0) / max(1, iy1 - iy0)
    A = np.array([[sx, 0, gx0 - ix0 * sx], [0, sy, gy0 - iy0 * sy]], np.float32)
    warped = cv2.warpAffine(ia, A, (W, H), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    # 2. affinage ouverture par ouverture
    gx0, gy0, gx1, gy1 = [int(v) for v in (gx0, gy0, gx1, gy1)]
    gray = cv2.GaussianBlur(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)
    src_pts, dst_pts = [], []
    for (x0, y0, x1, y1, kind) in proj.get("ouvertures_px", []):
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        m = 10
        tpl = np.full((y1 - y0 + 2 * m, x1 - x0 + 2 * m), 200, np.float32)     # mur clair autour
        tpl[m:-m, m:-m] = 60                                                    # ouverture sombre
        if kind in ("door", "leaf", "board"):
            tpl[m:-m, m:-m] = 120
        R = 45
        ya, yb, xa, xb = y0 - m - R, y1 + m + R, x0 - m - R, x1 + m + R
        if ya < 0 or xa < 0 or yb > H or xb > W:
            continue
        res = cv2.matchTemplate(gray[ya:yb, xa:xb], tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        dx, dy = loc[0] - R, loc[1] - R
        if score > 0.25 and abs(dx) < R and abs(dy) < R:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            dst_pts.append((cx, cy))
            src_pts.append((cx + dx, cy + dy))
    if dst_pts:
        from scipy.interpolate import RBFInterpolator
        border = [(x, y) for x in np.linspace(gx0, gx1, 9) for y in (gy0, gy1)] + \
                 [(x, y) for y in np.linspace(gy0, gy1, 5) for x in (gx0, gx1)]
        P = np.array(dst_pts + border, np.float64)
        D = np.array([(sx_ - dx_, sy_ - dy_) for (sx_, sy_), (dx_, dy_) in zip(src_pts, dst_pts)] + [(0, 0)] * len(border))
        rbf = RBFInterpolator(P, D, kernel="thin_plate_spline", smoothing=8.0)
        step = 8
        gx, gy = np.meshgrid(np.arange(0, W, step), np.arange(0, H, step))
        d = rbf(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(gy.shape + (2,)).astype(np.float32)
        d = cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR)
        mx, my = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        warped = cv2.remap(warped, mx + d[..., 0], my + d[..., 1], cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        moves = np.hypot(*(np.array(src_pts) - np.array(dst_pts)).T)
        print(f"ouvertures recalées : {len(dst_pts)}/{len(proj['ouvertures_px'])}, déplacement moyen {moves.mean():.1f} px, max {moves.max():.1f} px")
    # 3. découpe de la face
    x0, y0, x1, y1 = [int(round(v)) for v in proj["rect_px"]]
    tex = warped[y0:y1, x0:x1]
    out = os.path.join(HERE, f"tex_{face}.png")
    cv2.imwrite(out, tex)
    # image de contrôle : traits du gabarit en surimpression
    ge = cv2.Canny(cv2.cvtColor(gab, cv2.COLOR_BGR2GRAY), 50, 150)
    ctrl = warped.copy()
    ctrl[ge > 0] = (0, 255, 255)
    cv2.imwrite(os.path.join(HERE, f"controle_{face}.jpg"), ctrl, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("texture :", out, tex.shape[1], "x", tex.shape[0])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
