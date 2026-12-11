"""
Recale une image peinte par l'IA sur son gabarit, puis découpe la face en texture prête à projeter.

    python textures_ia/recaler.py facade_sud image_ia.png      ->  textures_ia/tex_facade_sud.png
                                                                   textures_ia/controle_facade_sud.jpg

1. Repérage grossier : la face est la zone non blanche ; sa boîte englobante est alignée sur celle du gabarit.
2. Ouvertures : chaque fenêtre ou porte peinte est retrouvée (zone qui tranche sur la couleur du mur,
   plusieurs échelles), puis découpée et recollée exactement sur l'ouverture du modèle ; son ancienne place
   est rebouchée avec le bardage voisin pris à la même hauteur. Les planches restent droites.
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


def wall_mask(img, box):
    """Écart à la couleur dominante du mur (Lab), lissé : fort sur les fenêtres, portes, planches condamnées."""
    x0, y0, x1, y1 = box
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    region = lab[y0:y1, x0:x1].reshape(-1, 3)
    med = np.median(region, axis=0)
    d = np.sqrt(((lab - med) * np.array([0.6, 1.0, 1.0], np.float32)) ** 2).sum(-1) if False else \
        np.sqrt((((lab - med) * np.array([0.6, 1.0, 1.0], np.float32)) ** 2).sum(-1))
    d = cv2.GaussianBlur(d, (0, 0), 2.0)
    m = np.clip((d - 18.0) / 22.0, 0, 1)
    out = np.zeros_like(m)
    out[y0:y1, x0:x1] = m[y0:y1, x0:x1]
    return out


def feather(h, w, f):
    a = np.ones((h, w), np.float32)
    for k in range(f):
        v = (k + 1) / (f + 1)
        a[k, :] = np.minimum(a[k, :], v)
        a[h - 1 - k, :] = np.minimum(a[h - 1 - k, :], v)
        a[:, k] = np.minimum(a[:, k], v)
        a[:, w - 1 - k] = np.minimum(a[:, w - 1 - k], v)
    return a[..., None]


def move_openings(img, ops, box):
    H_, W_ = img.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.2).astype(np.float32)
    found, pending = [], []
    for (x0, y0, x1, y1, kind) in ops:
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        w, h = x1 - x0, y1 - y0
        if kind not in ("win", "lightwin"):
            pending.append((x0, y0, x1, y1))
            continue
        best = None
        for sc in (0.9, 1.0, 1.1, 1.2, 1.32):
            tw, th = max(6, int(w * sc)), max(6, int(h * sc))
            fr, out_ = max(3, int(0.06 * min(tw, th))), 10
            tpl = np.full((th + 2 * (fr + out_), tw + 2 * (fr + out_)), 120, np.float32)   # mur
            tpl[out_:-out_, out_:-out_] = 210                                             # cadre clair
            tpl[out_ + fr:-(out_ + fr), out_ + fr:-(out_ + fr)] = 45                      # vitrage sombre
            R = 140
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            xa, xb = max(0, cx - tpl.shape[1] // 2 - R), min(W_, cx + tpl.shape[1] // 2 + R)
            ya, yb = max(0, cy - tpl.shape[0] // 2 - R), min(H_, cy + tpl.shape[0] // 2 + R)
            if xb - xa <= tpl.shape[1] or yb - ya <= tpl.shape[0]:
                continue
            res = cv2.matchTemplate(gray[ya:yb, xa:xb], tpl, cv2.TM_CCOEFF_NORMED)
            yy, xx = np.mgrid[0:res.shape[0], 0:res.shape[1]]
            sx_all = xa + xx + fr + out_ + tw / 2
            sy_all = ya + yy + fr + out_ + th / 2
            pen = np.hypot(sx_all - cx, sy_all - cy) / 320.0
            sc_map = res - pen
            k = int(np.argmax(sc_map))
            iy, ix = divmod(k, res.shape[1])
            score = float(sc_map[iy, ix])
            if best is None or score > best[0]:
                best = (score, xa + ix + fr + out_, ya + iy + fr + out_, tw, th, float(res[iy, ix]))
        if best and best[5] > 0.27:
            found.append(((x0, y0, x1, y1), best[1:5]))
    # portes et planches condamnées : même décalage que les fenêtres voisines
    for d in pending:
        if not found:
            break
        cx = (d[0] + d[2]) / 2
        near = sorted(found, key=lambda f: abs((f[0][0] + f[0][2]) / 2 - cx))[:2]
        dx = np.median([f[1][0] - f[0][0] for f in near])
        dy = np.median([f[1][1] - f[0][1] for f in near])
        if abs((near[0][0][0] + near[0][0][2]) / 2 - cx) < 260:
            found.append((d, (int(d[0] + dx), int(d[1] + dy), d[2] - d[0], d[3] - d[1])))
    if not found:
        return img
    moves = [np.hypot(s[0] + s[2] / 2 - (d[0] + d[2]) / 2, s[1] + s[3] / 2 - (d[1] + d[3]) / 2) for d, s in found]
    print(f"ouvertures retrouvées : {len(found)}/{len(ops)}, décalage moyen {np.mean(moves):.1f} px, max {np.max(moves):.1f} px")
    if np.max(moves) < 6:
        print("ouvertures déjà en place : image gardée telle quelle")
        return img
    out = img.copy()
    src = img.copy()
    margin = 9
    occupied = np.zeros((H_, W_), np.uint8)
    for (d, (sx, sy, sw, sh)) in found:
        ex, ey = int(0.22 * sw), int(0.22 * sh)
        occupied[max(0, sy - margin - ey):sy + sh + margin + ey, max(0, sx - margin - ex):sx + sw + margin + ex] = 1
        occupied[max(0, d[1] - margin):d[3] + margin, max(0, d[0] - margin):d[2] + margin] = 1
    bx0, by0, bx1, by1 = box
    # a) reboucher les ouvertures peintes avec le mur voisin pris à la même hauteur (bardage vertical)
    for (d, (sx, sy, sw, sh)) in found:
        ex, ey = int(0.22 * sw), int(0.22 * sh)
        x0, y0 = max(bx0, sx - margin - ex), max(by0, sy - margin - ey)
        x1, y1 = min(bx1, sx + sw + margin + ex), min(by1, sy + sh + margin + max(ey, int(0.45 * sh)))
        w, h = x1 - x0, y1 - y0
        best = None
        for off in sorted(range(-4 * w, 4 * w + 1, max(4, w // 6)), key=abs):
            if abs(off) < w:
                continue
            a0, a1 = x0 + off, x1 + off
            if a0 < bx0 or a1 > bx1:
                continue
            o_ = occupied[y0:y1, a0:a1].mean()
            if best is None or o_ < best[0]:
                best = (o_, off)
            if o_ == 0:
                break
        if best is None:
            continue
        patch = src[y0:y1, x0 + best[1]:x1 + best[1]].astype(np.float32)
        al = feather(h, w, 6)
        out[y0:y1, x0:x1] = (patch * al + out[y0:y1, x0:x1].astype(np.float32) * (1 - al)).astype(np.uint8)
    # b) recoller chaque ouverture peinte, à la taille exacte de l'ouverture du modèle
    for (d, (sx, sy, sw, sh)) in found:
        mx_, my_ = int(margin * sw / max(1, d[2] - d[0])), int(margin * sh / max(1, d[3] - d[1]))
        a0, b0 = max(0, sx - mx_), max(0, sy - my_)
        a1, b1 = min(W_, sx + sw + mx_), min(H_, sy + sh + my_)
        patch = src[b0:b1, a0:a1]
        dx0, dy0 = d[0] - margin, d[1] - margin
        dw, dh = d[2] - d[0] + 2 * margin, d[3] - d[1] + 2 * margin
        if dw < 4 or dh < 4 or patch.size == 0:
            continue
        patch = cv2.resize(patch, (dw, dh), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        al = feather(dh, dw, 4)
        tgt = out[dy0:dy0 + dh, dx0:dx0 + dw].astype(np.float32)
        out[dy0:dy0 + dh, dx0:dx0 + dw] = (patch * al + tgt * (1 - al)).astype(np.uint8)
    return out


def main(face, src):
    proj = json.load(open(os.path.join(HERE, "projection.json"), encoding="utf-8"))[face]
    gab = cv2.imread(os.path.join(HERE, proj["image"]))
    W, H = proj["taille"]
    ia = cv2.imread(src)
    if ia is None:
        sys.exit(f"image illisible : {src}")
    # 1. boîtes englobantes ; BOITE="x0,y0,x1,y1" donne la face dans l'image IA quand l'IA a ajouté un toit,
    #    un plancher ou des chevrons autour. EGOUT="y" (pignons) : hauteur de l'égout dans l'image IA,
    #    recalée sur celle du gabarit par un étirement vertical en deux morceaux.
    gx0, gy0, gx1, gy1 = face_bbox(gab, 250)
    if os.environ.get("BOITE"):
        ix0, iy0, ix1, iy1 = [float(v) for v in os.environ["BOITE"].split(",")]
    else:
        ix0, iy0, ix1, iy1 = face_bbox(ia, 238)
    gy = [gy0, gy1]
    iy = [iy0, iy1]
    if os.environ.get("EGOUT"):
        gg = cv2.cvtColor(gab, cv2.COLOR_BGR2GRAY)[:, int(gx0):int(gx1)] < 250
        width = gg.sum(1)
        ge = int(np.argmax(width >= 0.97 * (gx1 - gx0)))
        gy = [gy0, ge, gy1]
        iy = [iy0, float(os.environ["EGOUT"]), iy1]
        print(f"égout : gabarit {ge} px, image IA {iy[1]:.0f} px")
    if os.environ.get("COUPES_Y"):                    # autres hauteurs à faire correspondre (plancher d'étage…)
        for c in os.environ["COUPES_Y"].split(";"):
            a, b = [float(v) for v in c.split(":")]
            gy.append(a)
            iy.append(b)
        order = np.argsort(gy)
        gy, iy = [gy[k] for k in order], [iy[k] for k in order]
    sx = (ix1 - ix0) / max(1, gx1 - gx0)
    xs = (np.arange(W, dtype=np.float32) - gx0) * sx + ix0
    if os.environ.get("PAIRES_X"):                    # bords d'ouvertures : gabarit px -> image IA px
        gxp, ixp = [gx0, gx1], [ix0, ix1]
        for c in os.environ["PAIRES_X"].split(";"):
            a, b = [float(v) for v in c.split(":")]
            gxp.append(a)
            ixp.append(b)
        order = np.argsort(gxp)
        gxp, ixp = [gxp[k] for k in order], [ixp[k] for k in order]
        inside = (np.arange(W) >= gx0) & (np.arange(W) <= gx1)
        xs[inside] = np.interp(np.arange(W)[inside], gxp, ixp)
    ys = np.interp(np.arange(H, dtype=np.float32), gy, iy,
                   left=None, right=None).astype(np.float32)
    lo = np.arange(H) < gy[0]
    hi = np.arange(H) > gy[-1]
    ys[lo] = iy[0] + (np.arange(H)[lo] - gy[0]) * (iy[1] - iy[0]) / max(1, gy[1] - gy[0])
    ys[hi] = iy[-1] + (np.arange(H)[hi] - gy[-1]) * (iy[-1] - iy[-2]) / max(1, gy[-1] - gy[-2])
    mx, my = np.meshgrid(xs, ys)
    warped = cv2.remap(ia, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    # 2. ouvertures : chaque fenêtre ou porte peinte est retrouvée (forme qui tranche sur la couleur du mur),
    #    puis découpée et recollée exactement sur l'ouverture du modèle ; le trou est rebouché avec le mur voisin.
    gx0, gy0, gx1, gy1 = [int(v) for v in (gx0, gy0, gx1, gy1)]
    ops = [o for o in proj.get("ouvertures_px", []) if o[4] != "leaf"]
    if ops and os.environ.get("SANS_DEPLACEMENT") != "1":
        warped = move_openings(warped, ops, (gx0, gy0, gx1, gy1))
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
