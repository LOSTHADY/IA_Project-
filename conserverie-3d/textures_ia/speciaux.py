"""
Textures répétables tirées des images IA qui ne se recalent pas par boîte englobante :

    python textures_ia/speciaux.py

- cuve_corps : 12 tôles égales entre couvre-joints rivetés, raccord invisible autour de la cuve,
               trappe centrée sur u = 0,25 (côté eau, comme la trappe du modèle) ;
- pieux      : bande recadrée, ligne d'eau peinte ramenée au niveau 0 du modèle et effacée ;
- plancher_quai : raccord sans couture dans le sens des planches, coupe sur des joints dans l'autre sens.
"""
import os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda n: os.path.join(HERE, n)


def cuve_corps():
    im = cv2.imread(P("ia_cuve_corps.png"))
    H = im.shape[0]
    straps = [112, 285, 461, 633, 818, 996, 1275, 1452, 1632, 1809, 1994, 2166]   # couvre-joints relevés
    half = 11                                                                       # demi-largeur d'un couvre-joint
    ref = im[:, 1452 - half:1452 + half].copy()                                      # couvre-joint modèle
    panels = []
    for a, b in zip(straps[:-1], straps[1:]):
        inner = im[:, a + half:b - half]
        if b - a > 240:                                    # tôle double : coupée en deux
            m = inner.shape[1] // 2
            panels += [inner[:, :m], inner[:, m:]]
        else:
            panels.append(inner)
    assert len(panels) == 12, len(panels)
    # la trappe (x 487..608) est dans la tôle 461..633, rang 2 ; on veut ce rang centré sur u = 0,25
    p = 180
    strip = []
    for k, pan in enumerate(panels):
        strip.append(cv2.resize(ref, (2 * half, H)) if k else ref)
        strip.append(cv2.resize(pan, (p - 2 * half, H), interpolation=cv2.INTER_AREA))
    S = np.hstack(strip)                                   # couvre-joint centré sur x = half : on recale à 0
    S = np.roll(S, -half, axis=1)
    hatch_k = 2
    # tôle k centrée sur (k + 0.5) p ; on la veut centrée sur 0,25 W = 3 p
    S = np.roll(S, int(round(3 * p - (hatch_k + 0.5) * p)), axis=1)
    cv2.imwrite(P("tex_cuve_corps.png"), S)
    print("cuve_corps", S.shape[1], "x", S.shape[0])


def pieux():
    im = cv2.imread(P("ia_pieux.png"))
    x0, y0, x1, y1 = 76, 22, 946, 1512
    line = 1036                                            # ligne d'eau peinte
    im = im.copy()
    mask = np.zeros(im.shape[:2], np.uint8)
    mask[line - 4:line + 5, x0:x1] = 255
    im = cv2.inpaint(im, mask, 5, cv2.INPAINT_TELEA)
    W, Ht = 398, 1456                                       # 2,6 m x 9,5 m (de -2 à +7,5 m)
    yw = Ht * (7.5 / 9.5)                                   # niveau 0 dans la texture
    ys = np.where(np.arange(Ht) < yw,
                  y0 + np.arange(Ht) * (line - y0) / yw,
                  line + (np.arange(Ht) - yw) * (y1 - line) / (Ht - yw)).astype(np.float32)
    xs = (x0 + np.arange(W) * (x1 - x0) / W).astype(np.float32)
    mx, my = np.meshgrid(xs, ys)
    out = cv2.remap(im, mx, my, cv2.INTER_LINEAR)
    cv2.imwrite(P("tex_pieux.png"), out)
    print("pieux", W, "x", Ht)


def plancher():
    im = cv2.imread(P("ia_plancher_quai.png"))
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    col = cv2.GaussianBlur(g.mean(0).reshape(1, -1), (0, 0), 1.0).ravel()
    W = im.shape[1]
    a = int(np.argmin(col[:45]))                           # joints les plus proches des bords
    b = W - 45 + int(np.argmin(col[W - 45:]))
    im = im[:, a:b]
    H = im.shape[0]
    # sens des planches (vertical) : fondu avec l'image décalée d'une demi-hauteur, sans couture
    rolled = np.roll(im, H // 2, axis=0)
    t = np.abs(np.arange(H) - H / 2) / (H / 2)            # 0 au centre, 1 aux bords
    w = np.clip((t - 0.72) / 0.28, 0, 1).reshape(-1, 1, 1)
    out = (im * (1 - w) + rolled * w).astype(np.uint8)
    cv2.imwrite(P("tex_plancher_quai.png"), out)
    print("plancher_quai", out.shape[1], "x", out.shape[0], "joints", a, b)


def planches_interieures():
    """Travée sans fenêtre du mur intérieur peint (poteau à poteau, plancher à sablière) : bardage intérieur
    répétable pour la halle B, le bâtiment de la cheminée, la partie effondrée et les doublages (3,5 m x 7 m)."""
    im = cv2.imread(P("ia_int_mur_sud.png"))
    x0, x1, ext = 1877, 2154, 10                         # axes des poteaux ; quelques colonnes au-delà pour le raccord
    wide = cv2.resize(im[12:652, x0:x1 + ext], (2 * (x1 + ext - x0), 1280), interpolation=cv2.INTER_CUBIC)
    W, k = 2 * (x1 - x0), 2 * ext
    out = wide[:, :W].astype(np.float32)
    after = wide[:, W:W + k].astype(np.float32)          # ce qui suit le bord droit : doit précéder le bord gauche
    ramp = np.linspace(0, 1, k).reshape(1, -1, 1)
    out[:, :k] = after * (1 - ramp) + out[:, :k] * ramp
    cv2.imwrite(P("tex_int_planches.png"), out.astype(np.uint8))
    print("int_planches", W, "x", out.shape[0])


if __name__ == "__main__":
    planches_interieures()
    cuve_corps()
    pieux()
    plancher()
