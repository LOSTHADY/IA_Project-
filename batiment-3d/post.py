"""Retouche photo des rendus : étalonnage chaud, contraste, vignettage, netteté, grain.
Usage : python post.py renders/front.png [autres.png ...]  ->  renders/front_final.jpg"""
import sys
import numpy as np
from PIL import Image, ImageFilter

rng = np.random.default_rng(3)
for path in sys.argv[1:]:
    im = Image.open(path).convert("RGB")
    im = im.filter(ImageFilter.UnsharpMask(radius=1.6, percent=55, threshold=2))
    a = np.asarray(im).astype(np.float32) / 255.0
    # courbe en S douce
    a = np.clip(a, 0, 1)
    a = a + 0.18 * (a - a * a) * (2 * a - 1) * -1 + 0.0
    s = 0.5 - 0.5 * np.cos(np.pi * a)
    a = 0.65 * a + 0.35 * s
    # étalonnage : ombres légèrement froides, hautes lumières chaudes
    lum = a.mean(axis=2, keepdims=True)
    warm = np.array([1.045, 1.0, 0.93])
    cool = np.array([0.97, 1.0, 1.04])
    a = a * (lum * warm + (1 - lum) * cool)
    # légère saturation
    g = a.mean(axis=2, keepdims=True)
    a = g + (a - g) * 1.08
    # vignettage
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    a = a * (1 - 0.22 * np.clip(r - 0.55, 0, 1) ** 1.6)[..., None]
    # grain
    a = a + rng.normal(0, 0.012, a.shape[:2])[..., None]
    out = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    dst = path.rsplit(".", 1)[0] + "_final.jpg"
    out.save(dst, quality=93)
    print(dst)
