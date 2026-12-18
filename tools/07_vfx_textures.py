"""Original replacement textures for Yamato's ability VFX (same file names, so
the existing particle materials pick them up after recompiling).

  python tools/07_vfx_textures.py <Part2 vfx_textures_png/particle/abilities/yamato dir>

* shadow_start / shadow_ult emblem (white mask, tinted by the particle):
  Ichigo's Hollow mask silhouette with eye holes, stripe gaps and teeth.
* infinity_slash_buff_symbol: a Getsuga crescent (moon fang).
* hit_flower: a jagged cross-slash burst.
* redemption status textures: the source colour art recoloured to crimson/black.
All shapes are drawn procedurally here; no third-party art.
"""
import colorsys, os, sys, math
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "export", "materials", "particle", "abilities", "yamato")


def ss(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def grid(n):
    y, x = np.mgrid[0:n, 0:n]
    return (x + 0.5) / n * 2 - 1, 1 - (y + 0.5) / n * 2


def save(alpha, path, rgb=(1, 1, 1)):
    n = alpha.shape[0]
    a = np.dstack([np.ones((n, n)) * rgb[0], np.ones((n, n)) * rgb[1], np.ones((n, n)) * rgb[2], np.clip(alpha, 0, 1)])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(path)


def seg_d(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(px - ax - t * dx, py - ay - t * dy)


def hollow_mask(n):
    x, y = grid(n)
    ax = np.abs(x)
    aa = 2.0 / n
    # face outline: wide brow, cheek taper, pointed jaw
    half_w = np.interp(y, [-0.92, -0.70, -0.35, 0.0, 0.40, 0.72, 0.86], [0.04, 0.26, 0.47, 0.58, 0.60, 0.50, 0.20])
    face = ss(aa, -aa, ax - half_w) * ss(-0.93, -0.91, y) * ss(0.88, 0.86, y)
    # jagged top edge (under the hair)
    face *= ss(aa, -aa, y - (0.80 - 0.10 * np.abs(np.sin(x * 9.0)) ** 1.5))
    # eye holes: angular, slanted up and out
    ex, ey = 0.28, 0.20
    u = ax - ex; v = y - ey - 0.35 * u
    eye = (np.abs(u) / 0.20) ** 1.6 + (np.abs(v) / (0.085 - 0.05 * np.clip(u / 0.2, -1, 1))) ** 1.6 < 1
    face *= ~eye
    # red-stripe side (character's left = viewer's right): stripes appear as gaps
    for k in range(3):
        x0 = 0.14 + 0.13 * k
        a0 = math.radians(62 + 6 * k)
        d = seg_d(x, y, x0, 0.31 + 0.02 * k, x0 + 0.7 * math.cos(a0), 0.31 + 0.7 * math.sin(a0))
        face *= ss(0.028, 0.040, d) + (x < 0)
    face *= ss(0.012, 0.022, seg_d(x, y, 0.02, -0.30, 0.02, 0.80))     # nose-line stripe
    # teeth: zigzag mouth across the lower face
    zx = x * 9.0
    zig = -0.48 + 0.055 * (np.abs((zx % 2) - 1) - 0.5)
    face *= ss(0.010, 0.022, np.abs(y - zig)) + (ax > 0.46)
    face *= ss(0.006, 0.014, np.abs(y + 0.48)) + (ax > 0.46)
    return np.clip(face, 0, 1)


def crescent(n):
    x, y = grid(n)
    r1 = np.hypot(x, y); r2 = np.hypot(x - 0.30, y + 0.12)
    a = ss(0.86, 0.82, r1) * ss(0.70, 0.74, r2)
    # brushed tail flicks
    ang = np.arctan2(y, x)
    a *= 0.85 + 0.15 * np.sin(ang * 23) ** 2
    return a


def slash_burst(n):
    x, y = grid(n)
    a = np.zeros_like(x)
    for ang, L, W in [(35, 0.95, 0.10), (-50, 0.9, 0.08), (95, 0.6, 0.05), (160, 0.55, 0.045)]:
        t = math.radians(ang); c, s = math.cos(t), math.sin(t)
        u = x * c + y * s; v = -x * s + y * c
        w = W * np.clip(1 - (np.abs(u) / L) ** 1.4, 0, 1)
        a = np.maximum(a, ss(0.012, 0, np.abs(v) - w))
    return a * ss(1.0, 0.9, np.hypot(x, y))


def recolor(src, dst):
    im = np.array(Image.open(src).convert("RGBA")).astype(float) / 255
    out = im.copy()
    rgb = im[..., :3]
    mx = rgb.max(-1); mn = rgb.min(-1)
    v = mx; s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    # crimson with the source's value; saturation kept high, bright spots pinker
    h = 350 / 360
    s2 = np.clip(np.maximum(s, 0.85) - 0.45 * ss(0.85, 1.0, v) * (1 - s), 0, 1)
    R, G, B = np.vectorize(lambda hh, ss_, vv: colorsys.hsv_to_rgb(hh, ss_, vv), otypes=[float, float, float])(
        np.full(v.shape, h), s2, v * 0.92)
    out[..., 0], out[..., 1], out[..., 2] = R, G, B
    Image.fromarray((out * 255 + 0.5).astype(np.uint8)).save(dst)


def main(src_dir):
    os.makedirs(OUT, exist_ok=True)
    for name, n in [("yamato_shadow_start-removebg-preview_png_b92d6b23.png", 500),
                    ("yamato_shadow_start_png_b9e216ec.png", 2000),
                    ("yamato_shadow_ult.png", 500)]:
        save(hollow_mask(n), os.path.join(OUT, name))
    for name in ["yamato_infinity_slash_buff_symbol.png", "yamato_infinity_slash_buff_symbol1.png"]:
        save(crescent(256), os.path.join(OUT, name))
    save(slash_burst(500), os.path.join(OUT, "hit_flower.png"))
    for name in ["yamato_shadow_redemption_complete_status.png", "yamato_shadow_redemption_nokill_status.png"]:
        recolor(os.path.join(src_dir, name), os.path.join(OUT, name))
    print("written to", OUT, sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main(sys.argv[1])
