"""Painted base-colour textures for the outfit (numpy -> PNG, alpha in A where
the material is alpha-tested). Coat UV: u around the body (0.5 = front centre),
v = height from hem (0) to collar (1), see body.build_coat."""
import math
import numpy as np
from .common import smoothstep, save_png, noise2, blend
from . import body as B

RNG = np.random.default_rng(21)
CLOTH = np.array([0.082, 0.078, 0.098])


def weave(h, w, seed=1, strength=0.06):
    n1 = noise2(h, w, 48, seed=seed, octaves=4)
    yy, xx = np.mgrid[0:h, 0:w]
    fine = 0.5 + 0.25 * np.sin(xx * 1.9) * np.sin(yy * 1.9) + 0.25 * np.sin((xx + yy) * 0.37)
    return 1 + strength * (n1 - 0.5) * 2 + 0.03 * (fine - 0.5)


def coat_cut(size=2048):
    """Returns (U, Vv, z, alpha, trim_mask, edge_dist) for the coat atlas."""
    v, u = np.mgrid[0:size, 0:size]
    U = (u + 0.5) / size; Vv = 1 - (v + 0.5) / size
    z = B.COAT_HEM + Vv * (B.COAT_TOP - B.COAT_HEM)
    du = np.abs(U - 0.5)
    # circumference per height -> metres per u
    zz = np.linspace(B.COAT_HEM, B.COAT_TOP, 64)
    circ = []
    for zi in zz:
        th, x, y = B.coat_section(zi, 256)
        p = np.stack([x, y], -1); circ.append(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1).sum())
    C = np.interp(z, zz, circ)
    dm = du * C                                          # metres from the front centre line
    # V-neck above the obi (left over right overlap ignored), split skirt below
    vneck = np.interp(z, [1.86, 1.95, 2.10, 2.30, 2.44, 2.50, B.COAT_TOP], [0.0, 0.012, 0.035, 0.065, 0.085, 0.072, 0.070])
    split = np.interp(z, [B.COAT_HEM, 0.5, 1.0, 1.5, 1.78, 1.86], [0.20, 0.17, 0.12, 0.06, 0.012, 0.0])
    half = np.where(z > 1.86, vneck, split)
    edge = dm - half                                     # >0 cloth, <0 opening
    alpha = smoothstep(-0.0015, 0.0015, edge)
    # tattered hem: random teeth + a few rips
    nteeth = 46
    xs = np.cumsum(RNG.uniform(0.5, 1.5, nteeth)); xs = xs / xs[-1]
    depth = RNG.uniform(0.04, 0.30, nteeth) * (0.6 + 0.4 * np.abs(np.sin(xs * math.pi * 2)))
    depth[np.abs(xs - 0.5) < 0.12] *= 0.6               # front tatters shorter
    zig = np.interp(U, np.r_[0, xs], np.r_[depth[-1], depth])
    # sharpen: teeth tips
    phase = np.interp(U, np.r_[0, xs], np.r_[0, np.arange(1, nteeth + 1)]) % 1.0
    tooth = np.abs(phase - 0.5) * 2
    cut_z = B.COAT_HEM + zig * (0.25 + 0.75 * tooth ** 1.5) + 0.02 * noise2(size, size, 12, seed=4, octaves=2)
    alpha *= smoothstep(-0.004, 0.004, z - cut_z)
    rips = np.zeros_like(alpha)
    for _ in range(14):
        cu = RNG.uniform(0, 1); cz = RNG.uniform(B.COAT_HEM + 0.15, 0.9)
        w = RNG.uniform(0.006, 0.02); hgt = RNG.uniform(0.04, 0.12)
        dd = ((U - cu) / w) ** 2 + ((z - cz) / hgt) ** 2
        rips = np.maximum(rips, smoothstep(1.0, 0.7, dd + 0.4 * noise2(size, size, 8, seed=9, octaves=2)))
    alpha *= 1 - rips
    torn = np.minimum(z - cut_z, 1.0)
    return U, Vv, z, alpha, edge, torn, rips


def paint_coat(path, size=2048):
    U, Vv, z, alpha, edge, torn, rips = coat_cut(size)
    img = np.ones((size, size, 3)) * CLOTH
    img *= weave(size, size, 2)[..., None]
    # vertical fold shading in the skirt
    folds = 0.5 + 0.5 * np.sin(U * 2 * math.pi * 11 + 0.7 + z * 1.3)
    img *= (1 - 0.10 * smoothstep(1.7, 0.4, z) * folds)[..., None]
    # dark-red scorch toward the torn hem and around rips (energy colour)
    red = np.array([0.42, 0.04, 0.08])
    blend(img, red, 0.75 * smoothstep(0.14, 0.0, torn) * (0.6 + 0.4 * noise2(size, size, 24, seed=5)))
    blend(img, red * 0.8, 0.35 * smoothstep(0.35, 0.05, torn))
    # white lapel trim along the V-neck / front edges (inner kimono collar)
    trim = (edge > 0) & (edge < 0.016) & (z > 1.88)
    trim_a = smoothstep(0.0, 0.002, edge) * smoothstep(0.016, 0.013, edge) * (z > 1.88)
    blend(img, np.array([0.90, 0.89, 0.86]), trim_a)
    # a black band outside the white (coat lapel) with thin stitch line
    stitch = smoothstep(0.0008, 0.0, np.abs(edge - 0.030)) * (z > 1.95)
    blend(img, np.array([0.17, 0.16, 0.19]), 0.6 * stitch)
    # white collar visible around the back of the neck (top band)
    blend(img, np.array([0.90, 0.89, 0.86]), smoothstep(2.505, 2.515, z))
    # thin white piping along the split front edges below the obi
    pip = smoothstep(0.0, 0.002, edge) * smoothstep(0.009, 0.006, edge) * (z < 1.80) * (z > 0.3)
    blend(img, np.array([0.80, 0.78, 0.76]), 0.85 * pip)
    save_png(img, path, alpha)


def paint_lining(path, size=1024):
    U, Vv, z, alpha, edge, torn, rips = coat_cut(size)
    base = np.array([0.20, 0.03, 0.05])
    img = np.ones((size, size, 3)) * base
    img *= weave(size, size, 3, 0.1)[..., None]
    blend(img, np.array([0.55, 0.05, 0.10]), 0.6 * smoothstep(0.9, 0.2, z) * noise2(size, size, 40, seed=8))
    blend(img, np.array([0.06, 0.05, 0.07]), smoothstep(1.7, 1.9, z))      # upper body lining black
    save_png(img, path, alpha)


def paint_cloth(path, size=1024, seed=6):
    img = np.ones((size, size, 3)) * CLOTH
    img *= weave(size, size, seed)[..., None]
    yy, xx = np.mgrid[0:size, 0:size] / size
    img *= (1 - 0.08 * (0.5 + 0.5 * np.sin(xx * 2 * math.pi * 9)))[..., None]
    save_png(img, path)


def paint_white(path, size=512):
    img = np.ones((size, size, 3)) * np.array([0.90, 0.885, 0.85])
    img *= weave(size, size, 12, 0.04)[..., None]
    yy, xx = np.mgrid[0:size, 0:size] / size
    img *= (1 - 0.06 * (0.5 + 0.5 * np.sin(yy * 2 * math.pi * 6)))[..., None]
    save_png(img, path)


def paint_skin(path, size=512):
    img = np.ones((size, size, 3)) * np.array([0.965, 0.800, 0.680])
    img *= (0.985 + 0.03 * noise2(size, size, 60, seed=13))[..., None]
    save_png(img, path)


def paint_sandal(path, size=256):
    yy, xx = np.mgrid[0:size, 0:size] / size
    straw = np.array([0.78, 0.66, 0.45])
    img = np.ones((size, size, 3)) * straw
    img *= (0.85 + 0.15 * (0.5 + 0.5 * np.sin(xx * 2 * math.pi * 40) * np.sin(yy * 2 * math.pi * 8)))[..., None]
    img[(xx > 0.6)] = np.array([0.90, 0.88, 0.84])      # white cord region
    save_png(img, path)
