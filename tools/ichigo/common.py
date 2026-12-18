"""Shared helpers for the Ichigo (Bankai) build scripts.

All geometry is generated procedurally in Blender (bpy) around the A-posed
Yamato rig (see 01_make_apose.py), so every part is original work and fits the
game skeleton exactly. Units: Blender metres as imported from the Yamato GLB
(1 unit = 39.37 Source units). Character faces -Y, character's left is +X.
"""
import json, math, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("ICHIGO_WORK", os.path.join(ROOT, "build"))
TEX = os.path.join(ROOT, "source", "textures")

# palette (from the brief + reference art)
COL = {
    "cloth": (0.082, 0.078, 0.098),      # #151419
    "hair": (0.949, 0.533, 0.196),       # #F28832
    "mask": (0.898, 0.871, 0.820),       # #E5DED1
    "energy": (0.682, 0.063, 0.173),     # #AE102C
    "eye_ult": (0.933, 0.757, 0.282),    # #EEC148
    "skin": (0.953, 0.792, 0.663),
    "white": (0.93, 0.92, 0.89),
}


def joints():
    with open(os.path.join(WORK, "joints.json")) as f:
        return json.load(f)


def V(a):
    return np.asarray(a, dtype=np.float64)


def catmull(points, n=200):
    """Sample a Catmull-Rom spline through 2D/3D points -> (n, d) array."""
    P = np.asarray(points, float)
    P = np.vstack([P[0] * 2 - P[1], P, P[-1] * 2 - P[-2]])
    out = []
    segs = len(P) - 3
    for i in range(segs):
        p0, p1, p2, p3 = P[i:i + 4]
        for t in np.linspace(0, 1, max(2, n // segs), endpoint=(i == segs - 1)):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.array(out)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def seg_dist(px, py, poly):
    """Distance from points (px,py) to polyline poly (N,2); also returns param s in [0,1] along it."""
    best = np.full(px.shape, 1e9)
    bests = np.zeros(px.shape)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
    tot = L[-1] if L[-1] > 0 else 1
    for i in range(len(poly) - 1):
        ax, ay = poly[i]; bx, by = poly[i + 1]
        dx, dy = bx - ax, by - ay
        ll = dx * dx + dy * dy + 1e-18
        h = np.clip(((px - ax) * dx + (py - ay) * dy) / ll, 0, 1)
        d = np.hypot(px - ax - h * dx, py - ay - h * dy)
        m = d < best
        best = np.where(m, d, best)
        bests = np.where(m, (L[i] + h * math.sqrt(ll)) / tot, bests)
    return best, bests


def curve_dist(px, py, poly, margin=0.004):
    """seg_dist evaluated only inside the curve's bounding box (+margin)."""
    d = np.full(px.shape, 1e9); s = np.zeros(px.shape)
    lo = poly.min(0) - margin; hi = poly.max(0) + margin
    m = (px > lo[0]) & (px < hi[0]) & (py > lo[1]) & (py < hi[1])
    if m.any():
        dd, ss = seg_dist(px[m], py[m], poly)
        d[m] = dd; s[m] = ss
    return d, s


def poly_inside(px, py, poly):
    """Even-odd point in polygon (vectorised)."""
    inside = np.zeros(px.shape, bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        c = ((y1 > py) != (y2 > py)) & (px < (x2 - x1) * (py - y1) / (y2 - y1 + 1e-18) + x1)
        inside ^= c
    return inside


def poly_sdf(px, py, poly):
    d, _ = seg_dist(px, py, np.vstack([poly, poly[:1]]))
    return np.where(poly_inside(px, py, poly), -d, d)


def blend(img, color, alpha):
    a = np.clip(alpha, 0, 1)[..., None]
    img[...] = img * (1 - a) + np.asarray(color, float)[None, None, :] * a


def save_png(arr, path, alpha=None):
    from PIL import Image
    os.makedirs(os.path.dirname(path), exist_ok=True)
    a = np.clip(arr, 0, 1)
    if alpha is not None:
        a = np.dstack([a, np.clip(alpha, 0, 1)])
    Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(path)


def noise2(h, w, scale, seed=0, octaves=4):
    """Cheap fractal value noise in [0,1] (h,w)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w))
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        gh, gw = max(2, int(h / scale) + 2), max(2, int(w / scale) + 2)
        g = rng.random((gh, gw))
        yy = np.linspace(0, gh - 1.001, h); xx = np.linspace(0, gw - 1.001, w)
        y0 = yy.astype(int); x0 = xx.astype(int)
        fy = (yy - y0)[:, None]; fx = (xx - x0)[None, :]
        fy = fy * fy * (3 - 2 * fy); fx = fx * fx * (3 - 2 * fx)
        a = g[y0][:, x0]; b = g[y0][:, x0 + 1]; c = g[y0 + 1][:, x0]; d = g[y0 + 1][:, x0 + 1]
        out += amp * (a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy)
        tot += amp; amp *= 0.5; scale /= 2
    return out / tot


# ---------------------------------------------------------------- bpy helpers
def bpy_mesh(name, verts, faces, uvs=None, mat=None, smooth=True, coll=None):
    """Create a mesh object. uvs: per-loop list/array matching faces flattening."""
    import bpy
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(int(i) for i in f) for f in faces])
    me.validate(clean_customdata=False)
    if uvs is not None:
        uvl = me.uv_layers.new(name="UVMap")
        flat = np.asarray(uvs, float).reshape(-1, 2)
        uvl.data.foreach_set("uv", flat.ravel())
    for p in me.polygons:
        p.use_smooth = smooth
    ob = bpy.data.objects.new(name, me)
    (coll or bpy.context.scene.collection).objects.link(ob)
    if mat is not None:
        me.materials.append(mat)
    return ob


def grid_faces(nu, nv, wrap_u=False):
    """Quad faces for a (nv rows x nu cols) vertex grid, row-major."""
    F = []
    cols = nu if wrap_u else nu - 1
    for j in range(nv - 1):
        for i in range(cols):
            a = j * nu + i; b = j * nu + (i + 1) % nu
            F.append((a, b, b + nu, a + nu))
    return F
