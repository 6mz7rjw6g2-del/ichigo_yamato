"""Ichigo head + neck: a sculpted, anatomically proportioned anime-male head.

Geometry
--------
The head and neck are ONE surface (no separate neck tube), defined like a
box-modelled cage: 18 cross-section rings from the crown to the neck base,
each with 7 control points on one side (front centre, ~22deg, ~45deg, side,
~125deg, ~155deg, back), mirrored to 12 points. The rings follow anatomy:
brow, eye line, cheekbones, nose base, mouth, chin front, the jaw's lower
border (gonion -> menton, the jawline), under-jaw, throat, neck. Rings below
the mouth tilt (front lower than back), so the jaw angle, the jawline and the
under-chin are real geometry. The surface is a tensor-product Catmull-Rom
patch through the cage.

All landmark numbers are in "head centimetres": an adult male head
(23.5 cm crown->chin) scaled to this character, K metres per cm.
Facial features (nose pyramid, alae, brow ridge, eye sockets, cheekbones and
hollows, nasolabial folds, philtrum, lips, chin pad, Adam's apple,
sternocleidomastoids) are displacements along the base-surface normal.

Texture
-------
The face is painted in front-view centimetres (X sideways, Z up) through the
exact UV map: u = 0.5 + 0.5 p (p = around, 0 = front), v = piecewise in the
ring parameter q. So eyes/brows/mouth land precisely on the sculpt.

Compatibility: surface(phi, t) / prof(t) / H / ZC / YC / EYE_T keep the
interface the hair and other modules use (ray-cast on this mesh).
"""
import math
import numpy as np
from .common import catmull, smoothstep, curve_dist as seg_dist, blend, save_png, noise2

H = 0.37                      # crown -> chin (m)
K = H / 23.5                  # metres per head-centimetre
ZC = 2.775                    # world z of head middle
YC = -0.100                   # world y of head axis (face looks to -Y)
Z_EYE = -0.30                 # eye line (cm)
EYE_T = Z_EYE * K / H         # compat (t units)
MC = -0.7 * K                 # compat: forward position of the head axis (m)

# ------------------------------------------------------------------ the cage
_CRANIUM_ANG = np.radians([0, 22, 45, 88, 125, 155, 180])


def _cranium_ring(z, c, a, df, db, nf, nb):
    pts = []
    for th in _CRANIUM_ANG:
        s, co = math.sin(th), math.cos(th)
        n = nf if co >= 0 else nb
        x = a * abs(s) ** (2 / n)
        f = c + (df if co >= 0 else -db) * abs(co) ** (2 / n)
        pts.append((x, f, z))
    return pts


RINGS = [
    _cranium_ring(11.72, -1.0, 0.5, 0.5, 0.5, 2.0, 2.0),
    _cranium_ring(11.15, -1.0, 3.1, 3.0, 3.3, 2.2, 2.1),
    _cranium_ring(9.9, -0.9, 5.4, 5.5, 6.1, 2.3, 2.15),
    _cranium_ring(8.0, -0.8, 6.8, 7.4, 8.4, 2.4, 2.2),
    _cranium_ring(5.9, -0.7, 7.55, 8.65, 9.75, 2.5, 2.25),
    _cranium_ring(4.0, -0.7, 7.75, 9.35, 10.15, 2.6, 2.25),
    # F1 brow
    [(0, 9.15, 2.3), (3.0, 8.8, 2.45), (5.5, 6.9, 2.2), (7.55, 0.6, 2.1), (6.75, -6.2, 2.1), (4.25, -9.4, 2.1), (0, -10.25, 2.1)],
    # F2 eye line
    [(0, 8.35, -0.25), (3.05, 7.8, -0.35), (5.75, 5.7, -0.55), (7.35, 0.6, -0.4), (6.6, -6.0, -0.3), (4.15, -9.15, -0.3), (0, -9.95, -0.3)],
    # F3 cheekbones
    [(0, 8.55, -3.0), (2.9, 7.8, -3.0), (5.75, 5.55, -2.8), (7.05, 1.2, -2.6), (6.45, -5.6, -2.6), (4.05, -8.6, -2.6), (0, -9.3, -2.6)],
    # F4 nose base
    [(0, 8.85, -6.0), (2.75, 8.0, -6.0), (5.35, 5.0, -5.7), (6.6, 0.9, -5.3), (6.2, -5.0, -5.1), (3.9, -7.9, -5.1), (0, -8.5, -5.1)],
    # F5 mouth
    [(0, 9.0, -8.2), (2.55, 8.05, -8.15), (4.95, 5.15, -8.0), (6.1, 0.8, -7.8), (5.85, -4.6, -7.6), (3.75, -7.45, -7.5), (0, -8.1, -7.5)],
    # F5b chin front
    [(0, 9.05, -10.4), (2.3, 8.15, -10.25), (4.75, 4.9, -9.35), (6.05, 0.55, -8.85), (5.7, -4.4, -8.7), (3.7, -7.2, -8.6), (0, -7.85, -8.6)],
    # F6 lower border of the jaw: menton .. gonion (the jawline)
    [(0, 7.9, -11.7), (2.3, 7.25, -11.45), (4.75, 4.3, -10.45), (6.0, 0.15, -9.3), (5.55, -4.3, -9.4), (3.65, -7.05, -9.5), (0, -7.75, -9.5)],
    # F7 under the jaw
    [(0, 5.3, -12.35), (2.65, 4.85, -12.15), (4.45, 2.2, -11.2), (5.4, -1.1, -10.7), (5.25, -4.6, -10.6), (3.6, -7.15, -10.5), (0, -7.85, -10.5)],
    # F8 throat top
    [(0, 4.45, -13.4), (2.8, 3.85, -13.25), (4.65, 1.3, -12.8), (5.3, -2.0, -12.5), (5.05, -5.3, -12.3), (3.5, -7.5, -12.1), (0, -8.15, -12.0)],
    # F9 mid neck
    [(0, 4.0, -15.6), (2.8, 3.35, -15.5), (4.7, 0.8, -15.3), (5.3, -2.5, -15.1), (4.95, -5.9, -14.9), (3.45, -8.0, -14.7), (0, -8.6, -14.6)],
    # F10 low neck
    [(0, 3.25, -18.2), (2.95, 2.55, -18.15), (4.95, -0.1, -18.05), (5.6, -3.3, -17.9), (5.3, -6.9, -17.75), (3.65, -9.1, -17.6), (0, -9.6, -17.5)],
    # F11 neck base (horizontal: the body skin joins here)
    [(0, 2.95, -20.5), (3.15, 2.2, -20.5), (5.45, -0.5, -20.5), (6.35, -3.75, -20.5), (6.0, -7.4, -20.5), (4.05, -9.75, -20.5), (0, -10.25, -20.5)],
    # F12 tuck inside the body skin
    [(0, 2.6, -23.0), (3.0, 1.85, -23.0), (5.3, -0.8, -23.0), (6.2, -4.0, -23.0), (5.85, -7.6, -23.0), (3.95, -9.6, -23.0), (0, -10.0, -23.0)],
]
NR = len(RINGS)
Q_BROW, Q_EYE, Q_NOSE, Q_MOUTH, Q_JAW, Q_UNDER, Q_BASE = 6, 7, 9, 10, 12, 13, 17


def _full_ring(r):
    """7 half-ring controls -> 12 controls around (front, +X side, back, -X side)."""
    half = np.array(r, float)
    mirror = half[5:0:-1].copy(); mirror[:, 0] *= -1
    return np.vstack([half, mirror])


CAGE = np.stack([_full_ring(r) for r in RINGS])        # (NR, 12, 3) cm


def _cr(P0, P1, P2, P3, u):
    u = u[..., None]
    return 0.5 * ((2 * P1) + (-P0 + P2) * u + (2 * P0 - 5 * P1 + 4 * P2 - P3) * u ** 2
                  + (-P0 + 3 * P1 - 3 * P2 + P3) * u ** 3)


def p_to_s(p):
    """Around parameter p in [-1,1) (0 front, + = character's left) -> control index space [-6,6)."""
    return 6 * (0.6 * p + 0.4 * p * np.abs(p))


def _base_cm(p, q):
    """Base surface (no features), cm. p, q flat arrays."""
    q = np.clip(q, 0, NR - 1)
    i = np.clip(np.floor(q).astype(int), 0, NR - 2); u = q - i
    ext = np.concatenate([2 * CAGE[:1] - CAGE[1:2], CAGE, 2 * CAGE[-1:] - CAGE[-2:-1]])   # clamped ends
    R = _cr(ext[i], ext[i + 1], ext[i + 2], ext[i + 3], u[:, None].repeat(12, 1))        # (n, 12, 3)
    s = p_to_s(p) % 12
    k = np.floor(s).astype(int); w = s - k
    idx = np.stack([(k - 1) % 12, k % 12, (k + 1) % 12, (k + 2) % 12], 1)
    G = np.take_along_axis(R, idx[..., None].repeat(3, 2), 1)
    return _cr(G[:, 0], G[:, 1], G[:, 2], G[:, 3], w)


def base_cm(p, q, chunk=200000):
    p = np.asarray(p, float); q = np.asarray(q, float)
    shp = np.broadcast(p, q).shape
    pf = np.broadcast_to(p, shp).ravel(); qf = np.broadcast_to(q, shp).ravel()
    out = np.empty((pf.size, 3))
    for a in range(0, pf.size, chunk):
        out[a:a + chunk] = _base_cm(pf[a:a + chunk], qf[a:a + chunk])
    return out.reshape(shp + (3,))


def base_normal_cm(p, q, e=1e-3):
    dp = base_cm(p + e, q) - base_cm(p - e, q)
    dq = base_cm(p, q + e) - base_cm(p, q - e)
    n = np.cross(dq, dp)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    return n


# ------------------------------------------------------------------ features
def g2(x, y, sx, sy):
    return np.exp(-(x / sx) ** 2 - (y / sy) ** 2)


def _seg_field(X, Z, a, b, sig):
    a = np.array(a, float); b = np.array(b, float); d = b - a
    t = np.clip(((X - a[0]) * d[0] + (Z - a[1]) * d[1]) / (d @ d), 0, 1)
    return np.exp(-((X - a[0] - t * d[0]) ** 2 + (Z - a[1] - t * d[1]) ** 2) / sig ** 2), t


def features(X, Z):
    """Displacement (cm, along the outward normal) at front-view (X, Z) cm."""
    ax = np.abs(X)
    d = np.zeros_like(X)
    # --- nose: straight pyramid, sharp ridge, flat sides (anime male) ---
    zt = [1.0, -0.25, -2.5, -4.4, -5.05, -5.6, -6.05, -6.4]
    ht = [0.0, 0.32, 1.15, 2.0, 2.35, 1.75, 0.45, 0.0]
    wt = [0.9, 1.05, 1.25, 1.55, 1.75, 1.9, 1.7, 1.5]
    h = np.interp(-Z, [-z for z in zt], ht)
    w = np.interp(-Z, [-z for z in zt], wt)
    s = np.clip(ax / w, 0, 1)
    d += h * (1 - s) ** 1.35
    d += 0.22 * g2(X, Z + 5.0, 0.55, 0.55)                                   # tip ball
    d += 0.55 * g2(ax - 1.30, Z + 5.55, 0.48, 0.55)                          # alae (nostril wings)
    d -= 0.16 * np.exp(-((np.hypot(ax - 1.30, (Z + 5.5) * 0.9) - 0.62) / 0.13) ** 2) * (Z > -6.0)  # alar crease
    # --- brow ridge + glabella + frown (corrugator) ---
    win = smoothstep(-0.2, 0.9, ax) * (1 - smoothstep(4.6, 5.9, ax)) + 0.6 * (1 - smoothstep(0, 0.9, ax))
    d += 0.55 * win * np.exp(-((Z - (2.25 - 0.12 * ax)) / 0.8) ** 2)
    d += 0.22 * g2(ax - 1.15, Z - 1.45, 0.55, 0.45)
    # --- eyes: socket, upper-lid ledge, slight lower-lid ---
    d -= 0.48 * g2(ax - 3.1, Z - 0.0, 1.85, 1.15)
    d += 0.16 * g2(ax - 3.15, Z - 0.62, 1.35, 0.28)
    d += 0.06 * g2(ax - 3.1, Z + 0.95, 1.2, 0.25)
    # --- cheekbones, hollow under them, masseter ---
    d += 0.32 * g2(ax - 4.85, Z + 2.55, 1.25, 0.95)
    d -= 0.34 * g2(ax - 4.35, Z + 6.6, 1.05, 1.45)
    d += 0.16 * g2(ax - 5.35, Z + 8.0, 0.8, 1.1)
    # --- nasolabial folds ---
    f, tt = _seg_field(ax, Z, (1.75, -5.35), (3.0, -8.6), 0.26)
    d -= 0.16 * f
    f2, _ = _seg_field(ax, Z, (2.1, -5.25), (3.35, -8.4), 0.45)
    d += 0.09 * f2
    # --- mouth: philtrum, lips, mouth line, corners, mentolabial sulcus ---
    ph = (Z < -6.1) & (Z > -7.3)
    d += 0.10 * np.exp(-((ax - 0.45) / 0.18) ** 2) * ph
    d -= 0.05 * np.exp(-(X / 0.2) ** 2) * ph
    ul = 0.42 * np.clip(1 - (ax / 2.05) ** 2, 0, 1) ** 0.7
    d += ul * np.exp(-((Z + 7.55) / 0.42) ** 2)
    d -= 0.24 * np.exp(-((Z + 8.15) / 0.17) ** 2) * (1 - smoothstep(1.8, 2.2, ax))
    d -= 0.14 * g2(ax - 2.05, Z + 8.1, 0.22, 0.28)
    ll = 0.40 * np.clip(1 - (ax / 1.7) ** 2, 0, 1) ** 0.6
    d += ll * np.exp(-((Z + 8.68) / 0.42) ** 2)
    d -= 0.33 * np.exp(-((Z + 9.55) / 0.38) ** 2) * np.clip(1 - (ax / 1.9) ** 2, 0, 1)
    # --- chin pad (square, masculine) ---
    d += 0.42 * g2(X, Z + 10.45, 1.75, 0.8) * (1 + 0.2 * g2(ax - 1.1, Z + 10.5, 0.6, 0.6))
    # --- neck: Adam's apple, sternocleidomastoids, jugular notch ---
    d += 0.55 * g2(X, Z + 15.2, 0.72, 1.05)
    scm, _ = _seg_field(ax, Z, (4.9, -11.2), (1.05, -20.3), 0.62)
    d += 0.30 * scm
    d -= 0.35 * g2(X, Z + 20.3, 1.0, 0.7)
    return d


def _front_weight(n):
    return smoothstep(0.15, 0.6, n[..., 1])


def surface_cm(p, q, with_features=True):
    """Final surface (cm, local X/F/Z) and base normals."""
    P = base_cm(p, q)
    n = base_normal_cm(p, q)
    if with_features:
        d = features(P[..., 0], P[..., 2]) * _front_weight(n)
        # the neck features also apply at the sides (SCM), the face ones only at the front
        P = P + n * d[..., None]
    return P, n


def to_world(X, F, Z):
    """Local metres (X, forward, up) -> world."""
    return np.stack([X, YC - F, ZC + Z], -1)


def cm_to_world(P):
    return to_world(P[..., 0] * K, P[..., 1] * K, P[..., 2] * K)


# ------------------------------------------------------------------ UV layout
_QV = ([0, 5, Q_UNDER, NR - 1], [1.0, 0.82, 0.17, 0.0])


def q_to_v(q):
    return np.interp(q, *_QV)


def v_to_q(v):
    return np.interp(v, _QV[1][::-1], _QV[0][::-1])


def p_to_u(p):
    return 0.5 + 0.5 * p


def u_to_p(u):
    return 2 * u - 1


# ------------------------------------------------------------------ mesh
def _q_samples():
    qs = []
    for i in range(NR - 1):
        n = 10 if 5 <= i < Q_UNDER + 1 else 5
        qs.extend(np.linspace(i, i + 1, n, endpoint=False))
    qs.append(NR - 1)
    return np.array(qs)


def head_mesh_arrays(nu=176, smooth_face=0.35):
    p = np.linspace(-1, 1, nu, endpoint=False)
    q = _q_samples()
    PP, QQ = np.meshgrid(p, q)
    P, nb = surface_cm(PP, QQ)
    # normals of the final surface (central differences on the grid, wrapped in p)
    du = np.roll(P, -1, 1) - np.roll(P, 1, 1)
    dv = np.zeros_like(P); dv[1:-1] = P[2:] - P[:-2]; dv[0] = P[1] - P[0]; dv[-1] = P[-1] - P[-2]
    nt = np.cross(dv, du); nt /= np.linalg.norm(nt, axis=-1, keepdims=True) + 1e-12
    if np.mean(np.sum(nt * nb, -1)) < 0:
        nt = -nt
    # light smoothing toward the base shape on the face: features still shade, no noise
    w = smooth_face * _front_weight(nb) * (QQ > 5.5) * (QQ < Q_UNDER)
    N = nt * (1 - w[..., None]) + nb * w[..., None]
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    return p, q, P, N


def build_head(mat, nu=176):
    """Head + neck mesh (wrapped rings, a cap fan at the crown, open at the neck base)."""
    from .common import bpy_mesh
    p, q, P, N = head_mesh_arrays(nu)
    rows = len(q)
    Pw = cm_to_world(P).reshape(-1, 3)
    Nw = np.stack([N[..., 0], -N[..., 1], N[..., 2]], -1).reshape(-1, 3)
    U = p_to_u(p); Vr = q_to_v(q)
    verts = list(Pw); nrm = list(Nw)
    top = len(verts); verts.append(cm_to_world(np.array([0, -1.0, 11.76]))); nrm.append(np.array([0, 0, 1.0]))
    F, UV = [], []
    for j in range(rows - 1):
        for i in range(nu):
            i2 = (i + 1) % nu
            F.append((j * nu + i, (j + 1) * nu + i, (j + 1) * nu + i2, j * nu + i2))
            u1, u2 = U[i], (U[i2] if i2 else 1.0)
            UV += [(u1, Vr[j]), (u1, Vr[j + 1]), (u2, Vr[j + 1]), (u2, Vr[j])]
    for i in range(nu):
        i2 = (i + 1) % nu; u1, u2 = U[i], (U[i2] if i2 else 1.0)
        F.append((i, i2, top)); UV += [(u1, Vr[0]), (u2, Vr[0]), ((u1 + u2) / 2, 1.0)]
    ob = bpy_mesh("ichigo_head", verts, F, UV, mat)
    me = ob.data
    import bmesh
    bm = bmesh.new(); bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    cen = np.array([0, YC, ZC])
    out = np.mean([np.dot(np.array(f.normal), np.array(f.calc_center_median()) - cen) for f in bm.faces[: nu * 40]])
    bm.free()
    if out < 0:
        for poly in me.polygons:
            poly.flip()
    me.normals_split_custom_set_from_vertices([tuple(map(float, n)) for n in nrm])
    _head_weights(ob, P.reshape(-1, 3), np.repeat(q, nu))
    return ob


def _head_weights(ob, Pcm, qv):
    """Head bone for the skull/face/jaw; neck_0/spine blend (same as the body skin) down the neck."""
    from .body import Skin, torso_weights
    n = len(ob.data.vertices)
    Pw = np.array([v.co for v in ob.data.vertices])
    h = np.ones(n)
    zc = np.r_[Pcm[:, 2], 11.76]
    qq = np.r_[qv, 0.0]
    h = np.maximum((qq <= Q_UNDER).astype(float) * smoothstep(Q_UNDER + 0.01, Q_UNDER - 0.6, qq),
                   smoothstep(-14.5, -10.0, zc))
    h = np.clip(h + (qq <= Q_JAW), 0, 1)
    sk = Skin(n)
    sub = Skin(n)
    torso_weights(Pw, sub)
    # merge: (1-h) * torso weights + h * head
    for name, w in sub.w.items():
        sk.add([name], (w * (1 - h))[:, None])
    sk.add(["head"], h[:, None])
    sk.apply(ob)


# ------------------------------------------------------------------ compat API (hair, cap)
_BVH = None


def _bvh():
    global _BVH
    if _BVH is None:
        from mathutils.bvhtree import BVHTree
        p, q, P, _ = head_mesh_arrays(nu=240)
        rows, nu = P.shape[:2]
        Pm = (P * K).reshape(-1, 3)
        polys = [(j * nu + i, j * nu + (i + 1) % nu, (j + 1) * nu + (i + 1) % nu, (j + 1) * nu + i)
                 for j in range(rows - 1) for i in range(nu)]
        top = len(Pm); Pm = np.vstack([Pm, [[0, -1.0 * K, 11.76 * K]]])
        polys += [(i, (i + 1) % nu, top) for i in range(nu)]
        _BVH = BVHTree.FromPolygons([tuple(v) for v in Pm], polys)
    return _BVH


def surface(phi, t):
    """Point of the head surface at azimuth phi (0 = front, + = +X) and height t*H,
    by ray-casting horizontally from the head axis. Returns local metres (X, forward, Z)."""
    from mathutils import Vector
    phi = np.asarray(phi, float); t = np.asarray(t, float)
    shp = np.broadcast(phi, t).shape
    ph = np.broadcast_to(phi, shp).ravel(); tt = np.broadcast_to(t, shp).ravel()
    bvh = _bvh()
    out = np.empty((ph.size, 3))
    for k in range(ph.size):
        z = float(np.clip(tt[k], -0.5, 0.4995)) * H
        o = Vector((0.0, MC, z)); d = Vector((math.sin(ph[k]), math.cos(ph[k]), 0.0))
        loc, nrm, idx, dist = bvh.ray_cast(o, d)
        if loc is None:
            loc = o
        out[k] = (loc.x, loc.y, z)
    out = out.reshape(shp + (3,))
    return out[..., 0], out[..., 1], out[..., 2]


base_point = surface


def prof(t):
    """Compat: only m (index 5, the head axis' forward position) is meaningful."""
    t = np.asarray(t, float); z = np.zeros_like(t)
    return z, z, z, z, z, z + MC, z


# ------------------------------------------------------------------ ears
def build_ears(mat):
    """Ears with helix rim, antihelix, concha bowl, tragus and lobe, set on the
    head side behind the jaw ramus (top at brow level, lobe at the nose base)."""
    from .common import bpy_mesh
    import bmesh
    nr, na = 22, 64
    r = np.linspace(0, 1, nr)
    a = np.linspace(0, 2 * math.pi, na, endpoint=False)
    R, A = np.meshgrid(r, a, indexing="ij")
    # outline (cm): taller than wide, broad top, narrower lobe; u = back(+)/front(-), w = up
    hu = 1.75 + 0.35 * np.sin(A) + 0.25 * np.cos(A)
    hw = 3.15 - 0.25 * (np.sin(A) < 0) * np.abs(np.sin(A))
    u = R * hu * np.cos(A); w = R * hw * np.sin(A) + 0.35
    # relief out of the head side (cm)
    helix = 0.55 * np.exp(-((R - 0.9) / 0.09) ** 2) * (1 - 0.8 * np.exp(-((A - 4.3) / 0.5) ** 2))
    antihelix = 0.30 * np.exp(-((R - 0.62) / 0.1) ** 2) * (np.sin(A) > -0.3)
    concha = -0.55 * np.exp(-(R / 0.45) ** 2) * (np.sin(A) < 0.6)
    tragus = 0.45 * g2(u + 1.25, w + 0.3, 0.35, 0.45)
    lobe = 0.25 * np.exp(-((R - 0.55) / 0.3) ** 2) * (np.sin(A) < -0.6)
    rel = 0.25 + 0.7 * R ** 1.5 + helix + antihelix + concha + tragus + lobe
    rel *= smoothstep(1.0, 0.97, R) * 0.4 + 0.6
    obs = []
    for side in (1, -1):
        cen = np.array([side * 6.55, -1.25, -2.55])                  # cm, on the head side
        tilt = math.radians(14)                                       # top leans back
        flare = math.radians(18)                                      # stands out from the head
        out_n = np.array([side * math.cos(flare), -math.sin(flare), 0.0])
        back = np.array([side * math.sin(flare) * 0.0, -1.0, 0.0]); back -= out_n * back.dot(out_n); back /= np.linalg.norm(back)
        up = np.array([0, 0, 1.0])
        bu = back * math.cos(tilt) + up * math.sin(tilt)
        bw = -back * math.sin(tilt) + up * math.cos(tilt)
        P = cen + u[..., None] * bu + w[..., None] * bw + rel[..., None] * out_n
        # back face of the rim (thickness) handled by a second shell
        Pb = cen + (u * 0.98)[..., None] * bu + (w * 0.98)[..., None] * bw + (rel * 0.35 - 0.12)[..., None] * out_n
        allP = np.vstack([P.reshape(-1, 3), Pb.reshape(-1, 3)])
        F = []
        off = nr * na
        for i in range(nr - 1):
            for j in range(na):
                qd = [i * na + j, i * na + (j + 1) % na, (i + 1) * na + (j + 1) % na, (i + 1) * na + j]
                F.append(qd); F.append([off + v for v in qd[::-1]])
        i = nr - 1
        for j in range(na):
            F.append([i * na + j, off + i * na + j, off + i * na + (j + 1) % na, i * na + (j + 1) % na])
        uv0 = (0.985, 0.03)                                           # plain-skin texel
        UV = [uv0] * sum(len(f) for f in F)
        ob = bpy_mesh("ichigo_ear_" + ("L" if side > 0 else "R"), cm_to_world(allP), F, UV, mat)
        bm = bmesh.new(); bm.from_mesh(ob.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(ob.data); bm.free()
        obs.append(ob)
    return obs


def neck_base_ring(n=256):
    """World points of the neck-base ring (where the body skin joins)."""
    p = np.linspace(-1, 1, n, endpoint=False)
    P, _ = surface_cm(p, np.full(n, float(Q_BASE - 1)))
    return cm_to_world(P)


def head_surface_world(p, q):
    P, _ = surface_cm(np.asarray(p, float), np.asarray(q, float))
    return cm_to_world(P)


# ------------------------------------------------------------------ face texture
def _curve(pts, n=64):
    return catmull(pts, n)


def _y_on(curve, X):
    o = np.argsort(curve[:, 0])
    return np.interp(X, curve[o, 0], curve[o, 1], left=np.nan, right=np.nan)


def face_shapes():
    """Feature curves in front-view cm (X = |x| for the mirrored features, Z up)."""
    ze = Z_EYE
    S = {}
    # narrow, intense almond eye; inner corner low and sharp, outer end long
    S["upper"] = _curve([(1.50, ze - 0.12), (1.95, ze + 0.26), (2.70, ze + 0.56), (3.55, ze + 0.62),
                         (4.30, ze + 0.46), (4.85, ze + 0.17)])
    S["lower"] = _curve([(1.56, ze - 0.16), (2.25, ze - 0.42), (3.10, ze - 0.50), (3.95, ze - 0.38), (4.62, ze - 0.02)])
    S["iris_c"] = (3.12, ze + 0.06)
    S["iris_r"] = 0.56
    S["crease"] = _curve([(2.25, ze + 0.86), (3.05, ze + 1.00), (3.85, ze + 0.96), (4.55, ze + 0.70)])
    S["flick"] = _curve([(4.55, ze + 0.30), (4.95, ze + 0.16), (5.35, ze - 0.06)])
    S["inner"] = _curve([(1.50, ze - 0.12), (1.40, ze - 0.30), (1.62, ze - 0.24)], 12)
    # brows: thick, low, pressed down to the centre (frown), sit right on the lid
    S["brow_top"] = _curve([(0.55, ze + 1.42), (1.55, ze + 1.78), (2.85, ze + 2.12), (4.15, ze + 2.12),
                            (5.15, ze + 1.82), (5.75, ze + 1.28)])
    S["brow_bot"] = _curve([(0.55, ze + 0.98), (1.55, ze + 1.10), (2.85, ze + 1.38), (4.15, ze + 1.46),
                            (5.15, ze + 1.30), (5.75, ze + 1.02)])
    S["frown"] = [_curve([(0.30, ze + 1.05), (0.42, ze + 1.55), (0.62, ze + 2.05)], 16),
                  _curve([(0.85, ze + 1.75), (1.0, ze + 2.2)], 10)]
    # nose: shadow side line (character's right), tip and nostrils
    S["nose_line"] = _curve([(-0.55, ze + 0.6), (-0.72, -2.4), (-0.95, -4.4), (-0.78, -5.35)], 80)
    S["nose_tip"] = _curve([(-0.62, -5.55), (-0.25, -5.72), (0.30, -5.70), (0.62, -5.52)], 30)
    S["nostril"] = (0.72, -5.95)
    # mouth: firm, short, slightly down-turned; lower-lip shadow stroke
    S["mouth"] = _curve([(-1.85, -8.28), (-0.95, -8.12), (0.0, -8.10), (0.95, -8.12), (1.85, -8.28)])
    S["lip_low"] = _curve([(-0.75, -8.98), (0.0, -9.05), (0.75, -8.98)], 30)
    return S


def _surface_xyz_for_uv(U, Vv):
    p = u_to_p(U); q = v_to_q(Vv)
    P = base_cm(p, q)
    return p, q, P


def paint_face(path, size=2048, ult=False):
    """Face base colour, painted in front-view cm on the sculpt."""
    v, u = np.mgrid[0:size, 0:size]
    U = (u + 0.5) / size
    Vv = 1.0 - (v + 0.5) / size
    p, q, P = _surface_xyz_for_uv(U, Vv)
    X, F, Z = P[..., 0], P[..., 1], P[..., 2]
    ax = np.abs(X)
    front = np.abs(p) < 0.42
    m = front

    skin = np.array([0.945, 0.775, 0.650])
    img = np.ones((size, size, 3)) * skin
    img *= (0.985 + 0.03 * noise2(size, size, 220, seed=3))[..., None]
    # warmth: cheeks, nose, ears region; cooler neck/back
    blend(img, (0.95, 0.66, 0.56), 0.16 * g2(ax - 4.3, Z + 3.6, 1.8, 1.6) * m)
    blend(img, (0.94, 0.66, 0.56), 0.14 * g2(X, Z + 4.6, 0.8, 1.4) * m)
    blend(img, (0.86, 0.62, 0.52), 0.20 * smoothstep(-11.0, -13.5, Z))
    blend(img, (0.88, 0.64, 0.54), 0.18 * smoothstep(0.35, 0.8, np.abs(p)))
    # anime under-jaw shadow on the neck (sharp-edged band following the jawline)
    jaw_z = np.interp(ax, [0, 2.3, 4.75, 6.0, 7.0], [-11.7, -11.45, -10.45, -9.3, -9.0])
    sh = smoothstep(jaw_z - 0.15, jaw_z - 0.45, Z) * smoothstep(jaw_z - 4.2, jaw_z - 2.6, Z) * (q > Q_JAW - 0.3)
    blend(img, (0.80, 0.56, 0.47), 0.55 * sh * (np.abs(p) < 0.55))
    # hair shadow on the forehead and temples (bangs are over it)
    blend(img, (0.80, 0.53, 0.40), 0.42 * smoothstep(3.2, 4.6, Z))
    blend(img, (0.85, 0.60, 0.48), 0.28 * smoothstep(1.6, 3.2, Z) * smoothstep(1.0, 2.0, ax))

    S = face_shapes()
    up = _y_on(S["upper"], ax); lo = _y_on(S["lower"], ax)
    inside = m & np.isfinite(up) & np.isfinite(lo) & (Z < up) & (Z > lo)
    up_ok = np.isfinite(up)
    up = np.nan_to_num(up, nan=99.0); lo = np.nan_to_num(lo, nan=-99.0)
    aa = 0.012

    # sclera, with the upper-lid shadow band
    white = np.array([0.95, 0.94, 0.92]) if not ult else np.array([0.03, 0.02, 0.025])
    blend(img, white, inside.astype(float))
    if not ult:
        blend(img, (0.70, 0.64, 0.66), 0.8 * np.where(inside, smoothstep(0.30, 0.0, up - Z), 0))
        blend(img, (0.86, 0.82, 0.82), 0.4 * np.where(inside, smoothstep(0.25, 0.0, Z - lo), 0))
    cx, cz = S["iris_c"]; r = S["iris_r"]
    dist = np.hypot(ax - cx, (Z - cz) * 0.92)
    ia = np.where(inside, smoothstep(r + aa, r - aa, dist), 0)
    if not ult:
        col_top = np.array([0.20, 0.09, 0.035]); col_bot = np.array([0.66, 0.40, 0.17])
        grad = smoothstep(cz + r * 0.7, cz - r * 0.9, Z)[..., None]
        icol = col_top + (col_bot - col_top) * grad
        rays = 0.9 + 0.1 * np.sin(np.arctan2(Z - cz, ax - cx) * 22)
        icol = icol * rays[..., None]
        img[...] = img * (1 - ia[..., None]) + icol * ia[..., None]
        blend(img, (0.07, 0.03, 0.015), ia * smoothstep(r * 0.82, r * 0.98, dist))        # limbal ring
        blend(img, (0.03, 0.015, 0.01), ia * smoothstep(0.24, 0.20, dist))                  # pupil
        blend(img, (0.10, 0.04, 0.02), 0.85 * ia * smoothstep(0.32, 0.0, up - Z))           # lid shadow on iris
        hl = g2(ax - (cx + 0.20), Z - (cz + 0.18), 0.11, 0.08)
        blend(img, (1, 0.99, 0.96), 0.95 * hl * inside)
        blend(img, (1, 0.93, 0.80), 0.55 * g2(ax - (cx - 0.22), Z - (cz - 0.26), 0.08, 0.045) * inside)
    else:
        gold = np.array([0.93, 0.76, 0.28])
        img[...] = img * (1 - ia[..., None]) + gold * ia[..., None]
        blend(img, (1.0, 0.96, 0.62), ia * smoothstep(r * 0.75, 0.0, dist) * 0.55)
        blend(img, (0.02, 0.01, 0.0), ia * g2(ax - cx, Z - cz, 0.08, 0.38))               # slit pupil
        blend(img, (0.55, 0.30, 0.04), ia * smoothstep(r * 0.82, r, dist))

    # upper lash line: thick, heavier toward the outer end, sharp inner corner
    d_up, s_up = seg_dist(ax, Z, S["upper"], margin=0.4)
    thick = 0.07 + 0.14 * smoothstep(0.0, 0.55, s_up) - 0.05 * smoothstep(0.9, 1.0, s_up)
    lash = m * smoothstep(thick + aa, thick - aa, d_up) * (Z >= up - thick * 0.6)
    blend(img, (0.08, 0.04, 0.035), lash)
    d_f, s_f = seg_dist(ax, Z, S["flick"], margin=0.3)
    blend(img, (0.08, 0.04, 0.035), m * smoothstep(0.10 * (1 - s_f) + aa, 0.10 * (1 - s_f) - aa, d_f))
    d_i, _ = seg_dist(ax, Z, S["inner"], margin=0.2)
    blend(img, (0.30, 0.13, 0.10), 0.8 * m * smoothstep(0.05 + aa, 0.05 - aa, d_i))
    d_lo, s_lo = seg_dist(ax, Z, S["lower"], margin=0.3)
    tl = 0.035 * smoothstep(0.3, 0.85, s_lo)
    blend(img, (0.30, 0.15, 0.11), m * smoothstep(tl + aa, tl - aa * 0.5, d_lo) * smoothstep(0.3, 0.6, s_lo))
    d_c, s_c = seg_dist(ax, Z, S["crease"], margin=0.3)
    blend(img, (0.60, 0.38, 0.30), 0.85 * m * smoothstep(0.035 + aa, 0.035 - aa * 0.5, d_c) * (1 - smoothstep(0.8, 1, s_c)))
    # lid skin between lash line and crease a touch darker (depth)
    blend(img, (0.84, 0.62, 0.52), 0.40 * m * up_ok * (Z > up) * (Z < up + 0.42) * (~inside))

    # brows: solid anime shape with hair-stroke texture and a dark lower edge
    bt = _y_on(S["brow_top"], ax); bb = _y_on(S["brow_bot"], ax)
    bm_ = m & np.isfinite(bt) & np.isfinite(bb)
    bt = np.nan_to_num(bt, nan=-99.0); bb = np.nan_to_num(bb, nan=99.0)
    ba = np.where(bm_, smoothstep(aa, -aa, Z - bt) * smoothstep(-aa, aa, Z - bb), 0)
    taper = smoothstep(0.45, 0.85, ax) * (1 - 0.3 * smoothstep(5.2, 5.75, ax))
    strokes = 0.9 + 0.1 * np.sin(ax * 40 + Z * 22)
    bcol = np.array([0.66, 0.27, 0.07]) * strokes[..., None]
    a = ba * np.clip(taper * 1.15, 0, 1)
    img[...] = img * (1 - a[..., None]) + bcol * a[..., None]
    db_, _ = seg_dist(ax, Z, S["brow_bot"], margin=0.3)
    blend(img, (0.38, 0.13, 0.04), 0.9 * m * smoothstep(0.07, 0.0, db_) * smoothstep(0.7, 1.2, ax) * (ax < 5.7))
    for fl in S["frown"]:
        d, _ = seg_dist(ax, Z, fl, margin=0.2)
        blend(img, (0.62, 0.38, 0.30), 0.75 * m * smoothstep(0.03 + aa, 0.03 - aa, d))

    # nose: side shadow line, soft underside, nostrils
    d, s = seg_dist(X, Z, S["nose_line"], margin=0.3)
    blend(img, (0.74, 0.48, 0.38), 0.6 * m * smoothstep(0.06, 0.0, d) * np.sin(np.clip(s, 0, 1) * math.pi) ** 0.4)
    blend(img, (0.82, 0.56, 0.45), 0.35 * m * smoothstep(-0.25, -1.4, X) * smoothstep(-0.3, -1.0, X) * (Z < 0.3) * (Z > -5.4)
          * (ax < 1.5))
    d, s = seg_dist(X, Z, S["nose_tip"], margin=0.2)
    blend(img, (0.58, 0.32, 0.26), 0.7 * m * smoothstep(0.04 + aa, 0.04 - aa, d) * np.sin(np.clip(s, 0, 1) * math.pi) ** 0.5)
    nx, nz = S["nostril"]
    blend(img, (0.42, 0.20, 0.16), 0.85 * m * g2(ax - nx, Z - nz, 0.22, 0.08))
    # mouth
    d, s = seg_dist(X, Z, S["mouth"], margin=0.3)
    mw = 0.035 + 0.03 * np.sin(np.clip(s, 0, 1) * math.pi)
    blend(img, (0.32, 0.15, 0.12), m * smoothstep(mw + aa, mw - aa, d))
    d, _ = seg_dist(X, Z, S["lip_low"], margin=0.2)
    blend(img, (0.80, 0.55, 0.46), 0.5 * m * smoothstep(0.07, 0.0, d))
    blend(img, (0.90, 0.64, 0.56), 0.22 * m * g2(X, Z + 7.6, 1.6, 0.32))          # upper-lip tint
    blend(img, (0.92, 0.68, 0.60), 0.18 * m * g2(X, Z + 8.7, 1.3, 0.35))          # lower-lip tint
    save_png(img, path)
    return img
