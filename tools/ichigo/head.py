"""Ichigo head: analytic anime-male head surface (Kubo-style long V jaw, straight
nose, heavy brow ridge), ears, and a painted 2048^2 face texture.

The head is a deformed sphere: every horizontal slice is a pair of
super-ellipses (front / back) whose width, depth and squareness are given by
profile tables below; facial features are smooth displacements added on top.
Because the surface is analytic, the face texture is painted *in front-view
coordinates* (X = sideways, Z = height, metres) and sampled through the exact
UV mapping, so eyes/brows/mouth land precisely where the geometry is.
"""
import math
import numpy as np
from .common import catmull, smoothstep, curve_dist as seg_dist, poly_inside, blend, save_png, noise2, V

H = 0.37                      # chin -> crown
ZC = 2.805                    # world z of t = 0 (head middle)
YC = -0.100                   # world y of head axis (face looks to -Y)
EYE_T = -0.055                # eye line (t units)

_T_W = [-0.5, -0.47, -0.42, -0.35, -0.27, -0.18, -0.08, 0.02, 0.12, 0.22, 0.32, 0.40, 0.46, 0.5]
_W = [0.0, 0.019, 0.034, 0.053, 0.073, 0.090, 0.100, 0.107, 0.113, 0.115, 0.109, 0.092, 0.062, 0.0]
_T_F = [-0.5, -0.47, -0.42, -0.36, -0.30, -0.22, -0.12, -0.04, 0.03, 0.12, 0.22, 0.32, 0.40, 0.46, 0.5]
_F = [0.082, 0.103, 0.111, 0.117, 0.119, 0.120, 0.121, 0.122, 0.127, 0.127, 0.123, 0.110, 0.088, 0.055, 0.0]
_T_B = [-0.5, -0.46, -0.40, -0.34, -0.28, -0.22, -0.12, 0.0, 0.12, 0.22, 0.32, 0.40, 0.46, 0.5]
_B = [-0.082, -0.050, -0.010, 0.040, 0.095, 0.130, 0.158, 0.168, 0.167, 0.157, 0.132, 0.098, 0.058, 0.0]
_T_N = [-0.5, -0.44, -0.34, -0.22, -0.10, 0.05, 0.25, 0.5]
_NF = [1.25, 1.40, 1.70, 2.15, 2.55, 2.60, 2.35, 2.0]
_NB = [1.8, 1.9, 2.1, 2.25, 2.3, 2.3, 2.2, 2.0]


def prof(t):
    W = np.interp(t, _T_W, _W); F = np.interp(t, _T_F, _F); B = np.interp(t, _T_B, _B)
    nf = np.interp(t, _T_N, _NF); nb = np.interp(t, _T_N, _NB)
    D = F + B
    m = F - 0.56 * D            # split (widest) line, forward coordinate
    return W, F, B, nf, nb, m, D


def _spow(x, p):
    return np.sign(x) * np.abs(x) ** p


def base_point(phi, t):
    """Local coords (X sideways +left, Yf forward, Z up) before features."""
    W, F, B, nf, nb, m, D = prof(t)
    s, c = np.sin(phi), np.cos(phi)
    front = c >= 0
    n = np.where(front, nf, nb)
    X = W * _spow(s, 2.0 / n)
    Yf = np.where(front, m + 0.56 * D * np.abs(c) ** (2.0 / nf), m - 0.44 * D * np.abs(c) ** (2.0 / nb))
    return X, Yf, t * H


def g2(x, y, sx, sy):
    return np.exp(-(x / sx) ** 2 - (y / sy) ** 2)


def features(X, t):
    """Forward displacement (metres) of facial features at (X, t)."""
    ax = np.abs(X)
    d = np.zeros_like(X)
    # nose ridge: from between the eyes down to the tip
    tip = -0.245
    s = np.clip((EYE_T + 0.02 - t) / (EYE_T + 0.02 - tip), 0, 1)
    p = np.where(t >= tip, 0.029 * s ** 1.25, 0.029 * np.exp(-((t - tip) / 0.022) ** 2))
    sig = 0.0045 + 0.0085 * s ** 1.5
    d += p * np.exp(-np.abs(X / sig) ** 1.6)
    d += 0.0055 * g2(ax - 0.0115, t - (tip + 0.012), 0.0060, 0.022)          # alae
    d -= 0.0030 * g2(ax - 0.0175, t - (tip + 0.005), 0.0040, 0.03)           # alar crease
    # brow ridge + glabella
    win = smoothstep(0.004, 0.02, ax) * (1 - smoothstep(0.075, 0.098, ax))
    d += 0.0065 * win * np.exp(-((t - 0.035 + 0.25 * (ax - 0.05)) / 0.040) ** 2)
    d += 0.0028 * g2(X, t - 0.03, 0.012, 0.05)
    # eye sockets (anime: shallow)
    d -= 0.0070 * g2(ax - 0.046, t - (EYE_T - 0.005), 0.021, 0.048)
    # upper-eyelid fold: tiny ledge
    d += 0.0012 * g2(ax - 0.047, t - (EYE_T + 0.032), 0.018, 0.012)
    # cheekbones and cheek plane
    d += 0.0055 * g2(ax - 0.074, t + 0.125, 0.020, 0.065)
    d -= 0.0025 * g2(ax - 0.062, t + 0.26, 0.018, 0.07)
    # mouth: philtrum, lips, mouth groove, corners
    d += 0.0030 * g2(X, t + 0.335, 0.020, 0.022) * (1 + 0.4 * g2(X, 0, 0.004, 1))
    d -= 0.0016 * g2(X, t + 0.362, 0.024, 0.008)
    d += 0.0034 * g2(X, t + 0.392, 0.018, 0.020)
    d -= 0.0020 * g2(ax - 0.026, t + 0.36, 0.006, 0.02)
    d -= 0.0016 * g2(X, t + 0.418, 0.016, 0.012)                               # mentolabial sulcus
    # chin
    d += 0.0055 * g2(X, t + 0.458, 0.016, 0.030)
    return d


def front_weight(phi):
    return smoothstep(0.05, 0.55, np.cos(phi))


def surface(phi, t):
    X, Yf, Z = base_point(phi, t)
    Yf = Yf + features(X, t) * front_weight(phi)
    return X, Yf, Z


def to_world(X, Yf, Z):
    return np.stack([X, YC - Yf, ZC + Z], -1)


# ------------------------------------------------------------------ UV layout
A_FRONT = math.radians(82)


def phi_to_u(phi):
    a = np.abs(phi)
    g = np.where(a < A_FRONT, 0.62 * a / A_FRONT, 0.62 + 0.38 * (a - A_FRONT) / (math.pi - A_FRONT))
    return 0.5 + 0.5 * np.sign(phi) * g


def u_to_phi(u):
    g = np.abs(2 * u - 1)
    a = np.where(g < 0.62, g / 0.62 * A_FRONT, A_FRONT + (g - 0.62) / 0.38 * (math.pi - A_FRONT))
    return np.sign(2 * u - 1) * a


def t_to_v(t):
    return np.where(t <= 0.15, (t + 0.5) / 0.65 * 0.75, 0.75 + (t - 0.15) / 0.35 * 0.25)


def v_to_t(v):
    return np.where(v <= 0.75, v / 0.75 * 0.65 - 0.5, 0.15 + (v - 0.75) / 0.25 * 0.35)


# ------------------------------------------------------------------ geometry
def head_grid(nu=112, nv=96):
    s = np.linspace(-1, 1, nu + 1)
    phi = math.pi * np.sign(s) * np.abs(s) ** 1.30
    a = np.linspace(0, 1, nv)
    t = -0.5 + a                                   # uniform then densify face
    t = np.where(a < 0.72, -0.5 + (a / 0.72) * 0.66, 0.16 + (a - 0.72) / 0.28 * 0.34)
    PH, T = np.meshgrid(phi, t)
    return PH, T


def _grid_normals(P):
    """Vertex normals of a (rows, cols(wrapped), 3) grid via central differences."""
    du = np.roll(P, -1, 1) - np.roll(P, 1, 1)
    dv = np.zeros_like(P); dv[1:-1] = P[2:] - P[:-2]; dv[0] = P[1] - P[0]; dv[-1] = P[-1] - P[-2]
    n = np.cross(dv, du)
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)


def build_head(mat, nu=128, nv=104, smooth_face=0.9):
    """Closed head mesh (wrapped rings + 2 poles) with per-loop UVs and
    custom normals smoothed toward the feature-less base shape on the face
    (clean cel shading, the usual anime-face technique)."""
    from .common import bpy_mesh
    s = np.linspace(-1, 1, nu, endpoint=False)
    phi = math.pi * np.sign(s) * np.abs(s) ** 1.30
    a = np.linspace(0, 1, nv)[1:-1]
    t = np.where(a < 0.72, -0.5 + (a / 0.72) * 0.66, 0.16 + (a - 0.72) / 0.28 * 0.34)
    PH, T = np.meshgrid(phi, t)
    X, Yf, Z = surface(PH, T)
    P = to_world(X, Yf, Z)
    Xb, Yb, Zb = base_point(PH, T)
    Pb = to_world(Xb, Yb, Zb)
    n_true = _grid_normals(P); n_base = _grid_normals(Pb)
    # normals point outward? (grid winding) -> orient by comparing with radial dir
    cen = np.array([0, YC, ZC])
    if np.mean(np.sum(n_true * (P - cen), -1)) < 0:
        n_true = -n_true; n_base = -n_base
    w = smooth_face * front_weight(PH) * (1 - smoothstep(0.12, 0.25, T))
    N = n_true * (1 - w[..., None]) + n_base * w[..., None]
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    rows = len(t)
    verts = list(P.reshape(-1, 3))
    nrm = list(N.reshape(-1, 3))
    bot = len(verts); verts.append(to_world(*surface(np.array(0.0), np.array(-0.5)))); nrm.append(np.array([0, -0.55, -0.83]))
    top = len(verts); verts.append(to_world(*surface(np.array(0.0), np.array(0.5)))); nrm.append(np.array([0, 0, 1.0]))
    U = phi_to_u(phi); Vr = t_to_v(t)
    F, UV = [], []
    for j in range(rows - 1):
        for i in range(nu):
            i2 = (i + 1) % nu
            F.append((j * nu + i, j * nu + i2, (j + 1) * nu + i2, (j + 1) * nu + i))
            u1, u2 = U[i], (U[i2] if i2 else 1.0)
            UV += [(u1, Vr[j]), (u2, Vr[j]), (u2, Vr[j + 1]), (u1, Vr[j + 1])]
    for i in range(nu):
        i2 = (i + 1) % nu; u1, u2 = U[i], (U[i2] if i2 else 1.0)
        F.append((bot, i2, i)); UV += [((u1 + u2) / 2, 0.0), (u2, Vr[0]), (u1, Vr[0])]
        j = rows - 1
        F.append((j * nu + i, j * nu + i2, top)); UV += [(u1, Vr[j]), (u2, Vr[j]), ((u1 + u2) / 2, 1.0)]
    ob = bpy_mesh("ichigo_head", verts, F, UV, mat)
    me = ob.data
    # make faces point outward
    import bmesh
    bm = bmesh.new(); bm.from_mesh(me)
    flip = np.mean([f.normal.dot(f.calc_center_median() - __import__("mathutils").Vector(cen)) for f in bm.faces]) < 0
    bm.free()
    if flip:
        for p in me.polygons:
            p.flip()
    me.normals_split_custom_set_from_vertices([tuple(map(float, n)) for n in nrm])
    return ob


def build_ears(mat):
    """Two ears: elliptic shells with raised helix rim and hollow concha."""
    from .common import bpy_mesh, grid_faces
    import bpy
    nr, na = 14, 40
    r = np.linspace(0, 1, nr)
    a = np.linspace(0, 2 * math.pi, na, endpoint=False)
    R, A = np.meshgrid(r, a, indexing="ij")
    # ear outline in its own plane (u forward/back, w up), C-shaped (wider top)
    hu = 0.020 + 0.006 * np.sin(A)          # half-width, wider at top
    hw = 0.040
    u = R * hu * np.cos(A); w = R * hw * np.sin(A) - 0.004 * R * np.cos(A) ** 2
    depth = 0.006 * smoothstep(0.72, 0.95, R) - 0.008 * (1 - R ** 2) * (1 - smoothstep(0.6, 0.9, R)) \
        + 0.004 * np.exp(-((R - 0.55) / 0.12) ** 2) * (np.sin(A) < -0.2)
    verts, faces, uvs = [], [], []
    obs = []
    for side in (1, -1):
        t0 = -0.135
        W, F, B, nf, nb, m, D = prof(np.array(t0))
        base = np.array([side * (float(W) - 0.004), YC - (float(m) - 0.022), ZC + t0 * H])
        # ear plane: normal points out (+side x) tilted back 18deg
        tilt = math.radians(20)
        nrm = np.array([side * math.cos(tilt), math.sin(tilt), 0.0])
        fwd = np.array([-side * math.sin(tilt) * 0 + 0, -1.0, 0.0])
        fwd = fwd - nrm * fwd.dot(nrm); fwd /= np.linalg.norm(fwd)
        up = np.array([0, 0, 1.0])
        P = base[None, None, :] + u[..., None] * fwd + w[..., None] * up + (depth + 0.010 * R)[..., None] * nrm
        P = P.reshape(-1, 3)
        Fc = []
        for i in range(nr - 1):
            for j in range(na):
                q = [i * na + j, i * na + (j + 1) % na, (i + 1) * na + (j + 1) % na, (i + 1) * na + j]
                Fc.append(q if side > 0 else q[::-1])
        uv = np.stack([0.5 + 0.45 * R * np.cos(A), 0.5 + 0.45 * R * np.sin(A)], -1).reshape(-1, 2)
        uvl = [uv[i] * [0.12, 0.12] + [0.88, 0.0] for f in Fc for i in f]   # corner of face atlas
        ob = bpy_mesh("ichigo_ear_" + ("L" if side > 0 else "R"), P, Fc, uvl, mat)
        import bmesh
        bm = bmesh.new(); bm.from_mesh(ob.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(ob.data); bm.free()
        obs.append(ob)
    return obs


# ------------------------------------------------------------------ face texture
def _curve(pts, n=48):
    return catmull(pts, n)


def _y_on(curve, X):
    """Height of a (monotone in X) curve at X."""
    o = np.argsort(curve[:, 0])
    return np.interp(X, curve[o, 0], curve[o, 1], left=np.nan, right=np.nan)


def face_shapes():
    """Feature curves in front-view metres (X = |x| for left eye, Z up)."""
    ze = EYE_T * H                                    # eye line
    S = {}
    # upper lid: inner corner low & sharp (scowl), flat-ish top, outer flick
    S["upper"] = _curve([(0.0200, ze - 0.0030), (0.030, ze + 0.0045), (0.045, ze + 0.0076),
                         (0.058, ze + 0.0072), (0.068, ze + 0.0040), (0.0745, ze + 0.0004)])
    S["lower"] = _curve([(0.0215, ze - 0.0036), (0.035, ze - 0.0066), (0.050, ze - 0.0074),
                         (0.063, ze - 0.0054), (0.0705, ze - 0.0014)])
    S["iris_c"] = (0.0470, ze + 0.0004)
    S["iris_r"] = 0.0092
    # eyelid crease (double lid) and lash flick
    S["crease"] = _curve([(0.036, ze + 0.0105), (0.050, ze + 0.0118), (0.062, ze + 0.0102), (0.071, ze + 0.0060)])
    S["flick"] = _curve([(0.0700, ze + 0.0028), (0.0755, ze + 0.0006), (0.0800, ze - 0.0026)])
    # brows: thick, low, angled down to the centre (frown), outer tail drops
    S["brow_top"] = _curve([(0.0070, ze + 0.0128), (0.022, ze + 0.0185), (0.042, ze + 0.0225),
                            (0.062, ze + 0.0225), (0.078, ze + 0.0185), (0.087, ze + 0.0120)])
    S["brow_bot"] = _curve([(0.0070, ze + 0.0072), (0.022, ze + 0.0102), (0.042, ze + 0.0140),
                            (0.062, ze + 0.0152), (0.078, ze + 0.0130), (0.087, ze + 0.0112)])
    # frown lines between the brows
    S["frown"] = [_curve([(0.0030, ze + 0.0100), (0.0042, ze + 0.0160), (0.0060, ze + 0.0225)], 12),
                  _curve([(0.0080, ze + 0.0195), (0.0098, ze + 0.0250)], 8)]
    # nose: one-sided bridge shadow line + nostrils
    zt = -0.245 * H
    S["nose_line"] = _curve([(-0.0060, ze + 0.0020), (-0.0075, zt + 0.030), (-0.0085, zt + 0.010), (-0.0050, zt - 0.002)], 80)
    S["nostril"] = (0.0085, zt - 0.0050)
    S["nose_tip"] = _curve([(-0.0105, zt - 0.0012), (-0.0060, zt - 0.0050), (0.0015, zt - 0.0058), (0.0060, zt - 0.0042)], 30)
    # mouth: firm, slightly down-turned
    zm = -0.362 * H
    S["mouth"] = _curve([(-0.0235, zm - 0.0018), (-0.012, zm + 0.0002), (0.0, zm + 0.0004), (0.012, zm + 0.0002), (0.0235, zm - 0.0018)])
    S["lip_low"] = _curve([(-0.010, zm - 0.0068), (0.0, zm - 0.0075), (0.010, zm - 0.0068)], 40)
    return S


def paint_face(path, size=2048, ult=False):
    """Paint the face base-colour. ult=True: hollow eyes (black sclera, gold iris)."""
    v, u = np.mgrid[0:size, 0:size]
    U = (u + 0.5) / size
    Vv = 1.0 - (v + 0.5) / size
    phi = u_to_phi(U); t = v_to_t(Vv)
    X, Yf, Z = base_point(phi, t)
    front = np.cos(phi)
    ax = np.abs(X)

    skin = np.array([0.965, 0.800, 0.680])
    img = np.ones((size, size, 3)) * skin
    n = noise2(size, size, 220, seed=3)
    img *= (0.985 + 0.03 * n)[..., None]
    # warm cheeks / nose tip, cooler jaw underside and back
    blend(img, (0.97, 0.70, 0.60), 0.18 * g2(ax - 0.062, t + 0.2, 0.025, 0.10) * (front > 0))
    blend(img, (0.95, 0.70, 0.60), 0.15 * g2(X, t + 0.24, 0.012, 0.04) * (front > 0))
    blend(img, (0.86, 0.62, 0.52), 0.35 * smoothstep(-0.40, -0.48, t) * (front < 0.6))
    blend(img, (0.90, 0.66, 0.55), 0.25 * smoothstep(0.1, -0.5, front))
    # hair shadow band on the forehead / temples (hair is drawn over it)
    blend(img, (0.80, 0.52, 0.38), 0.45 * smoothstep(0.17, 0.27, t))
    blend(img, (0.84, 0.58, 0.45), 0.30 * smoothstep(0.08, 0.20, t) * smoothstep(0.03, 0.08, ax))

    S = face_shapes()
    m = front > 0.25
    Xe = ax  # mirror both eyes
    up = _y_on(S["upper"], Xe); lo = _y_on(S["lower"], Xe)
    inside = m & np.isfinite(up) & np.isfinite(lo) & (Z < up) & (Z > lo)
    up_ok = np.isfinite(up)
    up = np.nan_to_num(up, nan=9.0); lo = np.nan_to_num(lo, nan=-9.0)
    aa = 0.00035

    # eye white with lid shadow
    white = np.array([0.95, 0.93, 0.90]) if not ult else np.array([0.035, 0.02, 0.025])
    ew = np.where(inside, 1.0, 0.0)
    blend(img, white, ew)
    if not ult:
        sh = np.where(inside, smoothstep(0.0045, 0.0, up - Z), 0)
        blend(img, (0.74, 0.66, 0.66), 0.75 * sh)
    # iris
    cx, cz = S["iris_c"]; r = S["iris_r"]
    dist = np.hypot(Xe - cx, Z - cz)
    iris = inside & (dist < r + aa)
    ia = np.where(inside, smoothstep(r + aa, r - aa, dist), 0)
    if not ult:
        ring = smoothstep(r * 0.55, r, dist)
        col_in = np.array([0.62, 0.36, 0.14]); col_out = np.array([0.24, 0.11, 0.04])
        grad = smoothstep(cz + r, cz - r, Z)[..., None]          # lighter at bottom
        icol = col_out + (col_in - col_out) * ((1 - ring)[..., None] * 0.6 + 0.4 * grad)
        img[...] = img * (1 - ia[..., None]) + icol * ia[..., None]
        blend(img, (0.05, 0.025, 0.015), ia * smoothstep(r * 0.88, r * 0.98, dist))      # limbal ring
        blend(img, (0.04, 0.02, 0.015), ia * smoothstep(0.0040, 0.0032, dist))           # pupil
        blend(img, (0.15, 0.06, 0.03), 0.8 * ia * smoothstep(0.004, 0.0, up - Z))         # lid shadow on iris
        hl = g2(Xe - (cx + 0.0030), Z - (cz + 0.0030), 0.0017, 0.0013)
        blend(img, (1, 0.98, 0.95), 0.95 * hl * inside)
        blend(img, (1, 0.95, 0.85), 0.6 * g2(Xe - (cx - 0.0035), Z - (cz - 0.004), 0.0012, 0.0007) * inside)
    else:
        gold = np.array([0.98, 0.80, 0.25])
        img[...] = img * (1 - ia[..., None]) + gold * ia[..., None]
        blend(img, (1.0, 0.95, 0.6), ia * smoothstep(r * 0.7, 0.0, dist) * 0.6)
        blend(img, (0.02, 0.01, 0.0), ia * g2(Xe - cx, Z - cz, 0.0013, 0.0055))          # slit pupil
        blend(img, (0.6, 0.35, 0.05), ia * smoothstep(r * 0.85, r, dist))

    # upper lash line: thick, tapered, darker at outer half
    d_up, s_up = seg_dist(Xe, Z, S["upper"])
    thick = 0.0011 + 0.0021 * smoothstep(0.0, 0.7, s_up) - 0.0010 * smoothstep(0.88, 1.0, s_up)
    lash = m * smoothstep(thick + aa, thick - aa, d_up) * (Z >= np.nan_to_num(up, nan=-9) - thick * 1.1)
    blend(img, (0.10, 0.05, 0.04), lash)
    d_f, s_f = seg_dist(Xe, Z, S["flick"])
    blend(img, (0.10, 0.05, 0.04), m * smoothstep(0.0011 * (1 - s_f) + aa, 0.0011 * (1 - s_f) - aa, d_f))
    d_lo, s_lo = seg_dist(Xe, Z, S["lower"])
    tl = 0.00045 * smoothstep(0.25, 0.8, s_lo)
    blend(img, (0.30, 0.17, 0.13), m * smoothstep(tl + aa, tl - aa * 0.5, d_lo) * smoothstep(0.2, 0.5, s_lo))
    d_c, s_c = seg_dist(Xe, Z, S["crease"])
    blend(img, (0.62, 0.40, 0.33), 0.8 * m * smoothstep(0.00045 + aa, 0.00045 - aa * 0.5, d_c) * (1 - smoothstep(0.75, 1, s_c)))
    blend(img, (0.86, 0.66, 0.58), 0.45 * m * up_ok * (Z > up) * (Z < up + 0.0055) * (~inside))

    # brows
    bt = _y_on(S["brow_top"], Xe); bb = _y_on(S["brow_bot"], Xe)
    bmask = m & np.isfinite(bt) & np.isfinite(bb)
    bt = np.nan_to_num(bt, nan=9.0); bb = np.nan_to_num(bb, nan=-9.0)
    bmask_a = np.where(bmask, smoothstep(aa, -aa, Z - bt) * smoothstep(-aa, aa, Z - bb), 0)
    taper = smoothstep(0.0068, 0.0105, Xe) * (1 - 0.35 * smoothstep(0.07, 0.085, Xe))
    hairs = 0.93 + 0.07 * np.sin((Xe * 2600 + Z * 1500))
    bcol = np.array([0.62, 0.25, 0.07]) * hairs[..., None]
    a = bmask_a * np.clip(taper * 1.2, 0, 1)
    img[...] = img * (1 - a[..., None]) + bcol * a[..., None]
    db, _ = seg_dist(Xe, Z, S["brow_bot"])
    blend(img, (0.42, 0.16, 0.05), 0.85 * m * smoothstep(0.0008, 0.0, db) * smoothstep(0.012, 0.02, Xe) * (Xe < 0.083))
    for fl in S["frown"]:
        d, _ = seg_dist(Xe, Z, fl)
        blend(img, (0.64, 0.40, 0.32), 0.75 * m * smoothstep(0.00042 + aa, 0.00042 - aa, d))

    # nose
    d, s = seg_dist(X, Z, S["nose_line"])
    blend(img, (0.78, 0.52, 0.42), 0.55 * m * smoothstep(0.0007, 0.0, d) * np.sin(np.clip(s, 0, 1) * math.pi) ** 0.5)
    d, s = seg_dist(X, Z, S["nose_tip"])
    blend(img, (0.55, 0.30, 0.25), 0.9 * m * smoothstep(0.00055 + aa, 0.00055 - aa, d) * np.sin(np.clip(s, 0, 1) * math.pi) ** 0.4)
    blend(img, (0.84, 0.60, 0.50), 0.35 * m * g2(X - 0.004, Z - (S["nostril"][1] - 0.004), 0.007, 0.0022))
    # mouth
    d, s = seg_dist(X, Z, S["mouth"])
    mw = 0.00055 + 0.00045 * np.sin(np.clip(s, 0, 1) * math.pi)
    blend(img, (0.36, 0.17, 0.14), m * smoothstep(mw + aa, mw - aa, d))
    d, _ = seg_dist(X, Z, S["lip_low"])
    blend(img, (0.82, 0.58, 0.50), 0.45 * m * smoothstep(0.0009, 0.0, d))
    blend(img, (0.92, 0.66, 0.58), 0.25 * m * g2(X, Z - (-0.362 * H - 0.0035), 0.012, 0.0025))
    # chin / jaw contour hints (very light)
    blend(img, (0.86, 0.62, 0.52), 0.25 * m * g2(X, t + 0.43, 0.008, 0.008))
    # ear patch (corner of atlas): skin with inner shading
    eu = (U - 0.94) / 0.054; ev = (Vv - 0.06) / 0.054
    er = np.hypot(eu, ev)
    blend(img, (0.82, 0.55, 0.46), 0.6 * smoothstep(0.75, 0.2, er) * (U > 0.88) * (Vv < 0.12))
    save_png(img, path)
    return img
