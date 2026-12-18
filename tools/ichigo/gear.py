"""Tensa Zangetsu (black katana, manji guard, black/red diamond grip, broken
chain) and the Hollow mask (Visored mask: white, red stripes on the left side,
teeth, eye holes), with their textures.

Sword is rigid on weapon_hand_R and placed in the same bone frame as the
original katana (axis = bone +Y, grip centred on the bone origin; measured by
00b_measure_katana.py). The mask is an offset shell of the analytic head and
shares the head UV layout, so its texture lines up with the face exactly.
"""
import json, math, os
import numpy as np
from .common import joints, smoothstep, save_png, noise2, blend, catmull, curve_dist, bpy_mesh, WORK
from . import head as Hd

GUARD = 0.235       # along the blade axis from the bone origin (reference guard ~0.24)
BLADE = 1.50        # reference tip ~1.78
GRIP = 0.40


def _frame():
    J = joints()
    M = np.array(J["weapon_hand_R"]["matrix"])
    kf = json.load(open(os.path.join(WORK, "katana_frame.json")))
    ax = np.array(kf["axis"]); e2 = np.array(kf["axis2"])
    e2 = e2 - ax * e2.dot(ax); e2 /= np.linalg.norm(e2)
    e3 = np.cross(ax, e2)
    # axis passes ~2.5cm from the origin in the reference: keep that offset
    c = np.array(kf["center"]); off = c - ax * c.dot(ax)
    return M, ax, e2, e3, off


def _to_world(M, L):
    return (M @ np.c_[L, np.ones(len(L))].T).T[:, :3]


def _tube(path, rfun, n=12, side=None, sec=None):
    from .body import loft, frames_along
    T, S, F = frames_along(path, side if side is not None else np.array([0, 0, 1.0]))
    secs = []
    for k in range(len(path)):
        th = np.linspace(-math.pi, math.pi, n, endpoint=False)
        if sec is not None:
            secs.append(sec(k, th))
        else:
            r = rfun(k)
            secs.append((r * np.sin(th), r * np.cos(th)))
    return loft(path, secs, side=S, front=F)


def build_sword(mat):
    M, ax, e2, e3, off = _frame()
    parts = []

    def P(a, b=0.0, c=0.0):
        return off + ax * a + e2 * b + e3 * c

    # ---- blade: diamond section, edge toward +e2, gentle curve, angled kissaki
    K = 40
    s = np.linspace(0, 1, K)
    sori = 0.022
    centre = np.array([P(GUARD + 0.035 + BLADE * t, -sori * t * t) for t in s])  # sori: tip bends to the back
    def bsec(k, th):
        t = s[k]
        w = 0.046 * (1 - 0.18 * t)
        if t > 0.92:
            w *= max(0.02, 1 - (t - 0.92) / 0.08) ** 0.8
        thick = 0.0085 * (1 - 0.3 * t) * (1 if t < 0.96 else max(0.2, 1 - (t - 0.96) / 0.04))
        # 6-point section: back(mune) ridge, shinogi lines, edge
        prof = np.array([[-0.50, 0.0], [-0.42, 0.55], [0.15, 1.0], [0.50, 0.0], [0.15, -1.0], [-0.42, -0.55]])
        return prof[:, 0] * w, prof[:, 1] * thick
    from .body import loft
    T = np.gradient(centre, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    S = np.tile(e2, (K, 1)); Fv = np.tile(e3, (K, 1))
    secs = [bsec(k, None) for k in range(K)]
    v, f, uv = loft(centre, secs, side=S, front=Fv)
    parts.append((v, f, [(x * 0.46, y) for quad in uv for (x, y) in quad]))
    # ---- habaki (collar)
    hp = np.array([P(GUARD + 0.0), P(GUARD + 0.035)])
    v, f, uv = _tube(hp, None, 8, e3, sec=lambda k, th: (0.026 * np.sign(np.sin(th)) * np.abs(np.sin(th)) ** 0.6, 0.012 * np.cos(th)))
    parts.append((v, f, [(0.85 + 0.1 * x, 0.1 + 0.1 * y) for quad in uv for (x, y) in quad]))
    # ---- manji tsuba: extruded 2D polygon in the (e2, e3) plane
    a, b = 0.022, 0.072          # inner square half size, arm reach
    wdt, L = 0.018, 0.042        # arm width, length of the bent hook
    def manji_arm(rot):
        pts = np.array([[wdt / 2, a], [wdt / 2, b], [-wdt / 2 - L, b], [-wdt / 2 - L, b - wdt],
                        [-wdt / 2, b - wdt], [-wdt / 2, a]])
        c, sn = math.cos(rot), math.sin(rot)
        return pts @ np.array([[c, sn], [-sn, c]])
    for k in range(4):
        poly = manji_arm(k * math.pi / 2)
        parts.append(_extrude(poly, P, GUARD - 0.006, GUARD + 0.006))
    parts.append(_extrude(np.array([[-a, -a], [a, -a], [a, a], [-a, a]]), P, GUARD - 0.006, GUARD + 0.006))
    # ---- grip: oval section, wrap texture region
    gp = np.array([P(GUARD - 0.008 - GRIP * t) for t in np.linspace(0, 1, 16)])
    v, f, uv = _tube(gp, None, 14, e3, sec=lambda k, th: (0.0175 * np.sin(th) * (1 + 0.04 * math.sin(k * 0.8)), 0.0145 * np.cos(th)))
    parts.append((v, f, [(0.5 + 0.25 * x, y) for quad in uv for (x, y) in quad]))
    # ---- kashira (pommel cap)
    pp = np.array([P(GUARD - GRIP - 0.008), P(GUARD - GRIP - 0.03), P(GUARD - GRIP - 0.036)])
    v, f, uv = _tube(pp, None, 12, e3, sec=lambda k, th: ((0.019, 0.017, 0.006)[k] * np.sin(th), (0.016, 0.014, 0.005)[k] * np.cos(th)))
    parts.append((v, f, [(0.85 + 0.1 * x, 0.3 + 0.1 * y) for quad in uv for (x, y) in quad]))
    # ---- broken chain: 6 links hanging from the pommel, alternating planes
    base = GUARD - GRIP - 0.04
    for i in range(6):
        cen = P(base - 0.026 * i - 0.012, 0.004 * i * i * 0.3, 0.0)
        rot = (e2 if i % 2 == 0 else e3)
        parts.append(_torus(cen, ax, rot, 0.014, 0.0035))
    V, F, U = [], [], []
    for (v, f, uv) in parts:
        o = len(V); V.extend(v); F.extend([tuple(i + o for i in ff) for ff in f]); U.extend(uv)
    Vw = _to_world(M, np.array(V))
    ob = bpy_mesh("ichigo_sword", Vw, F, U, mat)
    import bmesh
    bm = bmesh.new(); bm.from_mesh(ob.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(ob.data); bm.free()
    from .body import rigid
    rigid(ob, "weapon_hand_R")
    return [ob]


def _extrude(poly, P, a0, a1):
    n = len(poly)
    V = [P(a0, x, y) for x, y in poly] + [P(a1, x, y) for x, y in poly]
    F = [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
    for i in range(n):
        j = (i + 1) % n
        F.append((i, j, n + j, n + i))
    uv = [[(0.9, 0.6)] * len(f) for f in F]
    return np.array(V), F, [p for q in uv for p in q]


def _torus(c, axis, rot_axis, R, r, nu=12, nv=6):
    a = axis / np.linalg.norm(axis)
    b = rot_axis - a * rot_axis.dot(a); b /= np.linalg.norm(b)
    n = np.cross(a, b)
    V = []
    for i in range(nu):
        u = 2 * math.pi * i / nu
        ring_c = c + (a * math.cos(u) * 1.5 + b * math.sin(u)) * R
        rd = (a * math.cos(u) * 1.5 + b * math.sin(u)); rd /= np.linalg.norm(rd)
        for j in range(nv):
            v = 2 * math.pi * j / nv
            V.append(ring_c + (rd * math.cos(v) + n * math.sin(v)) * r)
    F = []
    for i in range(nu):
        for j in range(nv):
            i2, j2 = (i + 1) % nu, (j + 1) % nv
            F.append((i * nv + j, i2 * nv + j, i2 * nv + j2, i * nv + j2))
    return np.array(V), F, [(0.9, 0.6)] * (4 * len(F))


def paint_sword(path, size=1024):
    v, u = np.mgrid[0:size, 0:size]
    U = (u + 0.5) / size; Vv = 1 - (v + 0.5) / size
    img = np.zeros((size, size, 3))
    # blade region u<0.46 : black steel, faint dark-grey shinogi line and edge glint
    bl = U < 0.47
    uu = U / 0.46
    steel = np.array([0.055, 0.055, 0.065]) * (0.9 + 0.2 * noise2(size, size, 30, seed=31))[..., None]
    img[bl] = steel[bl]
    edge = np.exp(-((uu - 0.5) / 0.05) ** 2)            # section index 3 (edge) sits at u=0.5 of the loft
    blend(img, np.array([0.30, 0.30, 0.34]), 0.65 * edge * bl)
    blend(img, np.array([0.45, 0.05, 0.10]), 0.25 * np.exp(-((uu - 0.5) / 0.12) ** 2) * bl * Vv)
    ridge = np.exp(-((uu - 0.33) / 0.02) ** 2) + np.exp(-((uu - 0.67) / 0.02) ** 2)
    blend(img, np.array([0.16, 0.16, 0.19]), 0.5 * ridge * bl)
    # grip region 0.5..0.75 : black silk wrap with red diamonds (as reference photo)
    gr = (U >= 0.5) & (U < 0.75)
    gu = (U - 0.5) / 0.25; gv = Vv
    k = 9.0
    a = np.abs(((gv * k) % 1.0) - 0.5) * 2; b = np.abs(((gu * 2) % 1.0) - 0.5) * 2
    diamond = (a + b) < 0.62
    col = np.where(diamond[..., None], np.array([0.62, 0.06, 0.07]), np.array([0.04, 0.04, 0.045]))
    weave_ = 0.85 + 0.15 * np.sin((gu + gv) * 160) * np.sin((gu - gv) * 160)
    img[gr] = (col * weave_[..., None])[gr]
    # fittings u>=0.75: dark gunmetal
    ft = U >= 0.75
    img[ft] = (np.array([0.09, 0.09, 0.10]) * (0.85 + 0.3 * noise2(size, size, 20, seed=33))[..., None])[ft]
    save_png(img, path)


# ======================================================================= mask
MASK_PHI = math.radians(98)


def mask_offset(phi, t):
    """Outward offset (m): thicker at brow/cheeks, jaw extends past the chin."""
    return 0.0065 + 0.004 * np.exp(-((t - 0.02) / 0.06) ** 2) + 0.003 * smoothstep(-0.3, -0.5, t)


def _normals(phi, t, eps=1e-3):
    p0 = np.stack(Hd.base_point(phi, t), -1)
    pa = np.stack(Hd.base_point(phi + eps, t), -1); pt = np.stack(Hd.base_point(phi, t + eps), -1)
    n = np.cross(pa - p0, pt - p0)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    # outward = away from head axis
    W, F, B, nf, nb, m, D = Hd.prof(t)
    rad = np.stack([p0[..., 0], p0[..., 1] - m, np.zeros_like(t)], -1)
    flip = (np.sum(n * rad, -1) < 0)
    n[flip] *= -1
    return n


def build_mask(mat, nu=70, nv=64):
    phi = np.linspace(-MASK_PHI, MASK_PHI, nu)
    t = np.linspace(-0.53, 0.40, nv)
    PH, T = np.meshgrid(phi, t)
    Tc = np.clip(T, -0.5, 0.5)
    X, Yf, Z = Hd.surface(PH, Tc)
    n = _normals(PH, np.clip(Tc, -0.497, 0.497))
    off = mask_offset(PH, T)
    # below the chin: extend the jaw down/forward into a point
    ext = np.clip(-0.5 - T, 0, None) / 0.03
    P = np.stack([X, Yf, Z], -1) + n * off[..., None]
    P[..., 2] -= ext * 0.012
    P[..., 0] *= (1 - 0.6 * ext)
    P[..., 1] += ext * 0.004
    # brow ridge / snout bulge for a sculpted mask look
    bump = 0.004 * np.exp(-((T - 0.04) / 0.05) ** 2) * np.exp(-(PH / 0.9) ** 2) \
        + 0.003 * np.exp(-((T + 0.40) / 0.06) ** 2) * np.exp(-(PH / 0.7) ** 2)
    P += n * bump[..., None]
    Pw = Hd.to_world(P[..., 0], P[..., 1], P[..., 2]).reshape(-1, 3)
    F = []; UV = []
    U = Hd.phi_to_u(phi); Vt = Hd.t_to_v(np.clip(t, -0.5, 0.5))
    Vt = np.where(t < -0.5, (t + 0.53) / 0.03 * 0.0 + 0.0, Vt)
    for j in range(nv - 1):
        for i in range(nu - 1):
            F.append((j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i))
            UV += [(U[i], Vt[j]), (U[i + 1], Vt[j]), (U[i + 1], Vt[j + 1]), (U[i], Vt[j + 1])]
    ob = bpy_mesh("ichigo_mask", Pw, F, UV, mat)
    import bmesh
    bm = bmesh.new(); bm.from_mesh(ob.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(ob.data); bm.free()
    from .body import rigid
    rigid(ob, "head")
    return [ob]


def paint_mask(path, size=2048):
    """Mask texture on the head UV layout. Alpha cuts the outline and the eyes."""
    v, u = np.mgrid[0:size, 0:size]
    U = (u + 0.5) / size; Vv = 1 - (v + 0.5) / size
    phi = Hd.u_to_phi(U); t = Hd.v_to_t(Vv)
    X, Yf, Z = Hd.base_point(phi, t)
    ax = np.abs(X)
    H = Hd.H; ze = Hd.EYE_T * H
    img = np.ones((size, size, 3)) * np.array([0.93, 0.91, 0.86])
    img *= (0.97 + 0.05 * noise2(size, size, 90, seed=41))[..., None]
    # outline of the mask: jagged top edge under the hair, sides to the ears
    top = 0.36 - 0.05 * np.abs(np.sin(phi * 7)) ** 2
    side = (np.abs(phi) < MASK_PHI - 0.05 - 0.12 * smoothstep(-0.2, -0.45, t))
    alpha = (t < top).astype(float) * side
    # eye holes: angular, slanted up-out (sinister)
    eye_poly = np.array([[0.016, ze - 0.004], [0.030, ze + 0.009], [0.055, ze + 0.013], [0.077, ze + 0.010],
                         [0.083, ze + 0.002], [0.070, ze - 0.008], [0.045, ze - 0.011], [0.024, ze - 0.010]])
    from .common import poly_sdf
    m = np.cos(phi) > 0.2
    d = np.full(U.shape, 1.0)
    sel = m & (ax < 0.1) & (np.abs(Z - ze) < 0.03)
    d[sel] = poly_sdf(ax[sel], Z[sel], eye_poly)
    alpha *= smoothstep(-0.0006, 0.0006, d)
    blend(img, np.array([0.08, 0.06, 0.06]), smoothstep(0.003, 0.0, d) * (d > 0))   # dark rim around holes
    # red half (character's left = +X): stripes radiating up/back from the eye
    redc = np.array([0.55, 0.06, 0.09])
    left = X > 0.004
    redzone = left & (t > -0.38)
    stripes = np.zeros_like(U)
    for k in range(6):
        ang = math.radians(20 + k * 13)
        # stripe lines from near the nose bridge, sweeping up/out over the brow
        x0, z0 = 0.012 + 0.006 * k, ze + 0.02
        dx, dz = math.cos(ang), math.sin(ang)
        dist = np.abs((X - x0) * dz - (Z - z0) * dx)
        along = (X - x0) * dx + (Z - z0) * dz
        stripes = np.maximum(stripes, smoothstep(0.0055, 0.0040, dist) * (along > 0) * (along < 0.12))
    # main red field covers the upper-left quadrant; stripes are white gaps in it
    field = redzone & (Z > ze - 0.035 - 0.25 * (X - 0.03))
    blend(img, redc, field * (1 - stripes))
    # vertical red stripe down the nose ridge
    blend(img, redc, (np.abs(X - 0.002) < 0.004) * (t > -0.24) * (t < 0.36) * m)
    # teeth: two rows along the mouth line, cheek to cheek
    zm = -0.362 * H
    teeth_w = 0.011
    tx = X / teeth_w
    tooth_phase = np.abs((tx % 1.0) - 0.5) * 2
    width = np.clip(1 - ax / 0.085, 0, 1)
    upper = (Z > zm) & (Z < zm + 0.022 * width * (0.4 + 0.6 * (1 - tooth_phase)))
    lower = (Z < zm) & (Z > zm - 0.020 * width * (0.4 + 0.6 * (1 - tooth_phase)))
    teethmask = (upper | lower) & (np.cos(phi) > 0.3) & (ax < 0.085)
    gap = smoothstep(0.08, 0.0, tooth_phase)
    blend(img, np.array([0.12, 0.08, 0.08]), teethmask * gap)
    blend(img, np.array([0.10, 0.06, 0.06]), (np.abs(Z - zm) < 0.0012) * (ax < 0.085) * (np.cos(phi) > 0.3))
    # tooth outline at the row edges
    edgeu = np.abs(Z - (zm + 0.022 * width * (0.4 + 0.6 * (1 - tooth_phase)))) < 0.0008
    edgel = np.abs(Z - (zm - 0.020 * width * (0.4 + 0.6 * (1 - tooth_phase)))) < 0.0008
    blend(img, np.array([0.25, 0.2, 0.2]), (edgeu | edgel) * (ax < 0.085) * (np.cos(phi) > 0.3))
    # soft grey shading toward the edges
    blend(img, np.array([0.6, 0.58, 0.56]), 0.35 * smoothstep(0.5, 1.4, np.abs(phi)))
    save_png(img, path, alpha)
