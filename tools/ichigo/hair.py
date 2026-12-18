"""Ichigo's hair: scalp cap + ~230 tapered, flattened spike clumps.

Layout follows the references: spikes radiate from a whorl at the top-back,
the top/sides flare outward (wide spiky silhouette), the back falls to the
nape, sideburn spikes sweep down over the ears, and hand-placed bangs hang
over the forehead with one spike between the brows. Every spike path is kept
outside the analytic head surface (no clipping).
"""
import math
import numpy as np
from . import head as Hd
from .common import smoothstep, save_png, noise2

RNG = np.random.default_rng(7)


# ---------------------------------------------------------------- head lookup
class HeadField:
    """Radial distance of the head surface by (angle, t) for collision push-out."""

    def __init__(self):
        self.t = np.linspace(-0.5, 0.5, 241)
        phi = np.linspace(-math.pi, math.pi, 721)
        PH, T = np.meshgrid(phi, self.t)
        X, Yf, Z = Hd.surface(PH, T)
        W, F, B, nf, nb, m, D = Hd.prof(T)
        ang = np.arctan2(X, Yf - m)
        rad = np.hypot(X, Yf - m)
        self.ang = ang; self.rad = rad

    def radius(self, ang, t):
        j = np.clip(np.searchsorted(self.t, t), 1, len(self.t) - 1)
        out = []
        for a, jj in zip(np.atleast_1d(ang), np.atleast_1d(j)):
            row_a = self.ang[jj]; row_r = self.rad[jj]
            o = np.argsort(row_a)
            out.append(np.interp(a, row_a[o], row_r[o], period=2 * math.pi))
        return np.array(out)

    def push_out(self, P, margin):
        """P: (n,3) local (X, Yf, Z). Push points outside head + margin."""
        P = P.copy()
        t = np.clip(P[:, 2] / Hd.H, -0.5, 0.5)
        W, F, B, nf, nb, m, D = Hd.prof(t)
        dx = P[:, 0]; dy = P[:, 1] - m
        ang = np.arctan2(dx, dy); r = np.hypot(dx, dy)
        rs = self.radius(ang, t)
        # above the crown the slice radius shrinks to 0: treat via 3D distance to top
        need = (r < rs + margin) & (P[:, 2] < 0.5 * Hd.H + margin)
        scale = np.where(need, (rs + margin) / np.maximum(r, 1e-6), 1.0)
        P[:, 0] = dx * scale; P[:, 1] = m + dy * scale
        return P


def local_to_world(P):
    return np.stack([P[:, 0], Hd.YC - P[:, 1], Hd.ZC + P[:, 2]], -1)


def hairline(phi):
    a = np.abs(phi)
    return np.interp(a, np.radians([0, 25, 45, 62, 78, 95, 115, 140, 165, 180]),
                     [0.215, 0.205, 0.17, 0.10, 0.03, 0.0, -0.10, -0.22, -0.29, -0.31])


def surf_normal_local(phi, t, eps=1e-3):
    p0 = np.stack(Hd.surface(phi, t), -1)
    pa = np.stack(Hd.surface(phi + eps, t), -1); pt = np.stack(Hd.surface(phi, t + eps), -1)
    n = np.cross(pt - p0, pa - p0)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    if n.ndim == 1:
        if n[1] * np.cos(phi) + n[0] * np.sin(phi) < 0 and t < 0.45:
            n = -n
    return p0, n


# ---------------------------------------------------------------- spike mesh
def spike_geometry(path, width, thick, side_dir, nseg_sec=6, root_flat=1.0):
    """Tapered, flattened tube along `path` (k,3). Returns verts, faces, uvs(per-loop)."""
    k = len(path)
    T = np.gradient(path, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    verts, faces, uvs = [], [], []
    s = np.linspace(0, 1, k)
    # width profile: full at root, slight belly, sharp tip
    prof = (1 - s) ** 0.85 * (1 + 0.25 * np.sin(math.pi * s * 0.9))
    sec_a = np.linspace(0, 2 * math.pi, nseg_sec, endpoint=False)
    for i in range(k - 1):
        b = side_dir - T[i] * side_dir.dot(T[i]); b /= np.linalg.norm(b) + 1e-12
        n = np.cross(T[i], b)
        for a in sec_a:
            # lens/diamond section with a ridge on the outer side
            ca, sa = math.cos(a), math.sin(a)
            r_w = width * prof[i] * ca
            r_t = thick * prof[i] * (sa * (1.25 if sa > 0 else 0.7))
            verts.append(path[i] + b * r_w + n * r_t)
    tip = len(verts); verts.append(path[-1])
    ns = nseg_sec
    for i in range(k - 2):
        for j in range(ns):
            j2 = (j + 1) % ns
            faces.append((i * ns + j, i * ns + j2, (i + 1) * ns + j2, (i + 1) * ns + j))
            u1, u2 = j / ns, (j + 1) / ns
            v1, v2 = 0.15 + 0.85 * s[i], 0.15 + 0.85 * s[i + 1]
            uvs += [(u1, v1), (u2, v1), (u2, v2), (u1, v2)]
    i = k - 2
    for j in range(ns):
        j2 = (j + 1) % ns
        faces.append((i * ns + j, i * ns + j2, tip))
        uvs += [(j / ns, 0.15 + 0.85 * s[i]), ((j + 1) / ns, 0.15 + 0.85 * s[i]), ((j + 0.5) / ns, 1.0)]
    # cap the root
    faces.append(tuple(range(ns - 1, -1, -1)))
    uvs += [(0.5 + 0.4 * math.cos(a), 0.07 + 0.06 * math.sin(a)) for a in sec_a[::-1]]
    return np.array(verts), faces, uvs


def bezier(p0, p1, p2, p3, k=10):
    t = np.linspace(0, 1, k)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3


# ---------------------------------------------------------------- layout
WHORL = (math.pi, 0.40)     # back-top


def flow_dir(phi, t, n):
    """Tangent direction flowing away from the whorl."""
    p, _ = surf_normal_local(np.array(phi), np.array(t))
    w, _ = surf_normal_local(np.array(WHORL[0]), np.array(WHORL[1]))
    f = p - w
    f = f - n * f.dot(n)
    nf = np.linalg.norm(f)
    return f / nf if nf > 1e-6 else np.array([0, 1.0, 0])


def make_spikes():
    """Return list of spike specs: dict(path(k,3 local), width, thick, side)."""
    hf = HeadField()
    specs = []

    def add(path, width, thick, side, margin=0.010):
        pushed = hf.push_out(path, margin)
        pushed[0] = path[0]               # root stays embedded in the cap
        path = pushed
        specs.append(dict(path=path, width=width, thick=thick, side=side))

    # --- main radial layers (grid with jitter over the cap) ---
    rows = [  # (s along cap 0=hairline..1=crown, count, length, outward, flow, gravity, width)
        (0.97, 5, 0.115, 0.55, 0.75, -0.45, 0.036),
        (0.84, 9, 0.130, 0.60, 0.85, -0.25, 0.037),
        (0.68, 13, 0.130, 0.70, 0.85, 0.05, 0.035),
        (0.52, 15, 0.125, 0.70, 0.85, 0.35, 0.034),
        (0.36, 17, 0.115, 0.58, 0.80, 0.60, 0.032),
        (0.20, 17, 0.100, 0.42, 0.70, 0.85, 0.029),
        (0.06, 16, 0.085, 0.28, 0.55, 1.00, 0.025),
    ]
    for si, (s, cnt, L, wo, wf, wg, wd) in enumerate(rows):
        for k in range(cnt):
            phi = -math.pi + (k + 0.5 + 0.35 * RNG.standard_normal() * 0.5 + 0.5 * (si % 2)) * 2 * math.pi / cnt
            phi = (phi + math.pi) % (2 * math.pi) - math.pi
            if abs(phi) < math.radians(52) and s < 0.9:
                continue                      # front: bangs are placed by hand
            th = hairline(np.array(phi))
            t = float(th + (s + 0.04 * RNG.standard_normal()) * (0.5 - th))
            t = min(t, 0.47)
            p0, n = surf_normal_local(np.array(phi), np.array(t))
            f = flow_dir(phi, t, n)
            g = np.array([0, 0, -1.0])
            # sides above the ears: more outward flare (Ichigo's wide silhouette)
            side_boost = 0.35 * math.exp(-((abs(phi) - math.radians(85)) / 0.45) ** 2) * (t > -0.05)
            d = (wo + side_boost) * n + wf * f + wg * g
            d /= np.linalg.norm(d)
            LL = L * (0.70 + 0.65 * RNG.random()) * (1 + 0.25 * side_boost)
            if abs(phi) < math.radians(105) and s < 0.4:
                LL *= 0.62                      # keep the face/ears framed, not mopped
            bend = g * LL * (0.18 + 0.25 * wg) + f * LL * 0.15
            p0i = p0 - n * 0.004
            path = bezier(p0i, p0i + d * LL * 0.35, p0i + d * LL * 0.72 + bend * 0.4, p0i + d * LL + bend, 10)
            side = np.cross(d, n); side /= np.linalg.norm(side) + 1e-9
            add(path, wd * (0.85 + 0.3 * RNG.random()), wd * 0.42, side)

    # --- sideburns over / in front of the ears ---
    for sgn in (1, -1):
        for (phi_d, t0, L, ang, w) in [(74, 0.02, 0.105, 0.15, 0.020), (82, 0.04, 0.115, 0.25, 0.022),
                                       (92, 0.05, 0.110, 0.45, 0.022), (102, 0.03, 0.10, 0.65, 0.021),
                                       (70, 0.08, 0.095, 0.05, 0.018)]:
            phi = sgn * math.radians(phi_d)
            p0, n = surf_normal_local(np.array(phi), np.array(t0))
            down = np.array([0, 0, -1.0]); back = np.array([0, -1.0, 0])   # -Yf = toward back
            d = down * 1.0 + back * ang + n * 0.35
            d /= np.linalg.norm(d)
            path = bezier(p0 - n * 0.004, p0 + d * L * 0.3 + n * 0.012, p0 + d * L * 0.7 + n * 0.018, p0 + d * L + n * 0.022, 10)
            side = np.cross(d, n); side /= np.linalg.norm(side)
            add(path, w, w * 0.4, side, margin=0.008)

    # --- bangs: hand placed (local coords: X side, Yf forward, Z up) ---
    ze = Hd.EYE_T * Hd.H
    bangs = [  # root phi(deg), root t, tip X, tip Z, forward offset, width
        (0, 0.40, 0.002, ze + 0.002, 0.020, 0.040),     # long spike between the brows
        (15, 0.39, 0.030, ze + 0.024, 0.018, 0.040),
        (-15, 0.39, -0.026, ze + 0.030, 0.018, 0.038),
        (31, 0.36, 0.060, ze + 0.040, 0.015, 0.040),
        (-31, 0.36, -0.062, ze + 0.034, 0.015, 0.040),
        (46, 0.31, 0.090, ze + 0.004, 0.012, 0.036),
        (-46, 0.31, -0.092, ze - 0.002, 0.012, 0.036),
        (8, 0.45, 0.046, ze + 0.062, 0.028, 0.036),     # upper layer, shorter
        (-9, 0.45, -0.044, ze + 0.068, 0.028, 0.036),
        (24, 0.44, 0.080, ze + 0.070, 0.024, 0.034),
        (-24, 0.44, -0.082, ze + 0.064, 0.024, 0.034),
        (58, 0.24, 0.104, ze - 0.016, 0.010, 0.030),    # temple spikes
        (-58, 0.24, -0.104, ze - 0.020, 0.010, 0.030),
    ]
    for (pd, t0, tx, tz, fo, w) in bangs:
        phi = math.radians(pd)
        p0, n = surf_normal_local(np.array(phi), np.array(t0))
        # forehead surface point under the tip
        tt = tz / Hd.H
        tip_base, tn = surf_normal_local(np.array(math.asin(np.clip(tx / 0.11, -1, 1))), np.array(tt))
        tip = np.array([tx, tip_base[1] + fo, tz])
        up = p0 + n * 0.03 + np.array([0, 0.02, 0.01])            # lift forward/up from the root
        mid = (up + tip) / 2 + np.array([0, fo * 0.9 + 0.012, 0.012])
        path = bezier(p0 - n * 0.004, up, mid, tip, 11)
        d = tip - p0; d /= np.linalg.norm(d)
        side = np.cross(d, np.array([0, 1.0, 0])); side /= np.linalg.norm(side) + 1e-9
        add(path, w, w * 0.36, side, margin=0.008)
    return specs


def build_cap(mat, nu=96, ns=24):
    """Scalp cap following the hairline, offset 6 mm off the head."""
    from .common import bpy_mesh
    phi = np.linspace(-math.pi, math.pi, nu, endpoint=False)
    s = np.linspace(0, 1, ns)
    PH, S = np.meshgrid(phi, s)
    T = hairline(PH) - 0.015 + S * (0.5 - hairline(PH) + 0.015)
    T = np.minimum(T, 0.499)
    P, N = surf_normal_local(PH, T)
    # orient normals outward (relative to head axis)
    W, F, B, nf, nb, m, D = Hd.prof(T)
    radial = np.stack([P[..., 0], P[..., 1] - m, P[..., 2] * 0.3], -1)
    flip = np.sum(N * radial, -1) < 0
    N[flip] *= -1
    P = P + N * 0.006
    Pw = local_to_world(P.reshape(-1, 3))
    F_ = []
    uv = []
    for j in range(ns - 1):
        for i in range(nu):
            i2 = (i + 1) % nu
            F_.append((j * nu + i, j * nu + i2, (j + 1) * nu + i2, (j + 1) * nu + i))
            uv += [(i / nu, 0.01 + 0.1 * s[j]), ((i + 1) / nu, 0.01 + 0.1 * s[j]), ((i + 1) / nu, 0.01 + 0.1 * s[j + 1]), (i / nu, 0.01 + 0.1 * s[j + 1])]
    top = len(Pw); Pw = np.vstack([Pw, local_to_world(np.array([[0, Hd.prof(np.array(0.5))[5], 0.5 * Hd.H + 0.006]]))])
    j = ns - 1
    for i in range(nu):
        F_.append((j * nu + i, j * nu + (i + 1) % nu, top)); uv += [(i / nu, 0.11), ((i + 1) / nu, 0.11), (i / nu, 0.11)]
    ob = bpy_mesh("ichigo_hair_cap", Pw, F_, uv, mat)
    _fix_normals(ob)
    return ob


def _fix_normals(ob):
    import bmesh
    bm = bmesh.new(); bm.from_mesh(ob.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(ob.data); bm.free()


def build_hair(mat):
    from .common import bpy_mesh
    specs = make_spikes()
    V, F, UV = [], [], []
    for sp in specs:
        path = sp["path"]
        v, f, uv = spike_geometry(local_to_world(path), sp["width"], sp["thick"],
                                  np.array([sp["side"][0], -sp["side"][1], sp["side"][2]]))
        off = len(V)
        V.extend(v); F.extend([tuple(i + off for i in ff) for ff in f]); UV.extend(uv)
    ob = bpy_mesh("ichigo_hair", V, F, UV, mat)
    _fix_normals(ob)
    cap = build_cap(mat)
    return ob, cap, len(specs)


def paint_hair(path, size=1024, ult=False):
    v, u = np.mgrid[0:size, 0:size]
    U = (u + 0.5) / size; Vv = 1 - (v + 0.5) / size
    s = np.clip((Vv - 0.15) / 0.85, 0, 1)            # 0 root .. 1 tip
    root = np.array([0.66, 0.25, 0.07]); mid = np.array([0.95, 0.50, 0.17]); tip = np.array([1.0, 0.70, 0.36])
    if ult:
        root, mid, tip = root * 0.9, mid * 0.97, tip
    col = np.where((s < 0.35)[..., None], root + (mid - root) * smoothstep(0.0, 0.35, s)[..., None],
                   mid + (tip - mid) * smoothstep(0.45, 1.0, s)[..., None])
    # strand lines running along the spike
    n = noise2(size, size, 6, seed=11, octaves=2)
    strands = 0.5 + 0.5 * np.sin(U * 2 * math.pi * 5 + n * 2)
    col *= (0.94 + 0.06 * strands)[..., None]
    # anime shine band (jagged)
    band = np.exp(-((s - 0.40 - 0.02 * np.sin(U * 2 * math.pi * 2)) / 0.05) ** 2) * (0.5 + 0.5 * np.cos(2 * math.pi * (U - 0.25)))
    col = col + (np.array([1.0, 0.82, 0.55]) - col) * (0.35 * band)[..., None]
    # cap / root area
    capm = Vv < 0.15
    col[capm] = root * 0.85
    save_png(col, path)
