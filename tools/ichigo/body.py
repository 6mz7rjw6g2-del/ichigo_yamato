"""Body + Bankai outfit (Tensa Zangetsu shihakusho), built around the A-posed
Yamato rig: neck/chest skin, long black coat with V-neck, split front and
tattered hem (alpha-test), red lining shell, flared sleeves with white inner
cuffs, pleated hakama, white obi with front bow, hands on the real finger
bones, tabi + waraji sandals. Every vertex gets bone weights here.
"""
import math
import numpy as np
from .common import joints, smoothstep, bpy_mesh

J = None


def jp(n):
    return np.array(J[n]["head"], float)


def _load():
    global J
    if J is None:
        J = joints()


# ------------------------------------------------------------------ lofting
def superellipse(N, a, df, db, n=2.2, start=-math.pi):
    th = start + np.arange(N) * 2 * math.pi / N        # th=0 front (-Y), +pi/2 = +X
    s, c = np.sin(th), np.cos(th)
    x = a * np.sign(s) * np.abs(s) ** (2 / n)
    d = np.where(c >= 0, df, db)
    y = d * np.sign(c) * np.abs(c) ** (2 / n)
    return th, x, y


def loft(centers, sections, side=None, front=None, u0=0.0, close_u=True):
    """centers (K,3); sections: list of (x_side, y_front) arrays length N.
    side/front: (K,3) unit vectors (default world +X / -Y)."""
    K = len(centers); N = len(sections[0][0])
    if side is None:
        side = np.tile([1.0, 0, 0], (K, 1))
    if front is None:
        front = np.tile([0, -1.0, 0], (K, 1))
    P = np.zeros((K, N, 3))
    for k in range(K):
        x, y = sections[k]
        P[k] = centers[k] + x[:, None] * side[k] + y[:, None] * front[k]
    F = []; UV = []
    cols = N if close_u else N - 1
    for k in range(K - 1):
        for i in range(cols):
            i2 = (i + 1) % N
            F.append((k * N + i, (k + 1) * N + i, (k + 1) * N + i2, k * N + i2))
            ua, ub = i / N, (i + 1) / N
            va, vb = k / (K - 1), (k + 1) / (K - 1)
            UV.append([(ua, va), (ua, vb), (ub, vb), (ub, va)])
    return P.reshape(-1, 3), F, UV


def frames_along(path, up_hint):
    T = np.gradient(path, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    S = np.cross(T, up_hint); S /= np.linalg.norm(S, axis=1, keepdims=True) + 1e-12
    Fv = np.cross(S, T)
    return T, S, Fv


def resample(points, K):
    P = np.asarray(points, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.linspace(0, L[-1], K)
    return np.stack([np.interp(t, L, P[:, i]) for i in range(3)], -1), t / L[-1]


# ------------------------------------------------------------------ weights
def chain_weights(P, joints_xyz, bones, blend=0.03):
    """Partition-of-unity weights along a polyline of joints (bone i owns
    segment i). P (n,3) -> (n, len(bones))."""
    Jx = np.asarray(joints_xyz, float)
    seglen = np.linalg.norm(np.diff(Jx, axis=0), axis=1)
    L = np.r_[0, np.cumsum(seglen)]
    best = np.full(len(P), 1e9); par = np.zeros(len(P))
    for i in range(len(Jx) - 1):
        a, b = Jx[i], Jx[i + 1]; d = b - a
        h = np.clip(((P - a) @ d) / (d @ d), -0.6 if i == 0 else 0, 1.6 if i == len(Jx) - 2 else 1)
        dist = np.linalg.norm(P - (a + h[:, None] * d), axis=1)
        m = dist < best
        best[m] = dist[m]; par[m] = L[i] + h[m] * seglen[i]
    W = np.zeros((len(P), len(bones)))
    for i in range(len(bones)):
        lo = -1e9 if i == 0 else L[i]
        hi = 1e9 if i == len(bones) - 1 else L[i + 1]
        W[:, i] = smoothstep(lo - blend, lo + blend, par) * (1 - smoothstep(hi - blend, hi + blend, par))
    W /= W.sum(1, keepdims=True) + 1e-12
    return W


class Skin:
    """Collects per-vertex weights as dict lists, then writes vertex groups."""

    def __init__(self, n):
        self.w = [dict() for _ in range(n)]

    def add(self, names, W, mask=None, scale=None):
        n = len(self.w)
        for j, nm in enumerate(names):
            col = W[:, j] if W.ndim == 2 else W
            if scale is not None:
                col = col * scale
            for i in np.nonzero(col > 1e-4)[0] if mask is None else np.nonzero((col > 1e-4) & mask)[0]:
                self.w[i][nm] = self.w[i].get(nm, 0) + float(col[i])

    def apply(self, ob, maxinf=4):
        groups = {}
        for i, d in enumerate(self.w):
            if not d:
                d = {"pelvis": 1.0}
            items = sorted(d.items(), key=lambda kv: -kv[1])[:maxinf]
            tot = sum(v for _, v in items)
            for nm, v in items:
                if nm not in groups:
                    groups[nm] = ob.vertex_groups.get(nm) or ob.vertex_groups.new(name=nm)
                groups[nm].add([i], v / tot, "REPLACE")


def rigid(ob, bone):
    vg = ob.vertex_groups.get(bone) or ob.vertex_groups.new(name=bone)
    vg.add(list(range(len(ob.data.vertices))), 1.0, "REPLACE")


# ------------------------------------------------------------------ torso
def spine_center(z, fwd=0.035):
    pts = [jp(n) for n in ("pelvis", "spine_0", "spine_1", "spine_2", "spine_3", "neck_0", "head")]
    zs = [p[2] for p in pts]; ys = [p[1] for p in pts]
    o = np.argsort(zs)
    y = np.interp(z, np.array(zs)[o], np.array(ys)[o])
    return np.stack([np.zeros_like(z), y - fwd, z], -1)


def torso_weights(P, sk, mask=None):
    """Spine/neck/clavicle blend by height (+ shoulder caps to the arms)."""
    z = P[:, 2]
    names = ["pelvis", "spine_0", "spine_1", "spine_2", "spine_3", "neck_0", "head"]
    zj = [1.80, jp("spine_0")[2], jp("spine_1")[2], jp("spine_2")[2], jp("spine_3")[2], jp("neck_0")[2] + 0.02, jp("head")[2]]
    W = np.zeros((len(P), len(names)))
    for i in range(len(names)):
        lo = zj[i - 1] if i else -9; mid = zj[i]; hi = zj[i + 1] if i + 1 < len(names) else 99
        W[:, i] = np.where(z < mid, smoothstep(lo, mid, z), 1 - smoothstep(mid, hi, z))
    W /= W.sum(1, keepdims=True) + 1e-9
    # clavicles / upper arms take the shoulder region
    ax = np.abs(P[:, 0])
    shoulder = smoothstep(0.08, 0.20, ax) * smoothstep(2.25, 2.40, z)
    arm = smoothstep(0.17, 0.25, ax) * smoothstep(2.25, 2.38, z)
    for sgn, s in ((1, "L"), (-1, "R")):
        side = (np.sign(P[:, 0]) == sgn).astype(float)
        sk.add([f"clavicle_{s}"], shoulder * side * (1 - arm), mask)
        sk.add([f"arm_upper_{s}"], arm * side, mask)
    rest = 1 - shoulder * 1.0
    rest = np.clip(rest, 0, 1)
    sk.add(names, W * rest[:, None], mask)


def build_body_skin(mat):
    """Neck + chest + shoulders (visible through the coat's V) and forearms."""
    _load()
    N = 48
    zs = np.r_[np.linspace(1.86, 2.30, 10), np.linspace(2.33, 2.44, 5), np.linspace(2.46, 2.74, 9)]
    C = spine_center(zs)
    secs = []
    for k, z in enumerate(zs):
        if z < 2.43:
            a = np.interp(z, [1.86, 2.0, 2.15, 2.30, 2.40, 2.43], [0.135, 0.140, 0.160, 0.175, 0.170, 0.12])
            df = np.interp(z, [1.86, 2.1, 2.25, 2.40, 2.43], [0.10, 0.11, 0.125, 0.10, 0.075])
            db = np.interp(z, [1.86, 2.2, 2.43], [0.09, 0.10, 0.07])
            th, x, y = superellipse(N, a, df, db, 2.4)
            # pecs, sternum groove, clavicles
            pec = 0.012 * np.exp(-((np.abs(x) - 0.07) / 0.05) ** 2 - ((z - 2.22) / 0.06) ** 2) * (np.cos(th) > 0)
            groove = -0.006 * np.exp(-(x / 0.012) ** 2 - ((z - 2.2) / 0.12) ** 2) * (np.cos(th) > 0)
            clav = 0.007 * np.exp(-((z - 2.40 + 0.25 * (np.abs(x) - 0.05) * 0.3) / 0.012) ** 2) * (np.abs(x) > 0.02) * (np.cos(th) > 0)
            y = y + np.sign(y) * 0 + (pec + groove + clav) * (y > 0)
        else:
            r = np.interp(z, [2.43, 2.47, 2.58, 2.74], [0.088, 0.074, 0.068, 0.064])
            th, x, y = superellipse(N, r, r * 0.95, r * 0.9, 2.0)
            y = y + 0.006 * np.exp(-(x / 0.012) ** 2 - ((z - 2.56) / 0.02) ** 2) * (y > 0)   # Adam's apple
        secs.append((x, y))
    # neck follows neck_0 -> head line
    nk0, hd = jp("neck_0"), jp("head")
    for k, z in enumerate(zs):
        if z > 2.44:
            t = np.clip((z - nk0[2]) / (hd[2] - nk0[2]), 0, 1.3)
            C[k, 1] = nk0[1] + (hd[1] - nk0[1]) * t + 0.035
    P, F, UV = loft(C, secs)
    P = P.reshape(len(zs), N, 3)
    UVl = [list(q) for q in UV]
    ob = bpy_mesh("ichigo_body", P.reshape(-1, 3), F, [p for q in UVl for p in q], mat)
    sk = Skin(len(ob.data.vertices))
    torso_weights(ob_verts(ob), sk)
    sk.apply(ob)
    return ob


def ob_verts(ob):
    n = len(ob.data.vertices)
    a = np.zeros(n * 3); ob.data.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


# ------------------------------------------------------------------ coat
COAT_TOP = 2.53
COAT_HEM = 0.20
OBI_Z = (1.80, 1.93)


def coat_section(z, N, inset=0.0):
    a = np.interp(z, [COAT_HEM, 0.6, 1.0, 1.4, 1.62, 1.80, 1.93, 2.10, 2.30, 2.37, 2.42, 2.46, 2.49, COAT_TOP],
                  [0.50, 0.46, 0.41, 0.34, 0.28, 0.23, 0.205, 0.205, 0.215, 0.212, 0.175, 0.105, 0.084, 0.080])
    df = np.interp(z, [COAT_HEM, 0.6, 1.0, 1.4, 1.62, 1.80, 1.93, 2.15, 2.30, 2.42, 2.46, 2.49, COAT_TOP],
                   [0.31, 0.28, 0.245, 0.20, 0.165, 0.150, 0.148, 0.160, 0.150, 0.12, 0.092, 0.082, 0.078])
    db = np.interp(z, [COAT_HEM, 0.6, 1.0, 1.4, 1.62, 1.80, 1.93, 2.2, 2.42, 2.47, COAT_TOP],
                   [0.38, 0.35, 0.30, 0.23, 0.18, 0.13, 0.125, 0.13, 0.11, 0.085, 0.082])
    n = np.interp(z, [COAT_HEM, 1.6, 2.0, 2.30, 2.42, COAT_TOP], [2.1, 2.3, 2.6, 2.5, 2.0, 2.0])
    th, x, y = superellipse(N, a - inset, df - inset, db - inset, n)
    # folds below the waist (grow toward the hem), fewer at the front
    fold_amp = 0.022 * smoothstep(1.7, 0.4, z) * (0.6 + 0.4 * np.abs(np.sin(th / 2)))
    r = 1 + fold_amp * np.sin(th * 11 + 0.7 + z * 1.3) / max(a, 0.1) + 0.5 * fold_amp * np.sin(th * 23 + 2.0) / max(a, 0.1)
    return th, x * r, y * r


def build_coat(mat_out, mat_in):
    _load()
    N = 96
    zs = np.r_[np.linspace(COAT_HEM, 1.6, 18), np.linspace(1.65, 2.38, 14), np.linspace(2.40, COAT_TOP, 8)]
    C = spine_center(zs, fwd=0.03)
    C[zs < 1.8, 1] = np.interp(zs[zs < 1.8], [COAT_HEM, 1.8], [0.03, C[zs >= 1.8, 1][0]])
    obs = []
    for name, mat, inset in (("ichigo_coat", mat_out, 0.0), ("ichigo_coat_lining", mat_in, 0.006)):
        secs = [coat_section(z, N, inset)[1:] for z in zs]
        P, F, UV = loft(C, secs)
        if inset:
            F = [f[::-1] for f in F]; UV = [q[::-1] for q in UV]
        # v = height mapping (0 hem .. 1 top)
        ob = bpy_mesh(name, P, F, [p for q in UV for p in q], mat)
        uvl = ob.data.uv_layers[0].data
        vz = {}
        # remap v to (z - hem)/(top - hem) for painting
        co = P
        for li, loop in enumerate(ob.data.loops):
            z = co[loop.vertex_index][2]
            uvl[li].uv = (uvl[li].uv[0], (z - COAT_HEM) / (COAT_TOP - COAT_HEM))
        obs.append(ob)
        coat_weights(ob)
    return obs


def coat_weights(ob):
    P = ob_verts(ob)
    sk = Skin(len(P))
    z = P[:, 2]
    upper = smoothstep(1.62, 1.86, z)
    torso_weights(P, sk)
    # rescale torso part by `upper`
    for i, d in enumerate(sk.w):
        for k in d:
            d[k] *= upper[i]
    low = 1 - upper
    th = np.arctan2(P[:, 0], -(P[:, 1] - 0.02))          # 0 front, +90 left
    # front panels follow the legs
    front = 1 - smoothstep(math.radians(65), math.radians(100), np.abs(th))
    for s, sgn in (("L", 1), ("R", -1)):
        side = smoothstep(-0.04, 0.04, sgn * P[:, 0])
        jl = [jp(f"leg_upper_{s}"), jp(f"leg_upper_{s}_TWIST"), jp(f"leg_upper_{s}_TWIST1"), jp(f"leg_lower_{s}"), jp(f"ankle_{s}")]
        # project onto the leg in z only (coat panels hang in front of the legs)
        Pl = np.stack([np.full(len(P), jl[0][0]), np.full(len(P), jl[0][1]), z], -1)
        W = chain_weights(Pl, jl, [f"leg_upper_{s}", f"leg_upper_{s}_TWIST", f"leg_upper_{s}_TWIST1", f"leg_lower_{s}"], 0.08)
        follow = 0.55 * smoothstep(1.75, 1.2, z)            # partly stay with pelvis
        sk.add([f"leg_upper_{s}", f"leg_upper_{s}_TWIST", f"leg_upper_{s}_TWIST1", f"leg_lower_{s}"], W * (low * front * side * follow)[:, None])
        sk.add(["pelvis"], low * front * side * (1 - follow))
    # sides/back ride the cloth chains Skirt1..4
    chains = {}
    for c in (1, 2, 3, 4):
        names = [f"Skirt{c}"] + [f"Skirt{c}_{i}" for i in range(1, 6)] + [f"Skirt{c}end"]
        pos = [jp(n) for n in names]
        chains[c] = (names, pos, math.atan2(pos[0][0], -(pos[0][1] - 0.02)))
    back = 1 - front
    angs = np.array([chains[c][2] for c in (1, 2, 3, 4)])
    for ci, c in enumerate((1, 2, 3, 4)):
        d = np.abs((th - angs[ci] + math.pi) % (2 * math.pi) - math.pi)
        wa = np.exp(-(d / 0.55) ** 2)
        names, pos, _ = chains[c]
        Pc = np.stack([np.interp(z, [p[2] for p in pos[::-1]], [p[0] for p in pos[::-1]]),
                       np.interp(z, [p[2] for p in pos[::-1]], [p[1] for p in pos[::-1]]), z], -1)
        W = chain_weights(Pc, pos + [pos[-1] + (pos[-1] - pos[-2])], names, 0.06)
        chain_follow = smoothstep(1.78, 1.45, z)
        sk.add(names, W * (low * back * wa * chain_follow)[:, None])
        sk.add(["pelvis"], low * back * wa * (1 - chain_follow))
    sk.apply(ob)


# ------------------------------------------------------------------ sleeves
def arm_path(s):
    sh = jp(f"arm_upper_{s}"); el = jp(f"arm_lower_{s}"); wr = jp(f"hand_{s}")
    inward = np.array([-np.sign(sh[0]) * 0.03, 0, 0.02])
    end = wr + (wr - el) / np.linalg.norm(wr - el) * 0.035
    return [sh + inward, el, wr, end]


def arm_chain(s):
    names = [f"arm_upper_{s}", f"arm_upper_{s}_TWIST", f"arm_upper_{s}_TWIST1", f"arm_lower_{s}"]
    pos = [jp(f"arm_upper_{s}"), jp(f"arm_upper_{s}_TWIST"), jp(f"arm_upper_{s}_TWIST1"), jp(f"arm_lower_{s}")]
    if f"arm_lower_{s}_TWIST" in J:
        names += [f"arm_lower_{s}_TWIST", f"arm_lower_{s}_TWIST1"]
        pos += [jp(f"arm_lower_{s}_TWIST"), jp(f"arm_lower_{s}_TWIST1")]
    names += [f"hand_{s}"]; pos += [jp(f"hand_{s}"), jp(f"hand_{s}") + (jp(f"hand_{s}") - jp(f"arm_lower_{s}")) * 0.3]
    return names, pos


def build_sleeves(mat_out, mat_in, mat_white):
    _load()
    obs = []
    N = 40
    for s in ("L", "R"):
        path, tt = resample(arm_path(s), 22)
        T, S_, Fv = frames_along(path, np.array([0, -1.0, 0]))
        for name, mat, inset in ((f"ichigo_sleeve_{s}", mat_out, 0), (f"ichigo_sleeve_lining_{s}", mat_in, 0.005)):
            secs = []
            for k, t in enumerate(tt):
                r = np.interp(t, [0, 0.15, 0.45, 0.8, 0.93, 1.0], [0.080, 0.074, 0.066, 0.078, 0.096, 0.108]) - inset
                th, x, y = superellipse(N, r, r, r * 1.08, 2.0)
                sag = 0.025 * smoothstep(0.55, 1.0, t) * np.clip(-np.cos(th), 0, 1) ** 2        # hanging fold underneath
                fold = 1 + 0.06 * smoothstep(0.3, 1, t) * np.sin(th * 7 + t * 9)
                secs.append((x * fold, (y - sag) * fold))
            # frames: side = S_, front = Fv  (front ~ world down-ish for arms)
            P, F, UV = loft(path, secs, side=S_, front=-Fv)
            if inset:
                F = [f[::-1] for f in F]; UV = [q[::-1] for q in UV]
            ob = bpy_mesh(name, P, F, [p for q in UV for p in q], mat)
            names, pos = arm_chain(s)
            W = chain_weights(P, pos, names, 0.035)
            sk = Skin(len(P))
            near_sh = 1 - smoothstep(0.0, 0.12, np.linalg.norm(P - jp(f"arm_upper_{s}"), axis=1))
            sk.add(names, W * (1 - 0.5 * near_sh)[:, None])
            sk.add([f"clavicle_{s}"], 0.5 * near_sh)
            sk.apply(ob)
            obs.append(ob)
        # white inner cuff (shitagi sleeve) near the wrist
        wr = jp(f"hand_{s}"); el = jp(f"arm_lower_{s}")
        d = (wr - el) / np.linalg.norm(wr - el)
        cp = np.array([el + d * (np.linalg.norm(wr - el) - 0.09), wr + d * 0.012])
        cp, ct = resample(cp, 5)
        T2, S2, F2 = frames_along(cp, np.array([0, -1.0, 0]))
        secs = [superellipse(N, r, r, r)[1:] for r in np.interp(ct, [0, 1], [0.055, 0.060])]
        P, F, UV = loft(cp, secs, side=S2, front=-F2)
        ob = bpy_mesh(f"ichigo_cuff_{s}", P, F, [p for q in UV for p in q], mat_white)
        sk = Skin(len(P)); names, pos = arm_chain(s)
        sk.add(names, chain_weights(P, pos, names, 0.03)); sk.apply(ob)
        obs.append(ob)
        # forearm/wrist skin inside the sleeve
    return obs


# ------------------------------------------------------------------ hakama
def build_hakama(mat):
    _load()
    obs = []
    N = 64
    for s, sgn in (("L", 1), ("R", -1)):
        hip = jp(f"leg_upper_{s}"); ank = jp(f"ankle_{s}")
        zs = np.linspace(ank[2] - 0.02, 1.90, 24)
        C = np.zeros((len(zs), 3))
        for k, z in enumerate(zs):
            t = np.clip((z - ank[2]) / (hip[2] - ank[2]), 0, 1.2)
            x = ank[0] + (hip[0] - ank[0]) * t
            C[k] = [sgn * np.interp(z, [ank[2], 1.0, 1.6, 1.9], [0.15, 0.13, 0.10, 0.07]), 0.0, z]
        secs = []
        for z in zs:
            a = np.interp(z, [zs[0], 0.5, 1.0, 1.5, 1.75, 1.90], [0.235, 0.225, 0.205, 0.18, 0.16, 0.14])
            th, x, y = superellipse(N, a, a * 1.05, a * 0.95, 2.0)
            pleat = 1 + 0.07 * smoothstep(1.85, 1.2, z) * np.abs(np.sin(th * 4.5)) ** 0.5 * (np.cos(th) > -0.2)
            secs.append((x * pleat, y * pleat))
        P, F, UV = loft(C, secs)
        ob = bpy_mesh(f"ichigo_hakama_{s}", P, F, [p for q in UV for p in q], mat)
        names = [f"leg_upper_{s}", f"leg_upper_{s}_TWIST", f"leg_upper_{s}_TWIST1", f"leg_lower_{s}", f"ankle_{s}"]
        pos = [hip, jp(f"leg_upper_{s}_TWIST"), jp(f"leg_upper_{s}_TWIST1"), jp(f"leg_lower_{s}"), ank, ank - np.array([0, 0, 0.1])]
        Pz = np.stack([np.interp(P[:, 2], [ank[2], hip[2]], [ank[0], hip[0]]), np.interp(P[:, 2], [ank[2], hip[2]], [ank[1], hip[1]]), P[:, 2]], -1)
        W = chain_weights(Pz, pos, names, 0.12)
        W[:, 4] *= 0.25; W /= W.sum(1, keepdims=True)
        sk = Skin(len(P))
        top = smoothstep(1.62, 1.86, P[:, 2])
        sk.add(names, W * (1 - top)[:, None]); sk.add(["pelvis"], top)
        sk.apply(ob)
        obs.append(ob)
    return obs


# ------------------------------------------------------------------ obi
def build_obi(mat):
    _load()
    N = 80
    zs = np.linspace(OBI_Z[0], OBI_Z[1], 5)
    C = spine_center(zs, fwd=0.03)
    secs = []
    for z in zs:
        th, x, y = coat_section(z, N)
        bulge = 1.06 + 0.02 * np.sin((z - OBI_Z[0]) / (OBI_Z[1] - OBI_Z[0]) * math.pi)
        secs.append((x * bulge, y * bulge))
    P, F, UV = loft(C, secs)
    parts = [(P, F, UV)]
    # bow at the front-left: two loops + two hanging tails
    c0 = spine_center(np.array([1.865]), fwd=0.03)[0] + np.array([0.035, -0.175, 0])

    def ribbon(pts, w, thick=0.008, k=14):
        pts, tt = resample(pts, k)
        T, S_, Fv = frames_along(pts, np.array([0, -1.0, 0.0]))
        secs = []
        for t in tt:
            ww = w * (1 - 0.25 * np.sin(math.pi * t))
            th = np.linspace(-math.pi, math.pi, 8, endpoint=False)
            secs.append((ww * np.sign(np.sin(th)) * np.abs(np.sin(th)) ** 0.4, thick * np.cos(th)))
        return loft(pts, secs, side=Fv, front=S_)
    loops = [
        [c0, c0 + [0.05, -0.03, 0.05], c0 + [0.12, -0.02, 0.03], c0 + [0.10, -0.01, -0.02], c0],
        [c0, c0 + [-0.05, -0.03, 0.045], c0 + [-0.11, -0.02, 0.02], c0 + [-0.09, -0.01, -0.025], c0],
    ]
    tails = [
        [c0, c0 + [0.02, -0.04, -0.06], c0 + [0.045, -0.035, -0.18], c0 + [0.06, -0.02, -0.30]],
        [c0, c0 + [-0.02, -0.035, -0.07], c0 + [-0.04, -0.03, -0.17], c0 + [-0.035, -0.02, -0.25]],
    ]
    for L in loops:
        parts.append(ribbon(np.array(L) * 1.0 + (np.array(L) - c0) * 0.45, 0.040))
    for L in tails:
        parts.append(ribbon(np.array(L) + (np.array(L) - c0) * 0.25, 0.044))
    # knot
    th = np.linspace(-math.pi, math.pi, 16, endpoint=False)
    kz = np.linspace(-0.035, 0.035, 6)
    kc = np.array([c0 + [0, -0.012, z] for z in kz])
    ksecs = [(0.03 * np.cos(z / 0.035 * 1.2) * np.sin(th), 0.022 * np.cos(z / 0.035 * 1.2) * np.cos(th)) for z in kz]
    parts.append(loft(kc, ksecs))
    V, Fa, U = [], [], []
    for (p, f, uv) in parts:
        o = len(V); V.extend(p); Fa.extend([tuple(i + o for i in ff) for ff in f]); U.extend(uv)
    ob = bpy_mesh("ichigo_obi", V, Fa, [p for q in U for p in q], mat)
    Pv = ob_verts(ob)
    sk = Skin(len(Pv))
    tail = smoothstep(1.80, 1.62, Pv[:, 2])
    sk.add(["spine_0"], (1 - tail) * 0.5); sk.add(["pelvis"], (1 - tail) * 0.5 + tail * 0.4)
    for s, sgn in (("L", 1), ("R", -1)):
        sk.add([f"leg_upper_{s}"], tail * 0.6 * smoothstep(-0.03, 0.03, sgn * Pv[:, 0]))
    sk.apply(ob)
    return ob


# ------------------------------------------------------------------ hands
def build_hands(mat):
    _load()
    obs = []
    for s in ("L", "R"):
        V, Fa, U = [], [], []
        sk_names = []
        parts = []
        wr = jp(f"hand_{s}"); el = jp(f"arm_lower_{s}")
        fingers = ["index", "middle", "ring", "pinky"]
        knuck = np.array([jp(f"finger_{f}_0_{s}") for f in fingers])
        # palm: loft from wrist to knuckles
        dwr = (wr - el) / np.linalg.norm(wr - el)
        palm_c = [wr - dwr * 0.06, wr, (wr + knuck.mean(0)) / 2, knuck.mean(0)]
        pc, pt = resample(palm_c, 8)
        across = knuck[0] - knuck[-1]; across /= np.linalg.norm(across)
        T, _, _ = frames_along(pc, across)
        S_ = np.tile(across, (len(pc), 1)); S_ -= T * (S_ * T).sum(1, keepdims=True); S_ /= np.linalg.norm(S_, axis=1, keepdims=True)
        Fv = np.cross(T, S_)
        secs = []
        for t in pt:
            w = np.interp(t, [0, 0.3, 0.6, 1.0], [0.030, 0.035, 0.048, 0.050])
            d = np.interp(t, [0, 0.3, 1.0], [0.026, 0.024, 0.020])
            secs.append(superellipse(16, w, d, d, 2.6)[1:])
        parts.append(loft(pc, secs, side=S_, front=Fv))
        # fingers
        for f in fingers + ["thumb"]:
            names = [f"finger_{f}_0_{s}", f"finger_{f}_1_{s}", f"finger_{f}_2_{s}"]
            pts = [jp(n) for n in names]
            tip = pts[-1] + (pts[-1] - pts[-2]) * 0.75
            chain = np.array(pts + [tip])
            if f != "thumb":
                chain = np.vstack([knuck[fingers.index(f)] * 0.6 + wr * 0.4, chain]) if False else chain
            fc, ft = resample(chain, 10)
            T, S_, Fv = frames_along(fc, np.array([0, 0, 1.0]))
            r0 = 0.0150 if f == "thumb" else {"index": 0.0132, "middle": 0.0138, "ring": 0.0128, "pinky": 0.0115}[f]
            secs = [superellipse(10, r0 * (1 - 0.25 * t) * (np.sqrt(max(1 - ((t - 0.88) / 0.12) ** 2, 0.05)) if t > 0.88 else 1),
                                 r0 * 0.9, r0 * 0.9)[1:] for t in ft]
            parts.append(loft(fc, secs, side=S_, front=Fv))
        for (p, f_, uv) in parts:
            o = len(V); V.extend(p); Fa.extend([tuple(i + o for i in ff) for ff in f_]); U.extend(uv)
        ob = bpy_mesh(f"ichigo_hand_{s}", V, Fa, [p for q in U for p in q], mat)
        P = ob_verts(ob)
        sk = Skin(len(P))
        # nearest-bone weights among hand + finger bones (with blending)
        bones = [f"hand_{s}"] + [f"finger_{f}_{i}_{s}" for f in fingers + ["thumb"] for i in range(3)]
        segs = []
        for b in bones:
            a = jp(b)
            kids = [n for n in J if J[n]["parent"] == b and n.startswith("finger")]
            if b.startswith("hand"):
                e = knuck.mean(0)
            elif kids:
                e = jp(kids[0])
            else:
                par = J[b]["parent"]; e = a + (a - jp(par)) * 0.75
            segs.append((a, e))
        D = np.zeros((len(P), len(bones)))
        for i, (a, e) in enumerate(segs):
            d = e - a; h = np.clip(((P - a) @ d) / (d @ d + 1e-12), 0, 1)
            D[:, i] = np.linalg.norm(P - (a + h[:, None] * d), axis=1)
        W = np.exp(-((D - D.min(1, keepdims=True)) / 0.004) ** 2)
        W /= W.sum(1, keepdims=True)
        # wrist region -> forearm
        names, pos = arm_chain(s)
        wristw = smoothstep(0.02, -0.03, (P - wr) @ dwr)
        sk.add(bones, W * (1 - wristw)[:, None])
        sk.add([names[-2]], wristw)
        sk.apply(ob)
        obs.append(ob)
    return obs


# ------------------------------------------------------------------ feet
def foot_weights(P, ank, ball, fwd):
    """leg_lower above the ankle, ankle for the heel/arch, ball for the toes."""
    up = smoothstep(ank[2] + 0.02, ank[2] + 0.10, P[:, 2])
    toe = smoothstep(-0.02, 0.02, (P - ball) @ fwd) * (1 - up)
    return np.stack([up, 1 - up - toe, toe], 1)


def build_feet(mat_tabi, mat_sandal):
    _load()
    obs = []
    for s in ("L", "R"):
        ank = jp(f"ankle_{s}"); ball = jp(f"ball_{s}"); bend = jp(f"ball_end_{s}")
        ground = min(ball[2], bend[2]) - 0.035
        fwd = bend - ank; fwd[2] = 0; fwd /= np.linalg.norm(fwd)
        heel = ank - fwd * 0.06; heel[2] = ground + 0.045
        toe = bend + fwd * 0.045; toe[2] = ground + 0.022
        shin = ank + np.array([0, 0, 0.30])
        path = np.array([shin, ank + [0, 0, 0.08], ank - fwd * 0.01 + [0, 0, -0.02],
                         (ank + ball) / 2 + [0, 0, -0.02], ball + [0, 0, -0.005], toe])
        pc, pt = resample(path, 22)
        T, S_, Fv = frames_along(pc, np.array([0, 0, 1.0]))
        side = np.cross(T, np.where(np.abs(T[:, 2:3]) > 0.7, -np.tile(fwd, (len(T), 1)), np.tile([0, 0, 1.0], (len(T), 1))))
        side /= np.linalg.norm(side, axis=1, keepdims=True)
        up = np.cross(side, T)
        secs = []
        for k, t in enumerate(pt):
            w = np.interp(t, [0, 0.35, 0.5, 0.75, 0.92, 1.0], [0.052, 0.045, 0.048, 0.050, 0.040, 0.012])
            h = np.interp(t, [0, 0.35, 0.5, 0.75, 0.92, 1.0], [0.052, 0.045, 0.050, 0.036, 0.024, 0.010])
            th, x, y = superellipse(20, w, h, h * (1.0 if t < 0.45 else 0.55), 2.4)
            secs.append((x, y))
        P, F, UV = loft(pc, secs, side=side, front=up)
        # flatten the sole and add the heel
        P[:, 2] = np.maximum(P[:, 2], ground + 0.02)
        ob = bpy_mesh(f"ichigo_tabi_{s}", P, F, [p for q in UV for p in q], mat_tabi)
        names = [f"leg_lower_{s}", f"ankle_{s}", f"ball_{s}"]
        sk = Skin(len(P)); sk.add(names, foot_weights(P, ank, ball, fwd)); sk.apply(ob); obs.append(ob)
        # waraji sole + thong strap
        L = np.linalg.norm((toe - heel)[:2]) + 0.04
        cen = (toe + heel) / 2; cen[2] = ground + 0.008
        sv = []
        sf = []
        nx, ny = 10, 4
        sidev = np.array([fwd[1], -fwd[0], 0]) * (1 if s == "L" else 1)
        for j, zz in enumerate((ground, ground + 0.018)):
            for i in range(nx):
                u = -0.5 + i / (nx - 1)
                hw = 0.050 * (1 - 0.35 * (u + 0.5) ** 6) * (0.9 + 0.1 * np.cos(u * 3))
                for k, v in enumerate((-1, 1)):
                    p = cen + fwd * u * L + sidev * v * hw; p[2] = zz
                    sv.append(p)
        def vid(j, i, k): return j * nx * 2 + i * 2 + k
        for i in range(nx - 1):
            sf.append((vid(1, i, 0), vid(1, i, 1), vid(1, i + 1, 1), vid(1, i + 1, 0)))
            sf.append((vid(0, i, 0), vid(0, i + 1, 0), vid(0, i + 1, 1), vid(0, i, 1)))
            for k in (0, 1):
                a, b = vid(0, i, k), vid(0, i + 1, k); c, d = vid(1, i + 1, k), vid(1, i, k)
                sf.append((a, b, c, d) if k == 1 else (a, d, c, b))
        for i in (0, nx - 1):
            sf.append((vid(0, i, 0), vid(0, i, 1), vid(1, i, 1), vid(1, i, 0)))
        # straps: from between the toes to both sides of the ankle
        V = list(sv); Fa = list(sf)
        UVs = [[(0.1, 0.1)] * len(f) for f in sf]
        t0 = ball + fwd * 0.03; t0[2] = ground + 0.02
        for v in (-1, 1):
            p_end = ank + sidev * v * 0.045 - fwd * 0.01; p_end[2] = ground + 0.045
            mid = (t0 + p_end) / 2 + np.array([0, 0, 0.035]) + sidev * v * 0.01
            sp, st = resample(np.array([t0, mid, p_end]), 10)
            T2, S2, F2 = frames_along(sp, np.array([0, 0, 1.0]))
            secs = [superellipse(6, 0.006, 0.006, 0.006)[1:] for _ in st]
            p_, f_, uv_ = loft(sp, secs, side=S2, front=F2)
            o = len(V); V.extend(p_); Fa.extend([tuple(i + o for i in ff) for ff in f_]); UVs.extend([[(0.8, 0.5)] * 4 for _ in f_])
        ob2 = bpy_mesh(f"ichigo_sandal_{s}", V, Fa, [p for q in UVs for p in q], mat_sandal)
        Pv = ob_verts(ob2)
        sk = Skin(len(Pv)); sk.add(names, foot_weights(Pv, ank, ball, fwd)); sk.apply(ob2); obs.append(ob2)
    return obs
