"""Export build/ichigo.blend to Source 2 DMX (keyvalues2 text, model format 22).

Run with Blender's Python (bpy):  python tools/04_export_dmx.py
Writes export/models/heroes_staging/yamato_v2/ichigo_{body,sword,mask}.dmx

Coordinates: Blender metres -> Source inches (x39.37) with the axis change
measured against Yamato's own vmdl skeleton: source = (-y, x, z).
Joint frames: Yamato's Blender bone frames equal the Source frames up to that
axis change (checked for all 171 bones against the vmdl <Skeleton> node), so
each joint is written in the A-pose with Source-consistent orientation; the
game's absolute animation transforms then drive the mesh exactly like
tools/ichigo/preview.pose_like_game does.
"""
import os, sys, uuid
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
from mathutils import Matrix
from ichigo import common

INCH = 39.37
CM = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])          # blender -> source axes
MAT_DIR = "models/heroes_staging/yamato_v2/materials"
OUT = os.path.join(common.ROOT, "export", "models", "heroes_staging", "yamato_v2")
GROUPS = {"ichigo_body": lambda n: not n.startswith(("ichigo_sword", "ichigo_mask")),
          "ichigo_sword": lambda n: n.startswith("ichigo_sword"),
          "ichigo_mask": lambda n: n.startswith("ichigo_mask")}
# default material of the mask is invisible; the "shadow" material group swaps it in
MAT_RENAME = {"ichigo_mask": "ichigo_mask_hidden"}


def uid():
    return str(uuid.uuid4())


class KV2:
    def __init__(self):
        self.out = ["<!-- dmx encoding keyvalues2 1 format model 22 -->"]

    def element(self, cls, eid, name, attrs):
        o = self.out
        o.append(f'"{cls}"\n{{\n\t"id" "elementid" "{eid}"\n\t"name" "string" "{name}"')
        for k, (t, v) in attrs.items():
            if t.endswith("_array"):
                if t == "element_array":
                    items = ",\n".join(f'\t\t"element" "{x}"' for x in v)
                else:
                    items = ",\n".join(f'\t\t"{x}"' for x in v)
                o.append(f'\t"{k}" "{t}"\n\t[\n{items}\n\t]')
            else:
                o.append(f'\t"{k}" "{t}" "{v}"')
        o.append("}\n")

    def write(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w", newline="\n").write("\n".join(self.out))


def f(x):
    return f"{x:.6f}".rstrip("0").rstrip(".") if abs(x) > 1e-9 else "0"


def mat_to_pq(M):
    q = Matrix([list(r) for r in M[:3, :3]]).to_quaternion()
    p = M[:3, 3]
    return f"{f(p[0])} {f(p[1])} {f(p[2])}", f"{f(q.x)} {f(q.y)} {f(q.z)} {f(q.w)}"


def source_joint_worlds(arm):
    W = {}
    A = np.array(arm.matrix_world)
    for b in arm.data.bones:
        M = A @ np.array(b.matrix_local)
        S = np.eye(4); S[:3, :3] = CM @ M[:3, :3]; S[:3, 3] = CM @ M[:3, 3] * INCH
        W[b.name] = S
    return W


def export_group(name, objs, arm, W, path):
    kv = KV2()
    bones = [b.name for b in arm.data.bones]
    bidx = {n: i for i, n in enumerate(bones)}
    ids = {n: uid() for n in bones}
    tids = {n: uid() for n in bones}
    model, mtrans, axis, base = uid(), uid(), uid(), uid()
    dag, dagt, mesh, vdata = uid(), uid(), uid(), uid()

    # ---------------- geometry
    P, N, UV, WI, WW = [], [], [], [], []
    pidx, nidx, tidx = [], [], []
    facesets = {}
    po = 0
    for ob in objs:
        me = ob.data
        me.calc_loop_triangles()
        Mw = np.array(ob.matrix_world)
        co = np.array([v.co for v in me.vertices])
        co = (Mw[:3, :3] @ co.T).T + Mw[:3, 3]
        P.extend((CM @ co.T).T * INCH)
        # weights (top 4 bones by weight, normalised)
        gname = {g.index: g.name for g in ob.vertex_groups}
        for v in me.vertices:
            ws = sorted([(g.weight, gname[g.group]) for g in v.groups if gname[g.group] in bidx and g.weight > 1e-4], reverse=True)[:4]
            if not ws:
                ws = [(1.0, "head")]
            t = sum(w for w, _ in ws)
            ws = [(w / t, bidx[n]) for w, n in ws] + [(0.0, 0)] * (4 - len(ws))
            WW.append([w for w, _ in ws]); WI.append([i for _, i in ws])
        cn = np.array([c.vector for c in me.corner_normals]) if hasattr(me, "corner_normals") else \
            np.array([l.normal for l in me.loops])
        cn = (np.linalg.inv(Mw[:3, :3]).T @ cn.T).T
        cn = (CM @ cn.T).T; cn /= np.linalg.norm(cn, axis=1, keepdims=True) + 1e-12
        uvl = me.uv_layers.active
        uv = np.array([d.uv for d in uvl.data]) if uvl else np.zeros((len(me.loops), 2))
        nbase, tbase = len(N), len(UV)
        N.extend(cn); UV.extend(uv)
        lv = np.array([l.vertex_index for l in me.loops])
        for tri in me.loop_triangles:
            mname = me.materials[tri.material_index].name if me.materials else "ichigo_skin"
            mname = MAT_RENAME.get(mname, mname)
            fs = facesets.setdefault(mname, [])
            for li in tri.loops:
                fs.append(len(pidx))
                pidx.append(po + lv[li]); nidx.append(nbase + li); tidx.append(tbase + li)
            fs.append(-1)
        po += len(me.vertices)

    # de-duplicate normals and uvs (smaller files)
    def dedupe(arr, idx, nd):
        arr = np.round(np.asarray(arr), nd)
        u, inv = np.unique(arr, axis=0, return_inverse=True)
        return u, inv.ravel()[np.asarray(idx)]
    Nu, nidx = dedupe(N, nidx, 4)
    Tu, tidx = dedupe(UV, tidx, 5)

    # ---------------- elements
    kv.element("DmElement", uid(), "root", {"skeleton": ("element", model), "model": ("element", model)})
    kv.element("DmeModel", model, name, {
        "transform": ("element", mtrans), "shape": ("element", ""), "visible": ("bool", "1"),
        "children": ("element_array", [ids[b.name] for b in arm.data.bones if not b.parent] + [dag]),
        "jointList": ("element_array", [ids[n] for n in bones]),
        "baseStates": ("element_array", [base]),
        "axisSystem": ("element", axis)})
    kv.element("DmeTransform", mtrans, name, {"position": ("vector3", "0 0 0"), "orientation": ("quaternion", "0 0 0 1")})
    kv.element("DmeAxisSystem", axis, "axisSystem", {"upAxis": ("int", "3"), "forwardParity": ("int", "1"), "coordSys": ("int", "0")})
    base_t = []
    for b in arm.data.bones:
        L = W[b.name] if not b.parent else np.linalg.inv(W[b.parent.name]) @ W[b.name]
        p, q = mat_to_pq(L)
        kv.element("DmeJoint", ids[b.name], b.name, {
            "transform": ("element", tids[b.name]), "shape": ("element", ""), "visible": ("bool", "1"),
            "children": ("element_array", [ids[c.name] for c in b.children])})
        kv.element("DmeTransform", tids[b.name], b.name, {"position": ("vector3", p), "orientation": ("quaternion", q)})
        bt = uid(); base_t.append(bt)
        kv.element("DmeTransform", bt, b.name, {"position": ("vector3", p), "orientation": ("quaternion", q)})
    kv.element("DmeTransformList", base, "base", {"transforms": ("element_array", base_t)})
    kv.element("DmeDag", dag, name, {"transform": ("element", dagt), "shape": ("element", mesh), "visible": ("bool", "1"),
                                     "children": ("element_array", [])})
    kv.element("DmeTransform", dagt, name, {"position": ("vector3", "0 0 0"), "orientation": ("quaternion", "0 0 0 1")})
    fs_ids = []
    for mname, faces in facesets.items():
        fid, mid = uid(), uid(); fs_ids.append(fid)
        kv.element("DmeFaceSet", fid, mname, {"material": ("element", mid), "faces": ("int_array", faces)})
        kv.element("DmeMaterial", mid, mname, {"mtlName": ("string", f"{MAT_DIR}/{mname}.vmat")})
    kv.element("DmeMesh", mesh, name, {
        "visible": ("bool", "1"), "bindState": ("element", vdata), "currentState": ("element", vdata),
        "baseStates": ("element_array", [vdata]), "deltaStates": ("element_array", []), "faceSets": ("element_array", fs_ids)})
    kv.element("DmeVertexData", vdata, "bind", {
        "vertexFormat": ("string_array", ["position$0", "normal$0", "texcoord$0", "blendweights$0", "blendindices$0"]),
        "jointCount": ("int", "4"), "flipVCoordinates": ("bool", "1"),
        "position$0": ("vector3_array", [f"{f(a)} {f(b)} {f(c)}" for a, b, c in P]),
        "position$0Indices": ("int_array", pidx),
        "normal$0": ("vector3_array", [f"{f(a)} {f(b)} {f(c)}" for a, b, c in Nu]),
        "normal$0Indices": ("int_array", nidx.tolist()),
        "texcoord$0": ("vector2_array", [f"{f(a)} {f(b)}" for a, b in Tu]),
        "texcoord$0Indices": ("int_array", tidx.tolist()),
        "blendweights$0": ("float_array", [f(w) for ws in WW for w in ws]),
        "blendindices$0": ("int_array", [i for is_ in WI for i in is_])})
    kv.write(path)
    ntri = sum(fs.count(-1) for fs in facesets.values())
    print(f"{name}: {len(objs)} objects, {len(P)} verts, {ntri} tris, materials {sorted(facesets)} -> {path}")


bpy.ops.wm.open_mainfile(filepath=os.path.join(common.WORK, "ichigo.blend"))
arm = bpy.data.objects["yamato_rig"]
for pb in arm.pose.bones:
    pb.matrix_basis.identity()
W = source_joint_worlds(arm)
meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("ichigo_")]
for g, sel in GROUPS.items():
    objs = [o for o in meshes if sel(o.name)]
    export_group(g, objs, arm, W, os.path.join(OUT, g + ".dmx"))

# a GLB of the whole character (A-pose, skinned) for quick viewing in any 3D viewer
for o in bpy.data.objects:
    for m in getattr(o, "modifiers", []):
        if m.name == "outline":
            o.modifiers.remove(m)
glb = os.path.join(common.ROOT, "export", "ichigo_bankai_preview.glb")
bpy.ops.object.select_all(action="DESELECT")
bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", export_animations=False, export_skins=True)
print("GLB", glb, os.path.getsize(glb) // 1024, "KB")
