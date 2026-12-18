"""Skin the exported DMX ourselves (linear blend skinning in Source space, with
the joint bind frames written in the file) under a Yamato animation pose, and
compare with Blender's deformation of the same frame (pose_like_game).
Run with Blender's Python:  ARGS="<action>|<frame>" python tools/tests/check_dmx_skinning.py"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import bpy
from mathutils import Quaternion
from ichigo import common, preview
from check_dmx import parse

act, fr = os.environ.get("ARGS", "primary_shoot_02|8").split("|")
CM = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]); INCH = 39.37
bpy.ops.wm.open_mainfile(filepath=os.path.join(common.WORK, "ichigo.blend"))
arm = bpy.data.objects["yamato_rig"]
preview.pose_like_game(arm, bpy.data.actions[act], float(fr))
dg = bpy.context.evaluated_depsgraph_get()
Wanim = {}
for pb in arm.pose.bones:
    M = np.array(arm.matrix_world @ pb.matrix); S = np.eye(4)
    S[:3, :3] = CM @ M[:3, :3]; S[:3, 3] = CM @ M[:3, 3] * INCH; Wanim[pb.name] = S
D = os.path.join(common.ROOT, "export", "models", "heroes_staging", "yamato_v2")
worst = 0
for g, prefix in [("ichigo_sword", "ichigo_sword"), ("ichigo_mask", "ichigo_mask"), ("ichigo_body", "ichigo_")]:
    E = parse(open(os.path.join(D, g + ".dmx")).read())
    model = [e for e in E.values() if e["_class"] == "DmeModel"][0]
    jl = model["jointList"][1]
    names = [E[j]["name"][1] for j in jl]
    loc = {}
    for j in jl:
        t = E[E[j]["transform"][1]]
        p = np.array(t["position"][1].split(), float); q = np.array(t["orientation"][1].split(), float)
        M = np.eye(4); M[:3, :3] = np.array(Quaternion((q[3], q[0], q[1], q[2])).to_matrix()); M[:3, 3] = p
        loc[E[j]["name"][1]] = M
    Wb = {}
    def world(n):
        if n not in Wb:
            par = arm.data.bones[n].parent
            Wb[n] = (world(par.name) @ loc[n]) if par else loc[n]
        return Wb[n]
    skin = np.array([Wanim[n] @ np.linalg.inv(world(n)) for n in names])
    vd = [e for e in E.values() if e["_class"] == "DmeVertexData"][0]
    P = np.array([v.split() for v in vd["position$0"][1]], float)
    W = np.array(vd["blendweights$0"][1], float).reshape(-1, 4); I = np.array(vd["blendindices$0"][1], int).reshape(-1, 4)
    Ph = np.c_[P, np.ones(len(P))]
    out = np.zeros((len(P), 3))
    for k in range(4):
        out += W[:, k:k + 1] * np.einsum("nij,nj->ni", skin[I[:, k]], Ph)[:, :3]
    # Blender's deformation of the same objects, in the same vertex order as the exporter
    sel = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith(prefix)
           and (g != "ichigo_body" or not o.name.startswith(("ichigo_sword", "ichigo_mask")))]
    ref = []
    for o in sel:
        mods = [m for m in o.modifiers if m.name == "outline"]
        for m in mods: m.show_viewport = False
    dg.update()
    for o in sel:
        ev = o.evaluated_get(dg); me = ev.to_mesh()
        co = np.array([v.co for v in me.vertices]); Mw = np.array(ev.matrix_world)
        co = (Mw[:3, :3] @ co.T).T + Mw[:3, 3]; ref.append((CM @ co.T).T * INCH); ev.to_mesh_clear()
    ref = np.vstack(ref)
    err = np.linalg.norm(out - ref, axis=1)
    print(f"{g}: {len(P)} verts  max err {err.max():.4f} in  mean {err.mean():.5f} in")
    worst = max(worst, err.max())
print("RESULT", "PASS" if worst < 0.05 else "FAIL", f"(worst {worst:.4f} inch)")
