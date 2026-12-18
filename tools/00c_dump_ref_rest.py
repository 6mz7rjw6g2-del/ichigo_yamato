"""Dump the ORIGINAL Yamato rest pose (armature-space bone matrices) so the
A-posed rig can play Yamato's animations the way Source 2 does: animations
hold absolute parent-relative transforms, Blender actions hold deltas from the
rest pose.  Usage: ARGS="<yamato_ref.blend>|<out.json>" python 00c_dump_ref_rest.py"""
import bpy, os, json
src, out = os.environ["ARGS"].split("|")
bpy.ops.wm.open_mainfile(filepath=src)
arm = bpy.data.objects["yamato_rig"]
d = {"object": [list(r) for r in arm.matrix_world],
     "bones": {b.name: [list(r) for r in b.matrix_local] for b in arm.data.bones}}
json.dump(d, open(out, "w"))
print("bones", len(d["bones"]))
