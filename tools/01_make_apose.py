"""Pose the Yamato rig into a clean symmetric A-pose (bone lengths untouched,
spine/head/pelvis world orientation kept as in Yamato's bind so that the
game's animations drive the new mesh the same way), apply it as rest pose and
dump all joint positions to JSON for the modelling scripts.
ARGS="<yamato_ref.blend>|<out rig.blend>|<out joints.json>"
"""
import bpy, os, json
from mathutils import Vector, Matrix
src, out, jout = os.environ["ARGS"].split("|")
bpy.ops.wm.open_mainfile(filepath=src)
arm = bpy.data.objects["yamato_rig"]
pb = arm.pose.bones
upd = bpy.context.view_layer.update

def head(n): return arm.matrix_world @ pb[n].head
def aim(bone, child_pt_fn, d):
    """Swing `bone` about its head so that child_pt_fn() lies along direction d."""
    upd()
    h = head(bone); p = child_pt_fn()
    q = (p - h).rotation_difference(Vector(d).normalized())
    M = Matrix.Translation(h) @ q.to_matrix().to_4x4() @ Matrix.Translation(-h)
    pb[bone].matrix = M @ pb[bone].matrix
    upd()

def child(n): return lambda: head(n)

import math
def yaw(bone, ang):
    upd(); h = head(bone)
    M = Matrix.Translation(h) @ Matrix.Rotation(ang, 4, "Z") @ Matrix.Translation(-h)
    pb[bone].matrix = M @ pb[bone].matrix; upd()
def sym_yaw(bone, a, b):
    """yaw `bone` so joints a (left) and b (right) get the same y."""
    upd(); d = head(a) - head(b)
    yaw(bone, -math.atan2(d.y, d.x))
# Yamato's bind is a mid-stride pose with a twisted pelvis/torso: untwist it
sym_yaw("pelvis", "leg_upper_L", "leg_upper_R")
sym_yaw("spine_2", "clavicle_L", "clavicle_R")
# spine/neck/head: remove the sideways lean (x), keep front/back curve
for b, c in (("spine_0","spine_1"),("spine_1","spine_2"),("spine_2","spine_3"),("spine_3","neck_0"),("neck_0","head")):
    upd(); d = head(c) - head(b); d.x = 0.0
    aim(b, child(c), d)
upd()
pb["pelvis"].matrix = Matrix.Translation((-head("spine_0").x, 0, 0)) @ pb["pelvis"].matrix
# head: face (bone +Y) straight forward (-Y)
upd(); hy = (arm.matrix_world @ pb["head"].matrix).to_3x3().col[1]
yaw("head", -math.atan2(-hy.x, -hy.y))
# clavicles -> symmetric shoulder joints
upd(); cl = (head("arm_upper_L") + Vector((-head("arm_upper_R").x, head("arm_upper_R").y, head("arm_upper_R").z))) / 2
for s_, sx in (("L", 1), ("R", -1)):
    tgt = Vector((sx * abs(cl.x), cl.y, cl.z))
    aim(f"clavicle_{s_}", child(f"arm_upper_{s_}"), tgt - head(f"clavicle_{s_}"))
# legs: straight, feet slightly apart, toes forward (-Y)
for s, sx in (("L", 1), ("R", -1)):
    aim(f"leg_upper_{s}", child(f"leg_lower_{s}"), (sx * 0.075, 0.012, -1))
    aim(f"leg_lower_{s}", child(f"ankle_{s}"), (sx * 0.01, 0.03, -1))
    aim(f"ankle_{s}", child(f"ball_{s}"), (sx * 0.06, -1, -0.42))
    aim(f"ball_{s}", child(f"ball_end_{s}"), (sx * 0.05, -1, -0.02))
# arms: relaxed A-pose ~48deg from vertical, slight forward, soft elbow
for s, sx in (("L", 1), ("R", -1)):
    aim(f"arm_upper_{s}", child(f"arm_lower_{s}"), (sx * 0.78, -0.08, -0.86))
    aim(f"arm_lower_{s}", child(f"hand_{s}"), (sx * 0.62, -0.22, -0.82))
# pelvis/spine: centre on x=0 (keep orientation)
upd()
dx = head("head").x
pb["pelvis"].matrix = Matrix.Translation((-dx, 0, 0)) @ pb["pelvis"].matrix
upd()
# put feet on the ground: lowest ball_end z -> 0.035
low = min(head("ball_end_L").z, head("ball_end_R").z, head("ankle_L").z - 0.10)
pb["pelvis"].matrix = Matrix.Translation((0, 0, 0.035 - low)) @ pb["pelvis"].matrix
upd()

# apply pose as new rest pose
bpy.context.view_layer.objects.active = arm
arm.select_set(True)
bpy.ops.object.mode_set(mode="POSE")
bpy.ops.pose.armature_apply(selected=False)
bpy.ops.object.mode_set(mode="OBJECT")
for p in pb: p.matrix_basis.identity()
upd()
J = {b.name: {"head": list(arm.matrix_world @ b.head_local), "tail": list(arm.matrix_world @ b.tail_local),
              "parent": b.parent.name if b.parent else None,
              "matrix": [list(r) for r in (arm.matrix_world @ b.matrix_local)]} for b in arm.data.bones}
json.dump(J, open(jout, "w"), indent=1)
bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
for n in ["clavicle_L","clavicle_R","arm_upper_R","leg_upper_R","ball_end_R","hand_R","pelvis","spine_3","neck_0","head","arm_upper_L","arm_lower_L","hand_L","leg_upper_L","leg_lower_L","ankle_L","ball_L","ball_end_L","weapon_hand_R","belt_scabbard_attach_0"]:
    print("%-22s %s" % (n, [round(v, 3) for v in J[n]["head"]]))
