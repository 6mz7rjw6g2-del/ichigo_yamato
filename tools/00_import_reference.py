"""Import the Yamato reference GLB (skeleton + 350 animations, from the user's
Part 1 pack) into a .blend so later steps can reuse it.
Meshes of the reference character are deleted: only Valve's Yamato rig and
animations are kept (they are needed for skinning and animation tests).
Usage: ARGS="<yamato_mesh_skeleton_animations.glb>|<out.blend>" python 00_import_reference.py
"""
import bpy, os
src, out = os.environ["ARGS"].split("|")
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src, bone_heuristic="BLENDER")
for ob in list(bpy.data.objects):
    if ob.type != "ARMATURE":
        bpy.data.objects.remove(ob, do_unlink=True)
for m in list(bpy.data.meshes):
    bpy.data.meshes.remove(m)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
arm.name = "yamato_rig"
for a in bpy.data.actions:
    a.use_fake_user = True
arm.animation_data.action = None
for pb in arm.pose.bones:
    pb.matrix_basis.identity()
print("bones", len(arm.data.bones), "actions", len(bpy.data.actions))
bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
