"""Build the full Ichigo (Bankai) character on the A-posed Yamato rig.

Run with Blender's Python (bpy):  python tools/02_build_ichigo.py
Inputs : build/rig_apose.blend, build/joints.json (from 00/01 scripts)
Outputs: source/textures/*.png, build/ichigo.blend
Env    : NOPAINT=1 reuses existing textures.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
from ichigo import common, head, hair, body, textures, preview
try:
    from ichigo import gear
except Exception as e:  # sword/mask module optional while developing
    print("gear module not loaded:", e); gear = None

W, T = common.WORK, common.TEX
os.makedirs(T, exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=os.path.join(W, "rig_apose.blend"))
arm = bpy.data.objects["yamato_rig"]
paint = os.environ.get("NOPAINT") != "1"

tex = {k: os.path.join(T, f"ichigo_{k}.png") for k in
       ["face", "face_ult", "hair", "coat", "lining", "cloth", "white", "skin", "sandal", "sword", "mask"]}
if paint:
    head.paint_face(tex["face"]); head.paint_face(tex["face_ult"], ult=True)
    hair.paint_hair(tex["hair"])
    textures.paint_coat(tex["coat"]); textures.paint_lining(tex["lining"])
    textures.paint_cloth(tex["cloth"]); textures.paint_white(tex["white"])
    textures.paint_skin(tex["skin"]); textures.paint_sandal(tex["sandal"])
    if gear:
        gear.paint_sword(tex["sword"]); gear.paint_mask(tex["mask"])

M = {
    "ichigo_face": preview.toon_material("ichigo_face", tex["face"]),
    "ichigo_skin": preview.toon_material("ichigo_skin", tex["skin"]),
    "ichigo_hair": preview.toon_material("ichigo_hair", tex["hair"], shadow=0.55, rim=0.18),
    "ichigo_coat": preview.toon_material("ichigo_coat", tex["coat"], alpha_clip=True, shadow=0.55, rim=0.35),
    "ichigo_coat_lining": preview.toon_material("ichigo_coat_lining", tex["lining"], alpha_clip=True, shadow=0.6),
    "ichigo_cloth": preview.toon_material("ichigo_cloth", tex["cloth"], shadow=0.55, rim=0.35),
    "ichigo_white": preview.toon_material("ichigo_white", tex["white"], shadow=0.7),
    "ichigo_sandal": preview.toon_material("ichigo_sandal", tex["sandal"], shadow=0.65),
}
if gear:
    M["ichigo_sword"] = preview.toon_material("ichigo_sword", tex["sword"], shadow=0.5, rim=0.5)
    M["ichigo_mask"] = preview.toon_material("ichigo_mask", tex["mask"], alpha_clip=True, shadow=0.7)

parts = []
h = head.build_head(M["ichigo_face"]); body.rigid(h, "head"); parts.append(h)
for e in head.build_ears(M["ichigo_face"]):
    body.rigid(e, "head"); parts.append(e)
hob, cap, n = hair.build_hair(M["ichigo_hair"])
for o in (hob, cap):
    body.rigid(o, "head"); parts.append(o)
parts.append(body.build_body_skin(M["ichigo_skin"]))
parts += body.build_coat(M["ichigo_coat"], M["ichigo_coat_lining"])
parts += body.build_sleeves(M["ichigo_cloth"], M["ichigo_coat_lining"], M["ichigo_white"])
parts += body.build_hakama(M["ichigo_cloth"])
parts.append(body.build_obi(M["ichigo_white"]))
parts += body.build_hands(M["ichigo_skin"])
parts += body.build_feet(M["ichigo_white"], M["ichigo_sandal"])
if gear:
    parts += gear.build_sword(M["ichigo_sword"])
    parts += gear.build_mask(M["ichigo_mask"])

for o in parts:
    o.parent = arm
    mod = o.modifiers.new("Armature", "ARMATURE"); mod.object = arm
    if "outline" not in o.modifiers and os.environ.get("OUTLINE", "1") == "1" and not o.name.startswith(("ichigo_coat", "ichigo_mask")):
        preview.outline_modifier(o, 0.0014 if o.name.startswith(("ichigo_head", "ichigo_ear", "ichigo_hand")) else 0.0022)
        o.modifiers.move(len(o.modifiers) - 1, len(o.modifiers) - 1)
tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in parts)
print("PARTS", len(parts), "TRIS", tris)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(W, "ichigo.blend"), compress=True)
