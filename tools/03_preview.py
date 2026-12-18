"""Render preview sheets of build/ichigo.blend.
ARGS="<out.png>|<mode>" mode: full | face | action:<name>:<frame>"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
from ichigo import common, preview
out, mode = os.environ["ARGS"].split("|")
bpy.ops.wm.open_mainfile(filepath=os.path.join(common.WORK, "ichigo.blend"))
preview.setup_scene()
arm = bpy.data.objects["yamato_rig"]; arm.hide_render = True
hide = os.environ.get("HIDE", "")
for o in bpy.data.objects:
    if hide and any(o.name.startswith(h) for h in hide.split(",")):
        o.hide_render = True
if mode == "full":
    preview.shoot(out, (0, 0, 1.5), 3.2, [0, 35, 90, 180], res=(700, 1000))
elif mode == "face":
    preview.shoot(out, (0, -0.1, 2.75), 0.62, [0, 30, 75], res=(800, 800))
elif mode.startswith("action"):
    _, act, frames = mode.split(":")
    from PIL import Image
    ims = []
    for f in frames.split(","):
        if act != "rest":   # absolute transforms, as the game plays them
            preview.pose_like_game(arm, bpy.data.actions[act], float(f))
        p = out.replace(".png", f"_f{f}.png")
        preview.shoot(p, (0, -0.3, 1.5), 3.6, [float(os.environ.get("ANG", "30"))], res=(700, 900))
        ims.append(Image.open(p)); os.remove(p)
    W = Image.new("RGB", (700 * len(ims), 900))
    for i, im in enumerate(ims): W.paste(im, (700 * i, 0))
    W.save(out)
