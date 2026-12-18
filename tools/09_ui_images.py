"""Hero card / portrait / ability icon PNGs for the Ichigo replacement, same
file names and sizes as Yamato's (images/heroes/..., images/hud/...).

Run with Blender's Python:  ARGS="<Part7 ui_images_png dir>" python tools/09_ui_images.py
Portraits are rendered from build/ichigo.blend (posed with a Yamato idle clip,
as the game plays it); backgrounds and ability icons are drawn procedurally.
"""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
from PIL import Image, ImageDraw, ImageFilter
from ichigo import common, preview

SRC = os.environ["ARGS"]
OUT = os.path.join(common.ROOT, "export", "panorama")
CRIMSON = (174, 16, 44); GOLD = (238, 193, 72); BONE = (229, 222, 209)


def render_rgba(center, size, ang, res, elev=4.0):
    sc = bpy.context.scene
    sc.render.film_transparent = True
    cd = bpy.data.cameras.new("uic"); cd.type = "ORTHO"; cd.ortho_scale = size; cd.clip_end = 50
    co = bpy.data.objects.new("uic", cd); sc.collection.objects.link(co)
    a = math.radians(ang); e = math.radians(elev); r = 8
    co.location = (center[0] + r * math.sin(a) * math.cos(e), center[1] - r * math.cos(a) * math.cos(e), center[2] + r * math.sin(e))
    co.rotation_euler = (math.radians(90) - e, 0, a)
    sc.camera = co
    sc.render.resolution_x, sc.render.resolution_y = res
    p = os.path.join(common.WORK, "ui_tmp.png"); sc.render.filepath = p
    bpy.ops.render.render(write_still=True)
    im = Image.open(p).convert("RGBA"); im.load(); os.remove(p)
    bpy.data.objects.remove(co); bpy.data.cameras.remove(cd)
    return im


def bg(w, h, seed=0, glow=(0.5, 0.45), red=1.0):
    y, x = np.mgrid[0:h, 0:w] / max(w, h)
    rng = np.random.default_rng(seed)
    gx, gy = glow
    d = np.hypot(x - gx * w / max(w, h), y - gy * h / max(w, h))
    img = np.zeros((h, w, 3))
    img += np.array([0.035, 0.03, 0.04])
    img += np.array(CRIMSON) / 255 * red * np.exp(-(d / 0.35) ** 2)[..., None] * 0.9
    # streaks of reiatsu
    for _ in range(8):
        a = rng.uniform(-0.6, 0.6) + math.pi / 2; c, s = math.cos(a), math.sin(a)
        ox = rng.uniform(0, w / max(w, h))
        v = np.abs((x - ox) * c + (y - 0.5) * s)
        img += np.array([0.5, 0.03, 0.08]) * np.exp(-(v / rng.uniform(0.004, 0.012)) ** 2)[..., None] * rng.uniform(0.04, 0.14) * red
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).convert("RGBA")


def compose(fg, w, h, seed=0, red=1.0, outline=True):
    b = bg(w, h, seed, red=red)
    fg = fg.resize((w, h), Image.LANCZOS)
    if outline:   # dark rim + red outer glow around the figure, anime card look
        a = fg.split()[3]
        glow = Image.new("RGBA", (w, h), CRIMSON + (0,)); glow.putalpha(a.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(4)))
        b.alpha_composite(glow)
        rim = Image.new("RGBA", (w, h), (0, 0, 0, 0)); rim.putalpha(a.filter(ImageFilter.MaxFilter(3)))
        b.alpha_composite(rim)
    b.alpha_composite(fg)
    return b


def save(im, rel):
    p = os.path.join(OUT, rel); os.makedirs(os.path.dirname(p), exist_ok=True); im.save(p)
    print("ui", rel, im.size)


# ------------------------------------------------------------------ icons
def icon_canvas(n=137, s=4):
    N = n * s
    im = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    return im, ImageDraw.Draw(im), N


def icon_finish(im, n=137):
    a = im.split()[3]
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0)); sh.putalpha(a.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(6)))
    out = Image.new("RGBA", im.size, (0, 0, 0, 0)); out.alpha_composite(sh); out.alpha_composite(im)
    return out.resize((n, n), Image.LANCZOS)


def crescent(d, N, cx, cy, r, off, fill, tilt=0.0):
    m = Image.new("L", (N, N), 0); md = ImageDraw.Draw(m)
    md.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    ox, oy = off * math.cos(tilt), off * math.sin(tilt)
    md.ellipse([cx - r + ox, cy - r + oy, cx + r + ox, cy + r + oy], fill=0)
    layer = Image.new("RGBA", (N, N), fill); layer.putalpha(m)
    return layer


def icon_getsuga():
    im, d, N = icon_canvas()
    im.alpha_composite(crescent(d, N, N * 0.52, N * 0.5, N * 0.40, N * 0.17, (20, 6, 10, 255), tilt=0.5))
    im.alpha_composite(crescent(d, N, N * 0.50, N * 0.5, N * 0.36, N * 0.16, CRIMSON + (255,), tilt=0.5))
    im.alpha_composite(crescent(d, N, N * 0.48, N * 0.5, N * 0.33, N * 0.17, (255, 190, 200, 255), tilt=0.5).filter(ImageFilter.GaussianBlur(3)))
    return icon_finish(im)


def icon_shunpo():
    im, d, N = icon_canvas()
    for k in range(7):
        y = N * (0.22 + 0.09 * k); L = N * (0.25 + 0.08 * (k % 3))
        d.line([N * 0.12, y, N * 0.12 + L, y], fill=(255, 255, 255, 140 + 15 * k), width=int(N * 0.018))
    # sword streak
    d.line([N * 0.30, N * 0.80, N * 0.88, N * 0.16], fill=(15, 15, 18, 255), width=int(N * 0.06))
    d.line([N * 0.30, N * 0.80, N * 0.88, N * 0.16], fill=CRIMSON + (255,), width=int(N * 0.022))
    return icon_finish(im)


def icon_cross_slash():
    im, d, N = icon_canvas()
    for (a, b) in [((0.15, 0.2), (0.85, 0.8)), ((0.85, 0.2), (0.15, 0.8))]:
        pts = [(N * a[0], N * a[1]), (N * b[0], N * b[1])]
        d.line(pts, fill=(20, 4, 8, 255), width=int(N * 0.12))
        d.line(pts, fill=CRIMSON + (255,), width=int(N * 0.07))
        d.line(pts, fill=(255, 200, 210, 255), width=int(N * 0.02))
    return icon_finish(im)


def icon_mask():
    im, d, N = icon_canvas()
    import importlib
    vt = importlib.import_module("07_vfx_textures")
    a = vt.hollow_mask(N)
    layer = Image.new("RGBA", (N, N), BONE + (255,)); layer.putalpha(Image.fromarray((a * 255).astype(np.uint8)))
    red = Image.new("RGBA", (N, N), (0, 0, 0, 0)); rd = ImageDraw.Draw(red)
    rd.polygon([(N * 0.55, N * 0.42), (N * 0.95, N * 0.05), (N * 0.95, N * 0.42)], fill=CRIMSON + (255,))
    layer.alpha_composite(Image.composite(red, Image.new("RGBA", (N, N), (0, 0, 0, 0)), layer.split()[3]))
    im.alpha_composite(layer)
    return icon_finish(im)


# ------------------------------------------------------------------ main
bpy.ops.wm.open_mainfile(filepath=os.path.join(common.WORK, "ichigo.blend"))
preview.setup_scene()
arm = bpy.data.objects["yamato_rig"]; arm.hide_render = True
mask = [o for o in bpy.data.objects if o.name.startswith("ichigo_mask")]
face_mat = bpy.data.materials["ichigo_face"]
face_img = [n for n in face_mat.node_tree.nodes if n.type == "TEX_IMAGE"][0]
img_normal = face_img.image
img_ult = bpy.data.images.load(os.path.join(common.TEX, "ichigo_face_ult.png"))


def set_form(hollow):
    for o in mask: o.hide_render = not hollow
    face_img.image = img_ult if hollow else img_normal


preview.pose_like_game(arm, bpy.data.actions["primary_stand_idle"], 0.0)
hd = np.array(arm.matrix_world @ arm.pose.bones["head"].matrix.translation)
ch = np.array(arm.matrix_world @ arm.pose.bones["spine_2"].matrix.translation)

set_form(False)
upper = render_rgba((hd[0], hd[1], hd[2] - 0.28), 1.25, 22, (560, 760))
head = render_rgba((hd[0], hd[1], hd[2] + 0.04), 0.62, 18, (512, 512))
full = render_rgba((ch[0], ch[1], 1.45), 3.3, 22, (480, 800))
set_form(True)
upper_h = render_rgba((hd[0], hd[1], hd[2] - 0.28), 1.25, 22, (560, 760))
head_h = render_rgba((hd[0], hd[1], hd[2] + 0.04), 0.62, 18, (512, 512))

save(compose(upper, 280, 380, 1), "images/heroes/yamato_card_psd.png")
save(compose(upper_h, 280, 380, 2, red=1.4), "images/heroes/yamato_card_critical_psd.png")
save(compose(upper_h, 280, 380, 3, red=0.7), "images/heroes/yamato_card_gloat_psd.png")
save(compose(head, 128, 128, 4), "images/heroes/yamato_sm_psd.png")
save(compose(head, 128, 128, 4), "images/heroes/yamato_sm_psd_9fe8a987.png")
save(compose(head, 50, 50, 5), "images/heroes/yamato_mm_psd.png")
save(compose(full, 120, 200, 6), "images/heroes/yamato_vertical_psd.png")
big = bg(4096, 2312, 7, glow=(0.62, 0.5), red=0.8)
f2 = full.resize((int(2312 * 0.6), int(2312 * 1.0)), Image.LANCZOS)
big.alpha_composite(f2, (int(4096 * 0.55), 0))
save(big, "images/heroes/backgrounds/yamato_bg_psd.png")
save(icon_getsuga(), "images/hud/abilities/yamato/yamato_power_slash_psd.png")
save(icon_getsuga(), "images/hud/modifiers/modifier_power_slash_psd.png")
save(icon_shunpo(), "images/hud/abilities/yamato/yamato_flying_strike_psd.png")
save(icon_cross_slash(), "images/hud/abilities/yamato/yamato_crimson_slash_psd.png")
save(icon_mask(), "images/hud/abilities/yamato/yamato_blinding_steel_psd.png")
