"""Preview materials (cel-shaded, approximating Deadlock's NPR lighting) and
turntable/close-up renders with Eevee."""
import math, os
import bpy


def toon_material(name, image=None, color=(0.8, 0.8, 0.8), alpha_clip=False, shadow=0.62,
                  rim=0.25, emission=None, spec=0.0):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    s2r = nt.nodes.new("ShaderNodeShaderToRGB")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    e = ramp.color_ramp.elements
    e[0].position = 0.0; e[0].color = (shadow, shadow * 0.90, shadow * 0.95, 1)
    e[1].position = 0.30; e[1].color = (0.5 + shadow * 0.5, (0.5 + shadow * 0.5) * 0.96, 0.5 + shadow * 0.48, 1)
    e3 = ramp.color_ramp.elements.new(0.52); e3.color = (1, 1, 1, 1)
    nt.links.new(diff.outputs[0], s2r.inputs[0])
    nt.links.new(s2r.outputs[0], ramp.inputs[0])
    if image:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(image, check_existing=True)
        tex.interpolation = "Cubic"
        base = tex.outputs[0]
    else:
        rgb = nt.nodes.new("ShaderNodeRGB"); rgb.outputs[0].default_value = (*color, 1)
        base = rgb.outputs[0]
    mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
    mul.inputs[0].default_value = 1.0
    nt.links.new(base, mul.inputs[6]); nt.links.new(ramp.outputs[0], mul.inputs[7])
    # fresnel rim light
    lw = nt.nodes.new("ShaderNodeLayerWeight"); lw.inputs[0].default_value = 0.12
    rr = nt.nodes.new("ShaderNodeValToRGB"); rr.color_ramp.interpolation = "CONSTANT"
    rr.color_ramp.elements[0].color = (0, 0, 0, 1); rr.color_ramp.elements[1].position = 0.55
    rr.color_ramp.elements[1].color = (rim, rim, rim, 1)
    nt.links.new(lw.outputs[1], rr.inputs[0])
    add = nt.nodes.new("ShaderNodeMix"); add.data_type = "RGBA"; add.blend_type = "ADD"; add.inputs[0].default_value = 1.0
    nt.links.new(mul.outputs[2], add.inputs[6]); nt.links.new(rr.outputs[0], add.inputs[7])
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(add.outputs[2], em.inputs[0])
    shader = em.outputs[0]
    if emission is not None:
        em2 = nt.nodes.new("ShaderNodeEmission"); em2.inputs[0].default_value = (*emission[:3], 1); em2.inputs[1].default_value = emission[3]
        addsh = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(shader, addsh.inputs[0]); nt.links.new(em2.outputs[0], addsh.inputs[1]); shader = addsh.outputs[0]
    if image and alpha_clip:
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        gt = nt.nodes.new("ShaderNodeMath"); gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = 0.5
        nt.links.new(tex.outputs[1], gt.inputs[0])
        nt.links.new(gt.outputs[0], mix.inputs[0]); nt.links.new(tr.outputs[0], mix.inputs[1]); nt.links.new(shader, mix.inputs[2])
        shader = mix.outputs[0]
        try:
            m.surface_render_method = "DITHERED"
        except Exception:
            pass
    nt.links.new(shader, out.inputs[0])
    m.use_backface_culling = False
    return m


def outline_modifier(ob, thickness=0.0022, mat=None):
    """Inverted-hull outline (preview only; in-game use the NPR outline)."""
    if mat is None:
        mat = bpy.data.materials.get("_outline")
        if mat is None:
            mat = bpy.data.materials.new("_outline"); mat.use_nodes = True
            nt = mat.node_tree; nt.nodes.clear()
            o = nt.nodes.new("ShaderNodeOutputMaterial")
            g = nt.nodes.new("ShaderNodeNewGeometry")
            em = nt.nodes.new("ShaderNodeEmission"); em.inputs[0].default_value = (0.03, 0.02, 0.02, 1)
            tr = nt.nodes.new("ShaderNodeBsdfTransparent")
            mx = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(g.outputs["Backfacing"], mx.inputs[0])
            nt.links.new(em.outputs[0], mx.inputs[1]); nt.links.new(tr.outputs[0], mx.inputs[2])
            nt.links.new(mx.outputs[0], o.inputs[0])
            mat.use_backface_culling = True
    ob.data.materials.append(mat)
    mod = ob.modifiers.new("outline", "SOLIDIFY")
    mod.thickness = thickness; mod.offset = 1.0; mod.use_flip_normals = True
    mod.material_offset = len(ob.data.materials) - 1
    mod.use_rim = False
    return mod


def setup_scene(bg=(0.16, 0.15, 0.17)):
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE"
    w = bpy.data.worlds.get("pv") or bpy.data.worlds.new("pv"); sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (*bg, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    if "pv_sun" not in bpy.data.objects:
        L = bpy.data.lights.new("pv_sun", "SUN"); L.energy = 3.2; L.angle = 0.05
        lo = bpy.data.objects.new("pv_sun", L); sc.collection.objects.link(lo)
        lo.rotation_euler = (math.radians(48), math.radians(10), math.radians(-38))
    sc.view_settings.view_transform = "Standard"
    try:
        sc.eevee.taa_render_samples = 16
    except Exception:
        pass
    sc.render.film_transparent = False
    return sc


def shoot(path, center, size, angles, res=(800, 800), elev=0.0):
    """Orthographic shots around the vertical axis through center; tiles side by side."""
    from PIL import Image
    sc = bpy.context.scene
    ims = []
    for i, ang in enumerate(angles):
        cd = bpy.data.cameras.new("pvc"); cd.type = "ORTHO"; cd.ortho_scale = size
        cd.clip_start = 0.01; cd.clip_end = 50
        co = bpy.data.objects.new("pvc", cd); sc.collection.objects.link(co)
        a = math.radians(ang); e = math.radians(elev); r = 8
        co.location = (center[0] + r * math.sin(a) * math.cos(e), center[1] - r * math.cos(a) * math.cos(e), center[2] + r * math.sin(e))
        co.rotation_euler = (math.radians(90) - e, 0, a)
        sc.camera = co
        sc.render.resolution_x, sc.render.resolution_y = res
        p = path.replace(".png", f"_{i}.png"); sc.render.filepath = p
        bpy.ops.render.render(write_still=True)
        ims.append(Image.open(p).convert("RGB"))
        bpy.data.objects.remove(co); bpy.data.cameras.remove(cd)
        os.remove(p)
    W = Image.new("RGB", (res[0] * len(ims), res[1]))
    for i, im in enumerate(ims):
        W.paste(im, (res[0] * i, 0))
    W.save(path)
    return path
