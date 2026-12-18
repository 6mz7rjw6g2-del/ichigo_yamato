"""Generate the Source 2 model + materials for the Ichigo replacement.

Plain Python (numpy + Pillow):
  python tools/05_make_vmdl_vmat.py <path to Yamato's yamato.vmdl from the Part 1 pack>

* yamato.vmdl: Yamato's own vmdl with ONLY the mesh-related nodes replaced
  (RenderMeshList, BodyGroupList, LODGroupList, MaterialGroupList). Skeleton,
  animations, anim events, hitboxes, attachments, cloth and physics stay as
  they are, so gameplay is unchanged.
* materials/*.vmat in the same style as Yamato's (pbr.vfx + NPR lighting),
  textures copied next to them.
* Hollow mask: its default material is fully transparent; the "shadow"
  material group (used by Shadow Transformation) swaps in the visible mask
  and the hollowfied face (black sclera, gold iris).
"""
import os, re, sys, shutil
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "export", "models", "heroes_staging", "yamato_v2")
MDIR = "models/heroes_staging/yamato_v2/materials"
TEX = os.path.join(ROOT, "source", "textures")

MESHES = ["ichigo_body", "ichigo_sword", "ichigo_mask"]

# material -> (texture, alpha?, npr outline?)
MATS = {
    "ichigo_face": ("ichigo_face", False, True),
    "ichigo_face_ult": ("ichigo_face_ult", False, True),
    "ichigo_skin": ("ichigo_skin", False, True),
    "ichigo_hair": ("ichigo_hair", False, True),
    "ichigo_coat": ("ichigo_coat", True, True),
    "ichigo_coat_lining": ("ichigo_lining", True, False),
    "ichigo_cloth": ("ichigo_cloth", False, True),
    "ichigo_white": ("ichigo_white", False, True),
    "ichigo_sandal": ("ichigo_sandal", False, True),
    "ichigo_sword": ("ichigo_sword", False, True),
    "ichigo_mask": ("ichigo_mask", True, True),
    "ichigo_mask_hidden": ("ichigo_transparent", True, False),
}
SHADOW_REMAPS = [("ichigo_face", "ichigo_face_ult"), ("ichigo_mask_hidden", "ichigo_mask")]

VMAT = """"Layer0"
{{
	"shader"	"pbr.vfx"
	"F_ALPHA_TEST"	"1"
	"F_DISABLE_NPR_OUTLINE"	"{no_outline}"
	"F_RENDER_BACKFACES"	"1"
	"F_USE_NPR_LIGHTING"	"1"
	"g_bMaskColorTint1"	"1"
	"g_bMaskVertexColorTint1"	"1"
	"g_nScaleTexCoord2UByModelScaleAxis"	"0"
	"g_nScaleTexCoord2UByModelScaleOrigin"	"0"
	"g_nScaleTexCoord2VByModelScaleAxis"	"0"
	"g_nScaleTexCoord2VByModelScaleOrigin"	"2"
	"g_nScaleTexCoordUByModelScaleAxis"	"0"
	"g_nScaleTexCoordUByModelScaleOrigin"	"0"
	"g_nScaleTexCoordVByModelScaleAxis"	"0"
	"g_nScaleTexCoordVByModelScaleOrigin"	"2"
	"g_nTextureColorTintMode1"	"0"
	"g_flAlbedoScrollQuantize1"	"0.0"
	"g_flAlphaAnglePower1"	"0.0"
	"g_flAlphaBoostDistance"	"20000.0"
	"g_flAlphaBoostStrength"	"3.0"
	"g_flAlphaTestReference1"	"0.5"
	"g_flNormalAndRoughnessScrollQuantize1"	"0.0"
	"g_fVertexColorStrength1"	"1.0"
	"g_vAlbedoContrastSaturationBrightness1"	"[1.0 1.0 1.0 0.0]"
	"g_vAlbedoScrollSpeed1"	"[0.0 0.0 0.0 0.0]"
	"g_vColorTint1"	"[1.0 1.0 1.0 0.0]"
	"g_vNormalAndRoughnessScrollSpeed1"	"[0.0 0.0 0.0 0.0]"
	"TextureNprTramsissiveColor1"	"[0.0 0.0 0.0 0.0]"
	"TextureRimLightMask1"	"[0.0 0.0 0.0 0.0]"
	"TextureAmbientOcclusion"	"materials/default/default_ao_tga_559f1ac6_AmbientOcclusion.png"
	"TextureColor"	"{mdir}/{tex}.png"
{translucency}	"TextureMetalness"	"materials/default/default_metal_tga_9e174e3d_Metalness.png"
	"TextureNormalRoughness"	"materials/default/default_normal_tga_7be61377_NormalRoughness.png"
	"TextureNprOutlineMask"	"materials/default/default_mask_tga_344101f8_NprOutlineMask.png"
	"TextureNprTransmissiveColor"	"materials/default/default_black_mask_tga_e7be3cc_NprTransmissiveColor.png"
	"TextureSelfIllumMask"	"materials/default/default_mask_tga_344101f8_SelfIllumMask.png"
	"TextureTintMaskRimLightMask"	"materials/default/default_mask_tga_8d0774e6_TintMaskRimLightMask.png"
}}
"""


def block_span(lines, cls):
    """Line span [start, end] of the node whose _class is cls (opening '{' .. closing '},')."""
    i = next(k for k, l in enumerate(lines) if l.strip() == f'_class = "{cls}"')
    start = i - 1
    assert lines[start].strip() == "{"
    depth = 0
    for k in range(start, len(lines)):
        depth += lines[k].count("{") - lines[k].count("}")
        if depth == 0:
            return start, k
    raise ValueError(cls)


def kv_list(items, ind):
    t = "\t" * ind
    if not items:
        return "[  ]"
    return "\n" + t + "[\n" + "".join(f'{t}\t"{x}",\n' for x in items) + t + "]"


def render_mesh_list(ind):
    t = "\t" * ind
    ch = "".join(f'{t}\t\t{{\n{t}\t\t\t_class = "RenderMeshFile"\n{t}\t\t\tname = "{m}"\n'
                 f'{t}\t\t\tfilename = "models/heroes_staging/yamato_v2/{m}.dmx"\n{t}\t\t}},\n' for m in MESHES)
    return (f'{t}{{\n{t}\t_class = "RenderMeshList"\n{t}\tchildren = \n{t}\t[\n{ch}{t}\t]\n{t}}},')


def body_group_list(ind):
    t = "\t" * ind

    def choice(name, meshes):
        return (f'{t}\t\t\t\t{{\n{t}\t\t\t\t\t_class = "BodyGroupChoice"\n{t}\t\t\t\t\tname = "{name}"\n'
                f'{t}\t\t\t\t\tmeshes = {kv_list(meshes, ind + 5)}\n{t}\t\t\t\t}},\n')

    def group(name, choices):
        return (f'{t}\t\t{{\n{t}\t\t\t_class = "BodyGroup"\n{t}\t\t\tname = "{name}"\n{t}\t\t\tchildren = \n{t}\t\t\t[\n'
                + "".join(choice(*c) for c in choices) + f'{t}\t\t\t]\n{t}\t\t}},\n')
    # "swords": short_inHand = sword drawn; both_sheathed = Yamato's sheathed state (Tensa Zangetsu has no sheath)
    return (f'{t}{{\n{t}\t_class = "BodyGroupList"\n{t}\tchildren = \n{t}\t[\n'
            + group("Body", [("yamato_model", ["ichigo_body", "ichigo_mask"])])
            + group("swords", [("short_inHand", ["ichigo_sword"]), ("both_sheathed", [])])
            + f'{t}\t]\n{t}}},')


def lod_group_list(ind):
    t = "\t" * ind
    refs = "".join(f'{t}\t\t\t\t{{\n{t}\t\t\t\t\tmesh_name = "{m}"\n{t}\t\t\t\t}},\n' for m in MESHES)
    return (f'{t}{{\n{t}\t_class = "LODGroupList"\n{t}\tchildren = \n{t}\t[\n{t}\t\t{{\n{t}\t\t\t_class = "LODGroup"\n'
            f'{t}\t\t\tswitch_threshold = 0.0\n{t}\t\t\tmesh_references = \n{t}\t\t\t[\n{refs}{t}\t\t\t]\n{t}\t\t}},\n{t}\t]\n{t}}},')


def material_group_list(ind):
    t = "\t" * ind
    rem = "".join(f'{t}\t\t\t\t{{\n{t}\t\t\t\t\t_class = "BaseMaterialRemap"\n{t}\t\t\t\t\tfrom = "{MDIR}/{a}.vmat"\n'
                  f'{t}\t\t\t\t\tto = "{MDIR}/{b}.vmat"\n{t}\t\t\t\t}},\n' for a, b in SHADOW_REMAPS)
    return (f'{t}{{\n{t}\t_class = "MaterialGroupList"\n{t}\tchildren = \n{t}\t[\n'
            f'{t}\t\t{{\n{t}\t\t\t_class = "DefaultMaterialGroup"\n{t}\t\t\tname = "default"\n{t}\t\t\tremaps = [  ]\n{t}\t\t}},\n'
            f'{t}\t\t{{\n{t}\t\t\t_class = "MaterialGroup"\n{t}\t\t\tname = "shadow"\n{t}\t\t\tremaps = \n{t}\t\t\t[\n{rem}{t}\t\t\t]\n{t}\t\t}},\n'
            f'{t}\t]\n{t}}},')


def make_vmdl(src):
    lines = open(src, encoding="utf-8").read().split("\n")
    for cls, fn in [("RenderMeshList", render_mesh_list), ("BodyGroupList", body_group_list),
                    ("LODGroupList", lod_group_list), ("MaterialGroupList", material_group_list)]:
        a, b = block_span(lines, cls)
        ind = len(lines[a]) - len(lines[a].lstrip("\t"))
        lines[a:b + 1] = fn(ind).split("\n")
    txt = "\n".join(lines)
    assert txt.count("{") == txt.count("}") and txt.count("[") == txt.count("]"), "unbalanced vmdl"
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "yamato.vmdl"), "w", encoding="utf-8", newline="\n").write(txt)
    left = [m for m in re.findall(r'"([^"]*acheron[^"]*\.dmx)"', txt) if "_v4_fix_" in m and "anim" not in m]
    print("vmdl written;", txt.count('_class = "AnimFile"'), "AnimFile nodes kept;",
          len(set(re.findall(r'source_filename = "([^"]+)"', txt))), "animation sources referenced")


def make_materials():
    md = os.path.join(OUT, "materials")
    os.makedirs(md, exist_ok=True)
    Image.fromarray(np.zeros((4, 4, 4), np.uint8)).save(os.path.join(md, "ichigo_transparent.png"))
    for name, (tex, alpha, outline) in MATS.items():
        if tex != "ichigo_transparent":
            shutil.copy(os.path.join(TEX, tex + ".png"), os.path.join(md, tex + ".png"))
        trans = ""
        if alpha:   # also provide the alpha as a separate translucency mask
            im = Image.open(os.path.join(md, tex + ".png")).convert("RGBA")
            Image.fromarray(np.array(im)[..., 3]).save(os.path.join(md, tex + "_trans.png"))
            trans = f'\t"TextureTranslucency"\t"{MDIR}/{tex}_trans.png"\n'
        open(os.path.join(md, name + ".vmat"), "w", newline="\n").write(
            VMAT.format(no_outline="0" if outline else "1", mdir=MDIR, tex=tex, translucency=trans))
    print(len(MATS), "materials written")


if __name__ == "__main__":
    make_vmdl(sys.argv[1])
    make_materials()
