"""Consistency checks for the generated vmdl/vmat set (no Valve tools needed):
bracket balance, mesh files exist, body group / LOD names exist, every material
used by the DMX meshes and by the shadow remaps has a .vmat, every texture a
.vmat points at (in models/heroes_staging/yamato_v2) exists, DMX joints match
the vmdl Skeleton bones exactly, attachments/cloth reference existing bones.
Usage: python tools/tests/check_vmdl.py export/models/heroes_staging/yamato_v2/yamato.vmdl"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_dmx import parse
vm = sys.argv[1]; txt = open(vm).read()
EXP = os.path.normpath(os.path.join(os.path.dirname(vm), "..", "..", ".."))
errs = []
def ok(c, m):
    if not c: errs.append(m)
ok(txt.count("{") == txt.count("}") and txt.count("[") == txt.count("]"), "unbalanced brackets")
meshes = dict(re.findall(r'_class = "RenderMeshFile"\s*name = "([^"]+)"\s*filename = "([^"]+)"', txt))
for n, f in meshes.items():
    ok(os.path.exists(os.path.join(EXP, f)), f"mesh file missing {f}")
for block in re.findall(r"meshes = \s*\[([^\]]*)\]", txt):
    for n in re.findall(r'"([^"]+)"', block): ok(n in meshes, f"body group mesh {n} not in RenderMeshList")
for n in re.findall(r'mesh_name = "([^"]+)"', txt): ok(n in meshes, f"LOD mesh {n} not in RenderMeshList")
skel = txt[txt.index('_class = "Skeleton"'):]
skel = skel[: skel.index('_class = "AnimationList"')] if '_class = "AnimationList"' in skel else skel
bones = set(re.findall(r'_class = "Bone"\s*name = "([^"]+)"', txt))
used_mats = set()
for n, f in meshes.items():
    E = parse(open(os.path.join(EXP, f)).read())
    joints = {e["name"][1] for e in E.values() if e["_class"] == "DmeJoint"}
    ok(joints == bones, f"{n}: DMX joints differ from vmdl bones: {sorted(joints ^ bones)[:5]}")
    used_mats |= {e["mtlName"][1] for e in E.values() if e["_class"] == "DmeMaterial"}
used_mats |= set(re.findall(r'(?:from|to) = "([^"]+\.vmat)"', txt))
for m in sorted(used_mats):
    p = os.path.join(EXP, m); ok(os.path.exists(p), f"material missing {m}")
    if os.path.exists(p):
        for t in re.findall(r'"(models/heroes_staging/yamato_v2/[^"]+\.png)"', open(p).read()):
            ok(os.path.exists(os.path.join(EXP, t)), f"{m}: texture missing {t}")
for b in re.findall(r'parent_bone = "([^"]+)"', txt): ok(b in bones, f"attachment bone {b} missing")
for b in re.findall(r'\bbone = "([^"]+)"', txt): ok(b in bones, f"bone reference {b} missing")
print(f"{vm}: {len(meshes)} meshes, {len(bones)} bones, {len(used_mats)} materials -> " + ("OK" if not errs else "ERRORS"))
for e in sorted(set(errs))[:30]: print("   ", e)
sys.exit(1 if errs else 0)
