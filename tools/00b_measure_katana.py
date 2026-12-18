"""Measure the reference katana's axis/grip in the weapon_hand_R bone frame so
our own sword can be placed identically (only numbers are kept, no mesh).
ARGS="<yamato GLB>|<out json>" """
import bpy, os, json
import numpy as np
src, out = os.environ["ARGS"].split("|")
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src, bone_heuristic="BLENDER")
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
arm.animation_data.action = None
for pb in arm.pose.bones: pb.matrix_basis.identity()
bpy.context.view_layer.update()
k = bpy.data.objects["yamato.katana"]
M = np.array(arm.matrix_world @ arm.data.bones["weapon_hand_R"].matrix_local)
V = np.array([k.matrix_world @ v.co for v in k.data.vertices])
L = (np.linalg.inv(M) @ np.c_[V, np.ones(len(V))].T).T[:, :3]
c = L.mean(0); X = L - c
w, e = np.linalg.eigh(X.T @ X)
ax = e[:, 2]; ax2 = e[:, 1]
proj = X @ ax
# orient axis toward the tip (the long thin side away from the bone origin)
if abs(proj.min() - (-c @ ax)) < abs(proj.max() - (-c @ ax)):
    pass
o_proj = -c @ ax                       # bone origin position along the axis
if proj.max() - o_proj < o_proj - proj.min():
    ax = -ax; ax2 = -ax2; proj = -proj; o_proj = -o_proj
res = dict(center=c.tolist(), axis=ax.tolist(), axis2=ax2.tolist(), min=float(proj.min()), max=float(proj.max()),
           origin_along=float(o_proj), dist_origin_to_axis=float(np.linalg.norm(-c - ax * (-c @ ax))))
# width profile along axis to find the guard (widest short section)
bins = np.linspace(proj.min(), proj.max(), 60)
wid = [float(np.ptp(X[(proj >= bins[i]) & (proj < bins[i + 1])] @ ax2)) if ((proj >= bins[i]) & (proj < bins[i + 1])).sum() > 3 else 0 for i in range(59)]
res["width_profile"] = wid; res["bins"] = bins.tolist()
json.dump(res, open(out, "w"), indent=1)
print("KATANA", json.dumps({k: v for k, v in res.items() if k not in ("width_profile", "bins")}))
print("WIDTHS", [round(x, 3) for x in wid])
