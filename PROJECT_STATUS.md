# PROJECT_STATUS — Ichigo (Bankai) for Yamato

Last update: 2026-12-18 · branch `claude/tender-keller-noivp6`

## Summary

| Area | State |
|---|---|
| Model: head, face, hair, body, coat, hakama, obi, hands, tabi/waraji | **done** (procedural, ~79k tris + sword 1.9k + mask 8.7k) |
| Tensa Zangetsu (manji guard, red-diamond grip, broken chain) | **done**, rigid on `weapon_hand_R` |
| Hollow mask, shown only in Shadow Transformation | **done** via the `shadow` material group |
| Skinning to Yamato's 171-bone rig + cloth bones (Skirt1-4) | **done**, checked in Yamato clips (see tests) |
| DMX export + vmdl + 12 vmat | **done**, offline-checked; **not compiled** (no Workshop Tools here) |
| Ability VFX (Getsuga/Shunpo/Reiatsu/Hollowfication look) | **partly**: recolour of all 65 particles + original emblem/crescent/burst textures; new particle *shapes* (crescent wave, afterimages) not authored |
| Original sounds (32) | **done**, synthesised, same names/lengths; listening not possible here |
| UI: cards, portraits, icons, background | **done** (rendered from the model) |
| In-game test | **not done**: no Deadlock / Workshop Tools in this environment |

## Audit of the environment (step 1 of the brief)

- Linux cloud container, no GPU, no Windows, **no Deadlock, no Workshop Tools, no Source 2 Viewer**. So no compile, no VPK, no in-game test is possible here.
- Blender 5.3.1 as the Python module `bpy`, with Eevee (software GL, Mesa llvmpipe) for renders. Python 3.13, numpy 2.5, Pillow 13. ffmpeg 6.1.
- Inputs from the user: Yamato reference Parts 1–7, `Cinder.glb`, `Ichigo_Concept_Pack.zip` (BRIEF, START_PROMPT, two concept sheets), and 16 reference images.
- `Cinder.glb` (the earlier attempt): a Three.js export with a custom 45-bone rig and 21 custom animations, not Yamato's skeleton, so the game cannot use it. The head was flat with a bald top ("roblox head"). Replaced entirely. Renders are in `docs/previews/before_cinder_*.png`.

## Mapping: visual element → replacement mechanism → limits

| Visual element | Mechanism | Dependency | Limitation |
|---|---|---|---|
| Body, face, hair, outfit | `RenderMeshList` in Yamato's vmdl → `ichigo_body.dmx` | ModelDoc compile | bind pose is our A-pose (normal for Source 2; verified numerically) |
| Sword | body group `swords/short_inHand` → `ichigo_sword.dmx` | same | `both_sheathed` shows nothing (Tensa Zangetsu has no sheath) |
| Hollow mask in ult only | mask mesh always present; default material `ichigo_mask_hidden` (alpha 0); `shadow` group → `ichigo_mask` | game switching the `shadow` group, as it does for Yamato | no mask-forming animation; it appears and disappears with the material switch |
| Hollow eyes in ult | `shadow` group: `ichigo_face` → `ichigo_face_ult` | same | — |
| Ability VFX colour | recoloured `.vpcf` (colour literals only) | Particle compile | shapes, timing and size are Yamato's, so no new crescent-wave mesh or afterimages |
| Ult emblem, buff symbol, hit burst | original PNGs with the same names | material/texture compile | — |
| Sounds | same names under `sounds/abilities/yamato/` (.wav) | vsnd compile | soundevent volumes/mixing unchanged |
| Hero cards/icons | same names under `panorama/images/` | panorama compile | `yamato_blinding_steel_psd` gets the mask icon (the pack had no Shadow Transformation icon) |
| Animations | Yamato's 350 clips, unchanged | **the decompiled `yamato_acheron_v4_fix_*.dmx` animation files, which the user must supply** (see README, install step 1) | brief items that need new motion (hand to face for the mask, afterimages) are not possible without new animations, which would mean changing the anim graph |

## Work log

1. Imported Yamato's GLB, kept only the rig and the 350 actions. Built a clean symmetric A-pose rest rig (`01_make_apose.py`).
2. Head: analytic super-ellipse surface with sculpted features (brow ridge, nose, cheekbones, lips, chin). The face is painted in metric front-view space through the exact UV map (2048²): scowl brows, sharp upper lids, brown iris. A second "ult" face has a black sclera, gold iris and slit pupil. Ears. Hair: 92 tapered spikes in rows plus bangs and sideburns, painted gradient.
3. Body and outfit: neck and chest skin, long coat (V-neck, split skirt, tattered red-scorched hem, red lining), flared sleeves with white inner cuff, pleated hakama, obi with bow, hands with finger tubes, tabi + waraji. Custom weights: coat sides and back ride Yamato's Skirt1-4 cloth chains, the front follows the legs.
4. Sword + mask (`gear.py`), measured against Yamato's katana frame so it sits in the hand.
5. **Found and fixed a preview bug**: Blender actions are deltas from the rest pose, but Source 2 clips are absolute. With our A-pose rest the first animation renders were wrong by up to 65°. `preview.pose_like_game` now converts per bone, and matches Yamato's own rig within 0.00002 m and 0.19°.
6. Exported DMX with Source axes and units **derived from Yamato's vmdl Skeleton**: Blender (x, y, z) → Source (−y, x, z) × 39.37. All 171 bone frames match the vmdl frames after that axis change (fit error 0.0003 in).
7. Generated the vmdl (only mesh nodes replaced) and vmats, recoloured the particles, made the VFX textures, sounds, UI, docs and package.

## Tests that WERE run (all offline; full output in `docs/TEST_LOG.md`)

| Test | Result |
|---|---|
| `check_dmx.py`: DMX parses, every element reference resolves, 171 joints, weights sum to 1, indices in range | PASS (3/3 files) |
| `check_dmx_skinning.py`: our own Source-space skinning of the DMX under a Yamato clip (`primary_shoot_02` frame 8) vs Blender's deformation | PASS, max error 0.0006 inch |
| `check_vmdl.py`: brackets balanced, mesh files exist, body-group/LOD names exist, every material used has a vmat and its textures exist, DMX joints == vmdl Skeleton bones, attachment/weight-list bones exist | PASS |
| `check_vpcf.py`: only colour lines changed, structure identical, no violet energy colours left | PASS (65/65) |
| `check_sounds.py`: duration equals the original's (±20 ms), no clipping, not silent, loops join without a jump | PASS (32/32) |
| `10_package.py --verify`: zip contents match the SHA-256 manifest | PASS (150 files) |
| Visual checks in Blender, rendered with game-accurate posing: idle, primary shoot, sprint, jump start, melee heavy | done; renders in `docs/previews/` |

## Tests that were NOT run (be aware)

- **ModelDoc compile, material/particle/sound compile, VPK packing, and anything in the game.** None of the brief's acceptance checks that need the game (stand, run, jump, turn, shoot, reload, light/heavy melee, parry, death, ult on/re-cast/expire/death) were checked in Deadlock. They were checked only as far as the renders above go.
- Listening to the sounds (they are checked numerically only).
- The NPR outline and lighting of the real shader. Previews use an Eevee toon approximation.

## Known risks (most likely first)

1. **Animation DMX files missing**: the vmdl references `yamato_acheron_v4_fix_*.dmx` for all 350 clips. They must come from a Source 2 Viewer decompile of Yamato (not included in the packs).
2. **DMX details I could not verify against ModelDoc**: the vertex-data names (`position$0`, `normal$0`, `texcoord$0`, `blendweights$0`, `blendindices$0`), `flipVCoordinates = 1`, and material paths written as `models/.../materials/<name>.vmat`.
   - If textures appear upside down, set `flipVCoordinates` to 0 in `04_export_dmx.py`.
   - If materials are missing, change `mtlName` to the bare material name.
3. **Axis/scale**: derived from Yamato's own skeleton, so it should be right. If the model is rotated or scaled anyway, the constants `CM` and `INCH` in `04_export_dmx.py` are the only place to change.
4. **Alpha for the coat cut-outs and the hidden mask**: the vmats set `F_ALPHA_TEST 1` and also give a `TextureTranslucency`. If `pbr.vfx` ignores both, the hidden mask could show outside the ult. Fallback: put the mask in a body group and accept it is always visible, or open the material in the Material Editor and pick the alpha source.
5. `F_DISABLE_NPR_OUTLINE 0` (outline on) for most materials, unlike Yamato's (1). If the outline looks bad, set it back to 1 in `05_make_vmdl_vmat.py`.

6. **Where the base files come from.** `yamato.vmdl` and the 65 `.vpcf` are the files from the user's Part 1/2 packs. Those packs are a decompile of the third-party "Acheron for Yamato" mod: the vmdl's anim paths say `acheron`, and the particles carry that mod's violet palette.
   - Only the mesh nodes and the colour literals were changed.
   - For the cleanest result, run `05_make_vmdl_vmat.py` and `06_recolor_vfx.py` on Yamato's **original** vmdl/particles from your own Source 2 Viewer decompile. Both scripts accept any source path.

## Acceptance checklist (BRIEF.md)

- [~] Readable at distance and close up: yes in renders; not seen in game.
- [~] No missing materials, no broken skeleton, correct scale, sword in the hand: checked offline (vmdl/DMX checks and skinning test); not in game.
- [ ] Stand/run/jump/turn/shoot/reload/melee/parry/death in game: **not tested** (no game). Idle, shoot, sprint, jump and melee were checked in Blender with game-accurate posing.
- [~] Effects 1–4 distinct and matching real direction/timing: timings and shapes are Yamato's (so they match by construction); only the colours and textures changed. Not seen in game.
- [ ] Ult mask on/off, re-cast, expiry, death: mechanism in place (material group); **not tested** in game.
- [x] No gameplay change: only mesh, material, colour, texture, sound and image data changed; the vmdl's gameplay nodes are kept byte-for-byte.
- [x] Before/after renders saved (`docs/previews/`), build commands documented, list of limitations kept (this file).
- [x] Build, install and uninstall steps documented; the package is verified against its manifest.
