# Test log

Run on 2026-12-18 in the build container (Linux, Blender 5.3.1 bpy, Python 3.13) with
`BPY=<bpy python> PART2=<Part2 particles dir> PART7=<Part7 sounds dir> tools/run_tests.sh`.
Local scratch paths are shortened to `<scratch>`. Nothing here was run inside Deadlock or Workshop Tools.

```
### python3 tools/tests/check_dmx.py export/models/heroes_staging/yamato_v2/ichigo_body.dmx export/models/heroes_staging/yamato_v2/ichigo_mask.dmx export/models/heroes_staging/yamato_v2/ichigo_sword.dmx
export/models/heroes_staging/yamato_v2/ichigo_body.dmx: 538 elements, 171 joints, 40845 positions, 79188 faces -> OK
export/models/heroes_staging/yamato_v2/ichigo_mask.dmx: 524 elements, 171 joints, 4480 positions, 8694 faces -> OK
export/models/heroes_staging/yamato_v2/ichigo_sword.dmx: 524 elements, 171 joints, 1004 positions, 1908 faces -> OK
### <scratch>/bvenv/bin/python tools/tests/check_dmx_skinning.py
ichigo_sword: 1004 verts  max err 0.0006 in  mean 0.00049 in
ichigo_mask: 4480 verts  max err 0.0002 in  mean 0.00014 in
ichigo_body: 40845 verts  max err 0.0005 in  mean 0.00016 in
RESULT PASS (worst 0.0006 inch)
### python3 tools/tests/check_vmdl.py export/models/heroes_staging/yamato_v2/yamato.vmdl
export/models/heroes_staging/yamato_v2/yamato.vmdl: 3 meshes, 171 bones, 12 materials -> OK
### python3 tools/tests/check_vpcf.py <scratch>/ex/68aa65dc-Yamato_Part2_VFX_Materials/particles/abilities/yamato export/particles/abilities/yamato
65/65 particle files OK, 141 colour lines changed
### python3 tools/tests/check_sounds.py <scratch>/ex/cde6d83a-Yamato_Part7_Sounds_UI/sounds export/sounds
ok   abilities/yamato/yamato_crimson_slash_cast                      1.57s peak  -1.0 dB rms  -16.5 dB 
ok   abilities/yamato/yamato_crimson_slash_hit_confirm_01            1.59s peak  -1.0 dB rms  -19.6 dB 
ok   abilities/yamato/yamato_crimson_slash_hit_confirm_02            1.59s peak  -1.0 dB rms  -18.9 dB 
ok   abilities/yamato/yamato_crimson_slash_hit_confirm_03            1.67s peak  -1.0 dB rms  -19.0 dB 
ok   abilities/yamato/yamato_flyingstrike_hit_confirm_01             1.85s peak  -1.0 dB rms  -19.6 dB 
ok   abilities/yamato/yamato_flyingstrike_hit_confirm_02             1.85s peak  -1.0 dB rms  -20.1 dB 
ok   abilities/yamato/yamato_flyingstrike_hit_confirm_03             1.85s peak  -1.0 dB rms  -19.8 dB 
ok   abilities/yamato/yamato_power_slash_hitconfirm_01               1.54s peak  -1.0 dB rms  -19.4 dB 
ok   abilities/yamato/yamato_power_slash_hitconfirm_02               1.54s peak  -1.0 dB rms  -19.1 dB 
ok   abilities/yamato/yamato_power_slash_hitconfirm_03               1.54s peak  -1.0 dB rms  -19.2 dB 
ok   abilities/yamato/a4_shadow_form/yamato_shadow_form_cast         7.71s peak  -1.0 dB rms  -14.5 dB 
ok   abilities/yamato/a4_shadow_form/yamato_shadow_form_delay        5.02s peak  -1.0 dB rms  -11.0 dB 
ok   abilities/yamato/a4_shadow_form/yamato_shadow_form_expire       4.23s peak  -1.0 dB rms  -18.3 dB 
ok   abilities/yamato/a4_shadow_form/yamato_shadow_transformation_lp  8.23s peak  -1.0 dB rms  -11.2 dB 
ok   abilities/yamato/a2_flying_strike/yamato_flying_strike_attack   3.00s peak  -1.0 dB rms  -20.7 dB 
ok   abilities/yamato/a2_flying_strike/yamato_flying_strike_cast     1.12s peak  -1.0 dB rms  -19.0 dB 
ok   abilities/yamato/a2_flying_strike/yamato_flying_strike_flying_lp  1.31s peak  -1.0 dB rms  -13.0 dB 
ok   abilities/yamato/a2_flying_strike/yamato_flying_strike_hook     1.44s peak  -1.0 dB rms  -17.7 dB 
ok   abilities/yamato/a2_flying_strike/yamato_flying_strike_projectile_lp  0.71s peak  -1.0 dB rms  -12.8 dB 
ok   abilities/yamato/a2_flying_strike/yamato_flying_strike_select   2.17s peak  -1.0 dB rms  -13.1 dB 
ok   abilities/yamato/a2_flying_strike/yamato_flying_strike_select_lp  5.64s peak  -1.0 dB rms  -11.7 dB 
ok   abilities/yamato/a2_flying_strike/yamato_flying_strike_spin     1.54s peak  -1.0 dB rms  -17.2 dB 
ok   abilities/yamato/a2_flying_strike/yamato_flying_strike_unselect  1.38s peak  -1.0 dB rms  -12.6 dB 
ok   abilities/yamato/a1_power_slash/new/yamato_power_slash_cast     2.06s peak  -1.0 dB rms  -17.5 dB 
ok   abilities/yamato/a1_power_slash/new/yamato_power_slash_cast_max  2.06s peak  -1.0 dB rms  -18.1 dB 
ok   abilities/yamato/a1_power_slash/new/yamato_power_slash_hitconfirm  1.54s peak  -1.0 dB rms  -19.5 dB 
ok   abilities/yamato/a1_power_slash/new/yamato_power_slash_powerup_tick01  1.62s peak  -1.0 dB rms  -14.0 dB 
ok   abilities/yamato/a1_power_slash/new/yamato_power_slash_powerup_tick02  1.41s peak  -1.0 dB rms  -13.4 dB 
ok   abilities/yamato/a1_power_slash/new/yamato_power_slash_powerup_tick03  2.27s peak  -1.0 dB rms  -13.7 dB 
ok   abilities/yamato/a1_power_slash/new/yamato_power_slash_select   3.03s peak  -1.0 dB rms  -13.7 dB 
ok   abilities/yamato/a1_power_slash/new/yamato_power_slash_start    2.30s peak  -1.0 dB rms  -12.6 dB 
ok   abilities/yamato/shadow_form/cast_delay_scream                  5.20s peak  -1.0 dB rms  -21.3 dB 
32/32 passed
### python3 tools/10_package.py
150 files -> dist/ichigo_yamato_content.zip (20455 KB)
### python3 tools/10_package.py --verify
150 files checked, 0 mismatches
overall: PASS
```
