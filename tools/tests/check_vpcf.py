"""Recoloured particles: only colour literals differ from the source, structure
is identical, and no violet/blue energy colour (hue 200-320 deg, sat > 0.3) is left.
Usage: python tools/tests/check_vpcf.py <source vpcf dir> <recoloured dir>"""
import colorsys, os, re, sys
src, dst = sys.argv[1:3]
COL = re.compile(r"\bm_\w*Color\w*\s*=\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)")
bad = n = changed = 0
for f in sorted(os.listdir(dst)):
    a = open(os.path.join(src, f)).read().split("\n"); b = open(os.path.join(dst, f)).read().split("\n")
    errs = []
    if len(a) != len(b): errs.append("line count differs")
    for la, lb in zip(a, b):
        if la != lb:
            changed += 1
            if not COL.search(la): errs.append(f"non-colour line changed: {la.strip()[:60]}")
    for m in COL.finditer("\n".join(b)):
        h, s, v = colorsys.rgb_to_hsv(*(int(x) / 255 for x in m.groups()))
        if 200 <= h * 360 <= 320 and s > 0.3 and v > 0.1: errs.append(f"violet colour left {m.groups()}")
    n += 1; bad += bool(errs)
    for e in errs[:3]: print(f"FAIL {f}: {e}")
print(f"{n - bad}/{n} particle files OK, {changed} colour lines changed")
sys.exit(1 if bad else 0)
