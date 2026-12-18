"""Recolour Yamato's ability particles (.vpcf, KV3 text) to Ichigo's palette.

  python tools/06_recolor_vfx.py <dir with yamato_*.vpcf> <out dir>

Only colour literals are changed (m_Color, m_LiteralColor, m_ConstantColor,
m_ColorMin/Max/Fade, gradient stops). Timings, sizes, emitters, control
points: untouched, so ability readability and gameplay stay the same.

Mapping (concept brief palette): violet/blue energy -> Getsuga crimson
(#AE102C family, hue ~350 deg), bright tints -> hot pinkish white so additive
cores still read, dark tints -> black-red (the Getsuga "black core"). Neutral
greys/whites/blacks are kept.
"""
import colorsys, os, re, sys

KEYS = r"m_(?:Color|LiteralColor|ConstantColor|ColorMin|ColorMax|ColorFade|Color1|Color2|TintColor)"
PAT = re.compile(r"(\b" + KEYS + r"\s*=\s*\[\s*)(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(\s*(?:,\s*\d+\s*)?\])")
TARGET_H = 350 / 360.0


def remap(r, g, b):
    h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
    if s < 0.15 or v < 0.04:
        return r, g, b                       # neutral: keep
    deg = h * 360
    if 190 <= deg <= 320 or deg < 25 or deg > 325:   # violet/blue/red energy -> crimson
        h2 = TARGET_H
    else:
        return r, g, b                       # other hues (rare): keep
    if v > 0.85 and s < 0.45:                # bright tint core -> hot pink-white
        s2, v2 = 0.38, 1.0
    elif v < 0.35:                           # dark tints -> black-red
        s2, v2 = 0.92, v * 0.75
    else:
        s2, v2 = min(1.0, max(s, 0.82)), v * 0.9
    R, G, B = colorsys.hsv_to_rgb(h2, s2, v2)
    return round(R * 255), round(G * 255), round(B * 255)


def recolor_text(txt):
    n = [0]

    def sub(m):
        r, g, b = map(int, m.group(2, 3, 4))
        r2, g2, b2 = remap(r, g, b)
        if (r2, g2, b2) != (r, g, b):
            n[0] += 1
        return f"{m.group(1)}{r2}, {g2}, {b2}{m.group(5)}"
    return PAT.sub(sub, txt), n[0]


def main(src, dst):
    os.makedirs(dst, exist_ok=True)
    total = files = 0
    for fn in sorted(os.listdir(src)):
        if not fn.endswith(".vpcf"):
            continue
        txt = open(os.path.join(src, fn), encoding="utf-8").read()
        out, n = recolor_text(txt)
        assert out.count("{") == txt.count("{") and len(out.splitlines()) == len(txt.splitlines())
        open(os.path.join(dst, fn), "w", encoding="utf-8", newline="\n").write(out)
        total += n; files += 1 if n else 0
        print(f"{fn:60s} {n:3d} colours changed")
    print(f"TOTAL {total} colour literals changed in {files} files")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
