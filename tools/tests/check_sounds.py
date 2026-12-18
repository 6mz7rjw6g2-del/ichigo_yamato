"""Check generated sounds: same duration as the source clip (+-20 ms), no
clipping, not silent, and loop files (*_lp) join without a click.
Usage: python tools/tests/check_sounds.py <Part7 sounds dir> export/sounds"""
import os, sys, wave, subprocess
import numpy as np
src, gen = sys.argv[1], sys.argv[2]
bad = 0; n = 0
for dp, _, fs in os.walk(gen):
    for f in sorted(fs):
        p = os.path.join(dp, f); rel = os.path.splitext(os.path.relpath(p, gen))[0]
        orig = [os.path.join(src, rel + e) for e in (".mp3", ".wav") if os.path.exists(os.path.join(src, rel + e))][0]
        d0 = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", orig],
                                  capture_output=True, text=True).stdout)
        w = wave.open(p); x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2) / 32768; d = len(x) / w.getframerate()
        peak = np.abs(x).max(); rms = np.sqrt((x ** 2).mean())
        errs = []
        if abs(d - d0) > 0.02: errs.append(f"duration {d:.3f} vs {d0:.3f}")
        if peak >= 0.999: errs.append("clipping")
        if rms < 0.01: errs.append("near silent")
        if not np.isfinite(x).all(): errs.append("nan")
        if rel.endswith("_lp"):
            jump = np.abs(x[0] - x[-1]).max(); typ = np.abs(np.diff(x, axis=0)).mean() * 6
            if jump > max(typ, 0.02): errs.append(f"loop seam jump {jump:.3f}")
        n += 1; bad += bool(errs)
        print(f"{'FAIL' if errs else 'ok  '} {rel:62s} {d:5.2f}s peak {20*np.log10(peak):5.1f} dB rms {20*np.log10(rms):6.1f} dB {' '.join(errs)}")
print(f"{n - bad}/{n} passed")
sys.exit(1 if bad else 0)
