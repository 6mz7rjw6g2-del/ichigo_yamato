"""Synthesise ORIGINAL replacement sounds for Yamato's abilities (numpy only).

  python tools/08_make_sounds.py <Part7 'sounds' dir>

For every source clip (mp3/wav) a new 44.1 kHz stereo 16-bit WAV with the same
base name and the same duration is written under export/sounds/...; nothing of
the original audio is used, only its file name and length. Loops (*_lp) are
made seamless by crossfading the tail into the head.

Sound design (Bankai Ichigo):
  slash casts  - airy whoosh + metallic "shing" (inharmonic partials) + low boom
  hit confirms - sharp transient + short ring + thump
  charge/ticks - rising energy tone with crackle (reiatsu build-up)
  dash/spin    - doppler whoosh (Shunpo)
  shadow form  - dark swell, distorted low growl (formant noise, no voice
                 samples), mask crack / shatter on expire
"""
import os, sys, wave
import numpy as np

SR = 44100
rng = np.random.default_rng(1234)


# ------------------------------------------------------------------ dsp helpers
def t_axis(d):
    return np.arange(int(d * SR)) / SR


def env_adsr(n, a, d, s, r, sustain_level=0.6):
    t = np.arange(n) / SR; T = n / SR
    e = np.interp(t, [0, a, a + d, max(a + d, T - r), T], [0, 1, sustain_level, sustain_level * s, 0])
    return e


def fft_band(x, lo, hi, soft=0.15):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR)
    m = 1 / (1 + np.exp(-(np.log(f + 1) - np.log(lo + 1)) / soft)) * 1 / (1 + np.exp((np.log(f + 1) - np.log(hi + 1)) / soft))
    return np.fft.irfft(X * m, len(x))


def swept_noise(n, f0, f1, bands=10, width=1.6):
    """Noise through a band-pass whose centre glides f0 -> f1 (log)."""
    t = np.linspace(0, 1, n)
    centre = np.exp(np.log(f0) + (np.log(f1) - np.log(f0)) * t)
    edges = np.geomspace(min(f0, f1) / width, max(f0, f1) * width, bands)
    out = np.zeros(n)
    base = rng.standard_normal(n)
    for c in edges:
        band = fft_band(base, c / 1.3, c * 1.3)
        g = np.exp(-(np.log(centre / c) / np.log(width)) ** 2)
        out += band * g
    return out / (np.abs(out).max() + 1e-9)


def metal(n, f0, decay=1.2, partials=(1, 2.76, 5.40, 8.93, 13.34), detune=0.004):
    t = np.arange(n) / SR
    out = np.zeros(n)
    for k, p in enumerate(partials):
        for dt in (-detune, detune):
            out += np.sin(2 * np.pi * f0 * p * (1 + dt) * t + rng.uniform(0, 6.28)) * np.exp(-t * decay * (1 + 0.6 * k)) / (1 + k)
    return out / (np.abs(out).max() + 1e-9)


def boom(n, f0=55, f1=32, decay=4.0):
    t = np.arange(n) / SR
    f = f1 + (f0 - f1) * np.exp(-t * 8)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t * decay) * (1 - np.exp(-t * 400))


def click(n, at, length=0.004):
    x = np.zeros(n); i = int(at * SR); L = int(length * SR)
    seg = rng.standard_normal(L) * np.exp(-np.arange(L) / (L / 5))
    x[i:i + L] += seg[: max(0, min(L, n - i))]
    return x


def reverb(x, size=1.2, mix=0.25):
    L = int(size * SR)
    ir = rng.standard_normal(L) * np.exp(-np.arange(L) / SR * 6.9 / size)
    ir = fft_band(ir, 200, 7000)
    y = np.fft.irfft(np.fft.rfft(x, len(x) + L) * np.fft.rfft(ir, len(x) + L))[: len(x)]
    y /= np.abs(y).max() + 1e-9
    return x * (1 - mix) + y * mix * np.abs(x).max()


def drive(x, k=3.0):
    return np.tanh(x * k) / np.tanh(k)


def place(n, sig, at):
    out = np.zeros(n); i = int(at * SR)
    m = min(len(sig), n - i)
    if m > 0: out[i:i + m] = sig[:m]
    return out


def stereo(x, width=0.25, delay_ms=9):
    d = int(delay_ms * SR / 1000)
    side = np.r_[np.zeros(d), x[:-d]] if d else x
    L = x + side * width; R = x - side * width
    return np.stack([L, R], 1)


def finish(x, n, fade=0.01, peak_db=-1.0):
    x = x[:n] if len(x) >= n else np.r_[x, np.zeros(n - len(x))]
    f = int(fade * SR); x = x.copy()
    x[:f] *= np.linspace(0, 1, f); x[-f:] *= np.linspace(1, 0, f)
    x = x - np.mean(x)
    return x / (np.abs(x).max() + 1e-9) * 10 ** (peak_db / 20)


def loopify(x, xf=0.25):
    """Seamless loop: crossfade the extra tail into the head (x has n + xf*SR samples)."""
    f = int(xf * SR); n = len(x) - f
    head = x[:n].copy(); tail = x[n:]
    w = np.sin(np.linspace(0, np.pi / 2, f)) ** 2
    head[:f] = head[:f] * w + tail * (1 - w)
    return head


# ------------------------------------------------------------------ designs
def slash(d, big=False, pitch=1.0):
    n = int(d * SR)
    w = swept_noise(int(0.45 * SR), 500, 6500) * np.hanning(int(0.45 * SR)) ** 0.7
    sh = metal(int(1.3 * SR), 880 * pitch, decay=2.2) * 0.55
    sh = fft_band(sh, 1500, 12000) * np.exp(-np.arange(len(sh)) / SR * 3)
    x = place(n, w, 0.0) + place(n, sh, 0.18) + place(n, boom(int(1.2 * SR), 70, 30) * (1.1 if big else 0.6), 0.2)
    x += place(n, click(int(0.02 * SR), 0.0) * 0.8, 0.19)
    if big:   # Getsuga: a second wave of dark energy roar
        roar = swept_noise(int(1.2 * SR), 180, 900) * np.hanning(int(1.2 * SR))
        x += place(n, drive(roar, 2.5) * 0.7, 0.22)
    return reverb(x, 1.0, 0.22)


def hit(d, pitch=1.0, dark=False):
    n = int(d * SR)
    x = click(n, 0.0, 0.006) * 1.2
    x += place(n, fft_band(metal(int(0.9 * SR), 1250 * pitch, decay=6.0), 900, 14000) * 0.6, 0.0)
    x += place(n, boom(int(0.6 * SR), 110, 45, decay=9) * 0.9, 0.0)
    x += place(n, swept_noise(int(0.35 * SR), 5000, 900) * np.exp(-np.arange(int(0.35 * SR)) / SR * 12) * 0.5, 0.0)
    if dark:
        x += place(n, drive(swept_noise(int(0.6 * SR), 300, 120), 3) * np.exp(-np.arange(int(0.6 * SR)) / SR * 6) * 0.5, 0.02)
    return reverb(x, 0.9, 0.2)


def charge(d, f0=110, f1=440, crackle=0.3):
    n = int(d * SR); t = np.arange(n) / SR
    f = f0 * (f1 / f0) ** (t / d)
    ph = 2 * np.pi * np.cumsum(f) / SR
    tone = np.sin(ph) + 0.5 * np.sin(2 * ph + np.sin(ph * 0.5) * 2) + 0.3 * np.sin(3.01 * ph)
    tone *= np.minimum(1, t / (0.7 * d)) * (0.6 + 0.4 * np.sin(2 * np.pi * (4 + 10 * t / d) * t))
    air = swept_noise(n, 300, 4000) * np.minimum(1, t / d) * 0.4
    cr = np.zeros(n)
    for at in rng.uniform(0, d * 0.95, int(40 * d)):
        cr += click(n, at, 0.002) * rng.uniform(0.2, 1)
    x = drive(tone * 0.5, 1.5) + air + fft_band(cr, 2000, 12000) * crackle
    return reverb(x, 0.8, 0.2)


def whoosh(d, f0=300, f1=3000, doppler=True):
    n = int(d * SR)
    x = swept_noise(n, f0, f1) * np.hanning(n) ** 0.8
    if doppler:
        x = x * (1 + 0.3 * np.sin(np.linspace(0, np.pi, n)))
    return x


def energy_loop(d, base=70, flutter=6.0, bright=0.3):
    n = int((d + 0.25) * SR); t = np.arange(n) / SR
    hum = sum(np.sin(2 * np.pi * base * k * t + k) / k for k in range(1, 6))
    hum *= 0.7 + 0.3 * np.sin(2 * np.pi * flutter * t)
    air = fft_band(rng.standard_normal(n), 400, 6000) * bright
    return loopify(drive(hum * 0.4, 1.5) + air)


def growl(d, f0=58, intensity=1.0):
    """Hollow roar: buzzy saw with vibrato through moving formants (no voice samples)."""
    n = int(d * SR); t = np.arange(n) / SR
    f = f0 * (1 + 0.04 * np.sin(2 * np.pi * 5.5 * t) + 0.25 * np.sin(np.pi * t / d))
    ph = np.cumsum(f) / SR
    saw = 2 * (ph % 1) - 1
    src = saw + 0.6 * rng.standard_normal(n)
    out = np.zeros(n)
    for fc, g in [(450, 1.0), (900, 0.7), (2400, 0.35)]:
        out += fft_band(src, fc * 0.8, fc * 1.25, 0.08) * g
    out *= np.sin(np.pi * np.clip(t / d, 0, 1)) ** 0.6
    return drive(out / (np.abs(out).max() + 1e-9) * 1.5 * intensity, 2.5)


def shatter(d):
    n = int(d * SR)
    x = np.zeros(n)
    for at in np.cumsum(rng.exponential(0.035, 40)):
        if at > d * 0.6: break
        x += place(n, fft_band(metal(int(0.25 * SR), rng.uniform(2000, 5000), decay=18, partials=(1, 1.7, 2.9)), 1500, 15000)
                   * rng.uniform(0.2, 0.8), at)
    x += click(n, 0.0, 0.01) * 1.5 + place(n, boom(int(1.0 * SR), 90, 35) * 0.8, 0.0)
    return reverb(x, 1.6, 0.3)


def chain_rattle(d):
    n = int(d * SR); x = np.zeros(n)
    for at in np.cumsum(rng.exponential(0.03, 60)):
        if at > d * 0.8: break
        x += place(n, fft_band(metal(int(0.12 * SR), rng.uniform(2500, 4200), decay=30), 2000, 14000) * rng.uniform(0.3, 1), at)
    return x


def design(name, d):
    n = int(d * SR)
    nm = name.lower()
    if nm.endswith("_lp"):
        if "transformation" in nm:
            x = energy_loop(d, 48, 3.0, 0.15)
            x = x + loopify(growl(d + 0.25, 46, 0.5)) * 0.35
        elif "select" in nm:
            x = energy_loop(d, 92, 7.0, 0.25)
        elif "projectile" in nm:
            x = energy_loop(d, 140, 14.0, 0.5)
        else:
            x = energy_loop(d, 75, 9.0, 0.6)
        return finish(x, n, fade=0.0005, peak_db=-3)
    if "hit" in nm:
        k = int(nm[-1]) if nm[-1].isdigit() else 0
        return finish(hit(d, pitch=1 + 0.07 * k, dark="crimson" in nm or "power" in nm), n)
    if "power_slash_cast_max" in nm:
        return finish(slash(d, big=True, pitch=0.8), n)
    if "cast" in nm and "shadow" not in nm or "attack" in nm:
        return finish(slash(d, big="crimson" in nm or "power" in nm, pitch=1.15 if "flying" in nm else 1.0), n)
    if "powerup_tick" in nm:
        k = int(nm[-1])
        return finish(charge(d, 110 * k, 220 * k, 0.4), n)
    if "power_slash_start" in nm or nm.endswith("_select"):
        return finish(charge(d, 80, 330, 0.25), n)
    if "unselect" in nm:
        return finish(charge(d, 330, 90, 0.1), n)
    if "spin" in nm:
        h = n // 2
        xy = np.r_[whoosh(h / SR, 400, 4000), whoosh((n - h) / SR, 4000, 500)]
        xy = np.r_[xy, np.zeros(max(0, n - len(xy)))][:n]
        return finish(xy + place(n, metal(int(0.8 * SR), 1100, 3.0) * 0.3, 0.1), n)
    if "hook" in nm:
        return finish(chain_rattle(d) + place(n, whoosh(0.4, 600, 3000), 0.0) * 0.6, n)
    if "shadow_form_cast" in nm:
        t = np.arange(n) / SR
        swell = swept_noise(n, 60, 900) * np.minimum(1, t / (0.6 * d)) ** 2
        x = swell * 0.6 + place(n, growl(d * 0.55, 52, 1.0), d * 0.35) + place(n, boom(int(2.5 * SR), 60, 25, 1.5) * 1.2, d * 0.35)
        return finish(reverb(x, 2.0, 0.3), n)
    if "scream" in nm or "delay" in nm:
        t = np.arange(n) / SR
        x = growl(d, 62 if "scream" in nm else 50, 1.2) + swept_noise(n, 120, 2500) * (t / d) * 0.4
        return finish(reverb(x, 1.8, 0.3), n)
    if "expire" in nm:
        return finish(shatter(d), n)
    return finish(whoosh(d), n)


def write_wav(path, x):
    st = stereo(x)
    st /= np.abs(st).max() + 1e-9
    rms = np.sqrt((st ** 2).mean())
    if rms < 0.11:                       # quiet, spiky clip: soft-limit up towards ~-19 dB RMS
        g = min(4.0, 0.11 / rms)
        st = np.tanh(st * g) / np.tanh(g)
    st *= 10 ** (-1.0 / 20) / (np.abs(st).max() + 1e-9)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((st * 32767).astype("<i2").tobytes())


def duration(path):
    import subprocess
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True).stdout
    return float(out.strip())


def main(src):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dst = os.path.join(root, "export", "sounds")
    rows = []
    for dp, _, fs in os.walk(src):
        for f in sorted(fs):
            if not f.endswith((".mp3", ".wav")):
                continue
            rel = os.path.relpath(os.path.join(dp, f), src)
            base = os.path.splitext(rel)[0]
            d = duration(os.path.join(dp, f))
            x = design(os.path.basename(base), d)
            write_wav(os.path.join(dst, base + ".wav"), x)
            rows.append((base, d))
            print(f"{base:70s} {d:6.2f}s")
    print(len(rows), "sounds written to", dst)


if __name__ == "__main__":
    main(sys.argv[1])
