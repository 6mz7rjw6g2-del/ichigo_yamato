"""Package export/ into an installable content folder + zip with a SHA-256 manifest.
  python tools/10_package.py            -> dist/ichigo_yamato_content.zip
  python tools/10_package.py --verify   -> re-check the zip against its manifest"""
import hashlib, os, sys, zipfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "export"); DIST = os.path.join(ROOT, "dist"); ZIP = os.path.join(DIST, "ichigo_yamato_content.zip")
SKIP = ("ichigo_bankai_preview.glb",)   # viewer-only file, not part of the mod


def files():
    for dp, _, fs in os.walk(SRC):
        for f in sorted(fs):
            if f not in SKIP:
                p = os.path.join(dp, f); yield p, os.path.relpath(p, SRC).replace(os.sep, "/")


def sha(b):
    return hashlib.sha256(b).hexdigest()


if "--verify" in sys.argv:
    z = zipfile.ZipFile(ZIP); man = z.read("MANIFEST.sha256").decode().split("\n")
    bad = 0
    for line in filter(None, man):
        h, rel = line.split("  ", 1)
        if sha(z.read(rel)) != h: print("MISMATCH", rel); bad += 1
    print(f"{len(list(filter(None, man)))} files checked, {bad} mismatches"); sys.exit(1 if bad else 0)

os.makedirs(DIST, exist_ok=True)
man = []
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for p, rel in files():
        b = open(p, "rb").read(); man.append(f"{sha(b)}  {rel}"); z.writestr(rel, b)
    z.writestr("MANIFEST.sha256", "\n".join(man) + "\n")
print(f"{len(man)} files -> {ZIP} ({os.path.getsize(ZIP) // 1024} KB)")
