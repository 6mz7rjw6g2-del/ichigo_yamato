"""Structural check of exported keyvalues2 DMX files (no Valve tools needed).
Parses the file, resolves every element reference, and checks skinning data.
This does NOT prove ModelDoc accepts the file; it catches broken output.
Usage: python tools/tests/check_dmx.py export/models/heroes_staging/yamato_v2/*.dmx"""
import re, sys
import numpy as np

TOK = re.compile(r'"((?:[^"\\]|\\.)*)"|(\{)|(\})|(\[)|(\])|(,)|(<!--.*?-->)', re.S)


def parse(text):
    toks = [m for m in TOK.finditer(text) if not m.group(7)]
    i = 0; elems = {}

    def tok(k):
        m = toks[k]
        return ("s", m.group(1)) if m.group(1) is not None else ("p", m.group(0))

    def element(k):
        cls = tok(k)[1]; assert tok(k + 1) == ("p", "{"), f"expected {{ after {cls}"
        k += 2; e = {"_class": cls}
        while tok(k) != ("p", "}"):
            name, typ = tok(k)[1], tok(k + 1)[1]; k += 2
            if typ.endswith("_array"):
                assert tok(k) == ("p", "["), f"{name}: expected ["
                k += 1; vals = []
                while tok(k) != ("p", "]"):
                    if tok(k) == ("p", ","): k += 1; continue
                    if typ == "element_array":
                        assert tok(k)[1] == "element"; k += 1
                    vals.append(tok(k)[1]); k += 1
                k += 1; e[name] = (typ, vals)
            else:
                e[name] = (typ, tok(k)[1]); k += 1
        return e, k + 1
    while i < len(toks):
        e, i = element(i)
        elems[e["id"][1]] = e
    return elems


def check(path):
    E = parse(open(path).read())
    errs = []
    for e in E.values():
        for k, tv in e.items():
            if k == "_class": continue
            t, v = tv
            refs = [v] if t == "element" else (v if t == "element_array" else [])
            for r in refs:
                if r and r not in E: errs.append(f"{e['_class']}.{k} -> missing {r}")
    model = [e for e in E.values() if e["_class"] == "DmeModel"][0]
    joints = model["jointList"][1]
    vd = [e for e in E.values() if e["_class"] == "DmeVertexData"][0]
    nP = len(vd["position$0"][1])
    W = np.array(vd["blendweights$0"][1], float).reshape(-1, 4)
    I = np.array(vd["blendindices$0"][1], int).reshape(-1, 4)
    if len(W) != nP: errs.append(f"weights {len(W)} != positions {nP}")
    if np.abs(W.sum(1) - 1).max() > 1e-3: errs.append("weights do not sum to 1")
    if I.max() >= len(joints) or I.min() < 0: errs.append("blend index out of range")
    for key in ("position", "normal", "texcoord"):
        n = len(vd[f"{key}$0"][1]); idx = np.array(vd[f"{key}$0Indices"][1], int)
        if idx.max() >= n: errs.append(f"{key} index out of range")
    nC = len(vd["position$0Indices"][1])
    ntri = 0
    for fs in (e for e in E.values() if e["_class"] == "DmeFaceSet"):
        F = np.array(fs["faces"][1], int)
        if F[F >= 0].max() >= nC: errs.append(f"faceset {fs['name'][1]} index out of range")
        ntri += (F == -1).sum()
    print(f"{path}: {len(E)} elements, {len(joints)} joints, {nP} positions, {ntri} faces -> "
          + ("OK" if not errs else "ERRORS"))
    for x in errs[:20]: print("   ", x)
    return not errs


if __name__ == "__main__":
    ok = all([check(p) for p in sys.argv[1:]])
    sys.exit(0 if ok else 1)
