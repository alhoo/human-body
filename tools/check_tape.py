"""Landmark stills and gradient check for the tape measure. python3 -I tools/human-body/check_tape.py"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import raster
from bodies import GNM, MHR, Current
from tape import GATE, HELD_OUT, Tape
keys = list(GATE) + list(HELD_OUT) + ["waist_girth_iliac", "arm_girth"]
sheets = []
print("%-20s" % "cm at the template", *[k[:9].rjust(9) for k in keys])
for b in (GNM(), MHR(), Current("female"), Current("male")):
    t = Tape(b)
    z = np.zeros(b.K)
    val, jac = t.measure(z, keys)
    print("%-20s" % (b.name[:12] + (" " + b.sex if not b.linear else "")), *["%9.1f" % (v * 100) for v in val], "| volume %.1f l" % t.volume(b.shape(z)[0]))
    if b.linear:
        rng = np.random.default_rng(1)
        z = rng.normal(size=b.K) * 0.7
        gk = list(GATE) + ["arm_girth", "waist_girth_iliac"]
        v0, g = t.measure(z, gk)
        d = rng.normal(size=b.K); d /= np.linalg.norm(d)
        num = (t.measure(z + 0.01 * d, gk, jac=False)[0] - t.measure(z - 0.01 * d, gk, jac=False)[0]) / 0.02
        print("   gradient vs finite difference, mm per sd:", *["%s %.2f/%.2f" % (k[:8], a, n) for k, a, n in zip(gk, g @ d * 1000, num * 1000)])
        s = time.time()
        for _ in range(20): t.measure(z, list(GATE))
        print("   %.1f ms per measurement set with gradients" % ((time.time() - s) * 50))
    col = {"navel": (1, .1, .1), "crotch": (.1, .3, 1), "acromion": (.1, .7, .1), "deltoid": (1, .6, 0), "stylion": (.8, 0, .8), "fold": (0, .7, .8), "midpatella": (1, .1, .1), "suprapatella": (1, .8, 0), "thyroid": (.5, .2, 0), "bust": (1, 0, .5)}
    marks = [(t.V[i], col[k]) for k, i in t.L.items()]
    # cut outlines as dots
    dots = []
    t.jac = False
    V, J = t.V, t.J
    for e, h in (("torso", t.soft_level(V, t.sets["bust"], 2, 1)[0]), ("torso", V[t.L["navel"], 1]), ("trunk", t.soft_level(V, t.sets["seat"], 2, -1)[0])):
        dots += [(p, (.1, .1, .1)) for p in t.girth(V, t.edges[e], np.array([0, 1., 0]), h, None)[2][::2]]
    n = J[b.joint("r_knee")] - J[b.joint("r_hip")]; n /= np.linalg.norm(n)
    dots += [(p, (.1, .1, .1)) for p in t.girth(V, t.edges["thigh"], n, V[t.L["fold"]] @ n, None)[2][::2]]
    n = J[b.joint("head")] - J[b.joint("neck")]; n /= np.linalg.norm(n)
    dots += [(p, (.1, .1, .1)) for p in t.girth(V, t.edges["neck"], n, V[t.L["thyroid"]] @ n, None)[2][::2]]
    f = b.F
    row = []
    for yaw in (0, 90, 180):
        im = raster.view(V, f, yaw, size=(340, 760), centre=(0, t.floor0 + .87, 0), span=1.85, marks=[])
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw)); R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        for (p, cc), r in [(d, 1) for d in dots] + [(m, 3) for m in marks]:
            q = R @ (p - np.array([0, t.floor0 + .87, 0])); x, y = int(170 + q[0] * 760 / 1.85), int(380 - q[1] * 760 / 1.85)
            im[max(0, y - r):y + r, max(0, x - r):x + r] = (np.array(cc) * 255).astype(np.uint8)
        row.append(im)
    sheets.append(row)
raster.save(raster.WORK / "check_tape.png", raster.sheet([sheets[0] + sheets[1], sheets[2] + sheets[3]]))
