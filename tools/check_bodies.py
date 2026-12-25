"""Checks that the numpy bodies equal their sources, and renders them standing. python3 -I tools/human-body/check_bodies.py"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import raster
from bodies import GNM, MHR, Current
rng = np.random.default_rng(0)
rows, bodies = [], []
for sex in ("female", "male"):
    c = Current(sex); worst = 0
    for i, s in enumerate(c.meta["samples"]):
        V, J = c.rest({**s, "senior": False})
        ref = c.arr[f"sample{i}_body"].reshape(-1, 3)
        d = np.linalg.norm(V - ref, axis=1)
        worst = max(worst, np.percentile(d, 98), np.abs(J - np.array(s["joints"])).max())
    print(f"current {sex}: numpy vs real shapeCharacter, 98th percentile over 6 bodies {worst*1000:.3f} mm (max incl. neck seam {d.max()*1000:.2f})", c.V0.shape, len(c.F))
    bodies.append(c)
t = time.time(); g = GNM(); print("gnm load", round(time.time() - t, 1), "s", g.T.min(0), g.T.max(0))
t = time.time(); m = MHR(); print("mhr load", round(time.time() - t, 1), "s", m.T.min(0), m.T.max(0), "pose residual", m.pose_residual, m.pose)
z = rng.normal(size=m.K).clip(-3, 3); V, _ = m.shape(z); E, _ = m.full(z, m.pose); print("mhr linear vs exact: max", np.abs(V - E).max() * 1000, "mm")
bodies += [g, m]
for b in bodies:
    V, J = b.shape(np.zeros(b.K))
    e = np.sort(np.concatenate([b.F[:, [0, 1]], b.F[:, [1, 2]], b.F[:, [2, 0]]]), 1)
    u, n = np.unique(e, axis=0, return_counts=True)
    vol = np.einsum("ij,ij->i", V[b.F[:, 0]], np.cross(V[b.F[:, 1]], V[b.F[:, 2]])).sum() / 6
    print(b.name, "height", round(np.ptp(V[:, 1]), 4), "open edges", (n == 1).sum(), "signed volume L", round(vol * 1000, 2))
    pal = np.array([[.62,.60,.58],[.75,.6,.5],[.8,.4,.35],[.4,.6,.8],[.8,.75,.3],[.8,.4,.35],[.4,.6,.8],[.8,.75,.3],[.5,.7,.5],[.6,.5,.75],[.4,.4,.4],[.5,.7,.5],[.6,.5,.75],[.4,.4,.4]])
    c0 = (0, V[:, 1].min() + .88, 0)
    rows.append([raster.view(V, b.F, y, centre=c0, colour=pal[b.region]) for y in (0, 90, 180)])
raster.save(raster.WORK / "check_bodies.png", raster.sheet([rows[0] + rows[1], rows[2] + rows[3]]))
