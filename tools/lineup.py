"""The same eight measured adults in each body, side by side.  python3 -I tools/human-body/lineup.py"""
import os, sys
from pathlib import Path
os.nice(5)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import raster
from bodies import GNM, MHR, Current
from people import sample
from raster import WORK

a, ia, b, ib = sample()
B = b.iloc[ib].reset_index(drop=True)
bmi = (B.weight / B.stature**2).to_numpy()
w, m = (np.nonzero(B.female.to_numpy() == s)[0] for s in (True, False))
near = lambda idx, q: idx[np.abs(bmi[idx] - np.percentile(bmi[idx], q)).argmin()]
pick = [near(w, q) for q in (3, 50, 85, 98)] + [near(m, q) for q in (3, 50, 85, 98)]
n = len(ia)
for i in pick:
    print("%s, age %d, %.0f cm, %.0f kg, BMI %.0f" % ("woman" if B.female[i] else "man", B.age[i], B.stature[i] * 100, B.weight[i], bmi[i]))
rows = []
for name in ("current", "gnm", "mhr"):
    Z = np.load(WORK / f"fit_{name}.npz")["z"][n:][pick]
    body = None if name == "current" else GNM() if name == "gnm" else MHR()
    for yaw in (0, 75):
        row = []
        for z, i in zip(Z, pick):
            c = body or Current("female" if B.female[i] else "male")
            V, _ = c.shape(z)
            f = V[c.skin, 1].min()
            row.append(raster.view(V, c.F, yaw, size=(210, 400), centre=(0, f + 0.93, 0), span=1.98))
        rows.append(row)
raster.save(WORK / "lineup.png", raster.sheet(rows))
