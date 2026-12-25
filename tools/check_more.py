"""Phase 1 measurements on the average body, their exact gradients against finite differences, and the time they take."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from bodies import SymmetricGNM
from tape import GATE, HELD_OUT, MORE, NHANES, NHANES_MORE, Tape
from raster import WORK
import pandas as pd

keys = list(dict.fromkeys([*GATE, *HELD_OUT, *MORE, *NHANES, *NHANES_MORE, "bulk"]))
b = SymmetricGNM(); t = Tape(b)
r = np.random.default_rng(0); z = r.normal(size=b.K) * 0.7; d = r.normal(size=b.K); d /= np.linalg.norm(d)
s = time.time(); v, J = t.measure(z, keys); s = time.time() - s
e = 0.02; fd = (t.measure(z + e * d, keys)[0] - t.measure(z - e * d, keys)[0]) / (2 * e)
v0 = t.measure(np.zeros(b.K), keys)[0]
a = {x: pd.read_csv(WORK / f"ansur/ANSUR_II_{x}_Public.csv", encoding="latin1").mean(numeric_only=True) for x in ("FEMALE", "MALE")}
print("one person, value and gradient of %d measurements: %.0f ms" % (len(keys), s * 1e3)); col = {**GATE, **HELD_OUT, **MORE}
print("%-20s %8s %8s %8s   %8s %8s" % ("mm", "average", "women", "men", "gradient", "finite"))
for i, k in enumerate(keys):
    w = [a[x][col[k]] if k in col else np.nan for x in a]
    print("%-20s %8.0f %8.0f %8.0f   %8.2f %8.2f %s" % (k, v0[i] * 1e3, *w, J[i] @ d * 1e3, fd[i] * 1e3, "" if abs(J[i] @ d - fd[i]) < 6e-4 else "<--"))
