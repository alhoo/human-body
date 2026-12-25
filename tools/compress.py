"""How many shape modes does the game need? Truncates GNM's 161 skeleton + body modes.  python3 -I tools/human-body/compress.py"""
import os, sys, time
from pathlib import Path
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2"); os.nice(10)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from bodies import GNM
from raster import WORK
g = GNM()
B = g.Bv[g.skin].reshape(-1, g.K)
w, U = np.linalg.eigh(B.T @ B)          # modes ordered by how far they move the skin of a random person
U = U[:, ::-1]
f = np.load(WORK / "fit_gnm.npz")["z"]
r = np.random.default_rng(5).normal(size=(60, g.K)).clip(-3, 3)
print("modes  random people: rms, 99.9th pct mm | fitted real people: rms, 99.9th pct mm | 16-bit size MB, whole mesh")
for k in (24, 32, 48, 64, 96, 128):
    out = []
    for Z in (r, f[:: max(1, len(f) // 60)][:60]):
        R = Z - (Z @ U[:, :k]) @ U[:, :k].T
        e = np.linalg.norm((B @ R.T.astype(np.float32)).reshape(-1, 3, len(Z)), axis=1)
        out += [np.sqrt((e**2).mean()) * 1000, np.percentile(e, 99.9) * 1000]
    print("%4d   %6.2f %6.2f   |   %6.2f %6.2f   |   %.1f" % (k, *out, k * len(g.V0) * 6 / 1e6))
z = r[0]; s = time.perf_counter()
for _ in range(10): g.shape(z)
print("one person from 161 modes: %.1f ms (numpy, busy machine)" % ((time.perf_counter() - s) * 100))
