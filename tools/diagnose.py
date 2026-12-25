"""Where do real people sit in each model's own distribution, and does the verdict depend on the limits?"""
import os, sys, time
from multiprocessing import get_context
from pathlib import Path
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from bodies import GNM, MHR
from fit import NOISE, fit
from people import sample
from tape import GATE, Tape

keys = list(GATE)
VARIANTS = {"gnm2": "GNM, limit 2 sd", "gnm25": "GNM, limit 2.5 sd", "mhr2": "MHR, limit 2 sd", "mhrx": "MHR, bone limits x1.5",
            "gnmcal": "GNM, landmarks calibrated", "mhrcal": "MHR, landmarks calibrated"}
# Average crotch and acromion offsets as a share of stature (model minus ANSUR), from spread() below.
OFFSET = {"gnmcal": (-0.030, 0.020), "mhrcal": (-0.012, 0.026)}
T = None

def init(v):
    global T
    os.nice(10)
    b = GNM() if v.startswith("gnm") else MHR()
    if v in ("gnm2", "mhr2"): b.lo, b.hi = b.lo * 2 / 3, b.hi * 2 / 3
    if v == "gnm25": b.lo, b.hi = b.lo * 2.5 / 3, b.hi * 2.5 / 3
    if v == "mhrx": b.lo[45:] *= 1.5; b.hi[45:] *= 1.5
    T = Tape(b)

def one(t): return np.abs(fit(T, keys, t)[1] - t).max()

def spread(name):
    b = GNM() if name == "gnm" else MHR()
    t = Tape(b)
    r = np.random.default_rng(3)
    if name == "gnm": Z = r.normal(size=(300, b.K)).clip(-3, 3)
    else: Z = np.concatenate([r.normal(size=(300, 45)), r.normal(size=(300, b.K - 45))], 1).clip(-3, 3)
    M, vol = [], []
    for z in Z:
        s = b.shape(z)
        try: M.append(t.measure(z, keys, shaped=s, jac=False)[0]); vol.append(t.volume(s[0]))
        except ValueError: pass
    return name, np.array(M), np.array(vol)

if __name__ == "__main__":
    a, ia, _, _ = sample()
    P = a.iloc[ia]
    X = P[keys].to_numpy(float)
    ctx = get_context("spawn")
    with ctx.Pool(2) as p: res = p.map(spread, ["gnm", "mhr"]) if not sys.argv[1:] else []
    for name, M, vol in res:
        mu, S, D = M.mean(0), np.cov(M.T), X - M.mean(0)
        inv = np.linalg.inv(S + NOISE**2 * np.eye(len(keys)))
        d2 = np.einsum("ij,jk,ik->i", D, inv, D)
        c = X - X.mean(0)
        dc = np.einsum("ij,jk,ik->i", c, inv, c)
        print(f"\n{name}: {len(M)} random bodies, BMI {np.percentile(vol / M[:, 0]**2, [5, 50, 95]).round(1)}, stature sd {M[:,0].std()*100:.1f} cm | median distance {np.median(d2):.0f}, after removing the average offset {np.median(dc):.0f}")
        print("  %-20s %8s %8s %8s %8s %8s" % ("mm", "model", "model sd", "ANSUR", "ANSUR sd", "offset/sd"))
        for i, k in enumerate(keys):
            print("  %-20s %8.0f %8.0f %8.0f %8.0f %8.1f" % (k, mu[i]*1000, M[:, i].std()*1000, X[:, i].mean()*1000, X[:, i].std()*1000, (X[:, i].mean() - mu[i]) / M[:, i].std()))
        # offsets relative to stature, which do not depend on how tall the sample is
        print("  heights as a share of stature, model vs ANSUR: crotch %.3f %.3f, acromion %.3f %.3f, sleeve %.3f %.3f" % sum(((
            (M[:, keys.index(k)] / M[:, 0]).mean(), (X[:, keys.index(k)] / X[:, 0]).mean()) for k in ("crotch_height", "acromial_height", "sleeve_outseam")), ()))
    for v, lab in VARIANTS.items():
        if v not in sys.argv[1:]: continue
        s = time.time()
        Y = X.copy()
        for k, o in zip(("crotch_height", "acromial_height"), OFFSET.get(v, (0, 0))): Y[:, keys.index(k)] += o * X[:, 0]
        with ctx.Pool(3, init, (v,)) as p: e = np.array(p.map(one, list(Y), chunksize=6))
        print(f"{lab:26s} ANSUR within 10 mm {np.mean(e <= .01):.1%}, 95th pct worst error {np.percentile(e, 95)*1000:.1f} mm ({time.time()-s:.0f} s)")
