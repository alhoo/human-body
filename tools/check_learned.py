"""Does the learned male and female shape hold for people it has never seen?  python3 -I check_learned.py [learned.npz] [--stills | --result]

Every person of the Phase 0 gate is fitted again, now starting from the shape expected for their sex, height, weight and age.
The held-out measurements stay hidden from the fit.
"""
import os, sys, time
from multiprocessing import get_context
from pathlib import Path
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from fit import step
from learn import KA, KB, covariates
from people import sample
from raster import WORK, save, sheet, view
from tape import GATE, HELD_OUT, NHANES, Tape

NOISE = 0.002
T = L = None


class Learned:
    def __init__(self, name="learned.npz"):
        f = np.load(WORK / name)
        self.M, self.S = f["M"], f["Sigma"]
        self.off = {**dict(zip(KB, f["offset_nhanes"])), **dict(zip(KA, f["offset_ansur"]))}
        self.off_n = dict(zip(KB, f["offset_nhanes"]))
        self.root = []
        for S in self.S:
            w, U = np.linalg.eigh(S)
            keep = w > 1e-5
            self.root.append(U[:, keep] * np.sqrt(w[keep]))

    def mean(self, female, stature, bmi, age, soldier=0):
        return self.M[int(female)] @ covariates(stature, bmi, age, female, soldier)


def init(name):
    global T, L
    os.nice(10)
    from bodies import SymmetricGNM
    T, L = Tape(SymmetricGNM()), Learned(name)


def fit(t, keys, y, mu, B, iters=7):
    """Most likely u (standard deviations, within 3) for a body mu + B u that measures y."""
    u = np.zeros(B.shape[1])
    lo = np.full(len(u), -3.0)
    for i in range(iters):
        v, J = t.measure(mu + B @ u, keys)
        if i and np.abs(v - y).max() < 0.004 and np.abs(new - u).max() < 0.05:
            break
        J = J @ B
        new = step(J, y - v + J @ u, lo, -lo)
        u = new
    return u, t.measure(mu + B @ u, keys, jac=False)[0]


def one(job):
    fem, stature, weight, age, soldier, keys, y, held = job
    mu = L.mean(fem, stature, weight / stature**2, age, soldier)
    off = L.off if soldier else L.off_n
    u, v = fit(T, keys, y - np.array([off[k] for k in keys]), mu, L.root[int(fem)])
    z = mu + L.root[int(fem)] @ u
    w0 = T.measure(mu, ["stature", "bulk", *held], jac=False)[0]
    return u, v + [off[k] for k in keys], T.measure(z, held, jac=False)[0] if held else [], w0


def jobs(d, keys, held, soldier):
    return [(bool(p.female), p.stature, p.weight, p.age, soldier, list(keys), p[list(keys)].to_numpy(float), held) for _, p in d.iterrows()]


def people(name):
    a, ia, b, ib = sample()
    A, B = a.iloc[ia], b.iloc[ib]
    held = list(HELD_OUT)
    t = time.time()
    with get_context("spawn").Pool(4, init, (name,)) as pool:
        out = pool.map(one, jobs(A, GATE, held, 1) + jobs(B, NHANES, [], 0), chunksize=8)
    n = len(A)
    ea = np.abs(np.array([o[1] for o in out[:n]]) - A[list(GATE)].to_numpy(float)).max(1)
    eb = np.abs(np.array([o[1] for o in out[n:]]) - B[list(NHANES)].to_numpy(float)).max(1)
    print(f"{name} ({time.time() - t:.0f} s): within 10 mm: ANSUR {np.mean(ea <= .01):.1%}, NHANES {np.mean(eb <= .01):.1%}; u at limit per person {np.mean([np.sum(np.abs(o[0]) > 2.99) for o in out]):.2f}; |u|^2 median {np.median([o[0] @ o[0] for o in out[:n]]):.0f} (12 expected), {np.median([o[0] @ o[0] for o in out[n:]]):.0f} (4)")
    f = A.female.to_numpy()
    H, H0 = np.array([o[2] for o in out[:n]]), np.array([o[3][2:] for o in out[:n]])
    lo = Learned(name).off
    print("  mesh minus survey, mm          raw bias w / m    calibrated w / m     sd | from sex, height, weight, age alone: sd")
    for i, k in enumerate(held):
        e, e0 = (H[:, i] - A[k].to_numpy(float)) * 1e3, (H0[:, i] - A[k].to_numpy(float)) * 1e3
        c = lo[k] * 1e3
        print("  %-20s %12.1f %6.1f %12.1f %6.1f %10.1f | %8.1f" % (k, e[f].mean(), e[~f].mean(), e[f].mean() + c, e[~f].mean() + c, np.r_[e[f] - e[f].mean(), e[~f] - e[~f].mean()].std(), np.r_[e0[f] - e0[f].mean(), e0[~f] - e0[~f].mean()].std()))
    for lab, d, o in (("ANSUR", A, out[:n]), ("NHANES", B, out[n:])):
        q = np.array([x[3][:2] for x in o])
        print(f"  shape expected for sex, height, weight and age, {lab}: height off by {np.abs(q[:, 0] - d.stature).mean() * 1e3:.1f} mm, weight by {np.mean(q[:, 1]**3 / d.weight * 1e3 - 1):+.1%} (sd {np.std(q[:, 1]**3 / d.weight * 1e3):.1%})")


def result(path):
    """The picture in the README: the average woman and man at four weights."""
    from bodies import SymmetricGNM
    b, l = SymmetricGNM(), Learned()
    F = b.F[b.skin[b.F].all(1)]
    rows = [[view(b.shape(l.mean(g, 1.63 if g else 1.76, bmi, 35))[0], F, yaw=yaw, size=(210, 470), centre=(0, 0.89, 0), span=1.85) for g in (1, 0) for bmi in (19, 23, 28, 38)] for yaw in (0, 90)]
    save(path, sheet(rows))


def stills(name, path):
    from bodies import SymmetricGNM
    b, l = SymmetricGNM(), Learned(name)
    F = b.F[b.skin[b.F].all(1)]
    rows = []
    for yaw in (0, 90, 35):
        rows.append([view(b.shape(l.mean(g, 1.63 if g else 1.76, bmi, 35))[0], F, yaw=yaw, size=(230, 520)) for g in (1, 0) for bmi in (19, 23, 28, 38)])
    save(path, sheet(rows))


if __name__ == "__main__":
    name = next((a for a in sys.argv[1:] if a.endswith(".npz")), "learned.npz")
    if "--result" in sys.argv:
        result(WORK / "shapes.png")
    elif "--stills" in sys.argv:
        stills(name, WORK / "check_learned.png")
    else:
        people(name)
