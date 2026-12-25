"""Phase 0: fit each body to each sampled adult.  python3 -I tools/human-body/fit.py [gnm mhr current]

The fit is the most likely body under the model's own prior given the measurements (2 mm measuring noise), with every
parameter kept within 3 standard deviations. Writes work/fit_<model>.npz.
"""

import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from people import sample
from raster import WORK
from tape import GATE, HELD_OUT, NHANES, Tape

NOISE = 0.002


def step(J, r, lo, hi):
    """argmin |J z - r|^2 / NOISE^2 + |z|^2 inside a box, by clamping whatever leaves it."""
    z = np.zeros(J.shape[1])
    free = np.ones(len(z), bool)
    for _ in range(12):
        A = J[:, free]
        z[free] = A.T @ np.linalg.solve(A @ A.T + NOISE**2 * np.eye(len(r)), r - J[:, ~free] @ z[~free])
        out = free & ((z < lo) | (z > hi))
        if not out.any():
            break
        z = np.clip(z, lo, hi)
        free &= ~out
    return z


def jacobian(t, z, keys, last=None, fresh=True):
    """Exact for GNM and MHR. The current generator: finite differences, refreshed now and then, Broyden in between."""
    if t.b.linear:
        return t.measure(z, keys)
    v = t.measure(z, keys)[0]
    if last is not None and not fresh:
        z0, v0, J0 = last
        d = z - z0
        return v, J0 + np.outer(v - v0 - J0 @ d, d) / max(d @ d, 1e-12)
    J = np.zeros((len(keys), len(z)))
    for i in range(len(z)):
        e = np.zeros(len(z))
        e[i] = 0.05 if z[i] < 2.9 else -0.05
        J[:, i] = (t.measure(z + e, keys)[0] - v) / e[i]
    return v, J


def fit(t, keys, target, iters=14):
    b = t.b
    z, best = np.zeros(b.K), None
    damp, last = 1.0, None
    for i in range(iters):
        try:
            v, J = jacobian(t, z, keys, last, fresh=i in (0, 4, 9))
            last = z.copy(), v, J
        except ValueError:  # a cut left the body: step back
            z = z * 0.5
            continue
        cost = ((v - target) ** 2).sum() / NOISE**2 + z @ z
        if best is None or cost < best[0]:
            stalled = best is not None and best[0] - cost < 1e-3 * best[0] + 1e-3
            best = (cost, z, v, J)
            if stalled:
                break
        else:
            damp *= 0.5
            z = best[1] + damp * (new - best[1])
            continue
        new = step(J, target - v + J @ z, b.lo, b.hi)
        z = z + damp * (new - z)
    cost, z, v, J = best
    r = target - v + J @ z
    maha = r @ np.linalg.solve(J @ J.T + NOISE**2 * np.eye(len(r)), r)
    return z, v, maha


T = None


def init(name):
    global T
    os.nice(10)
    from bodies import GNM, MHR, Current
    T = {"gnm": lambda: Tape(GNM()), "mhr": lambda: Tape(MHR()), "current": lambda: {f: Tape(Current("female" if f else "male")) for f in (True, False)}}[name]()


def one(job):
    female, keys, target, held = job
    t = T[female] if isinstance(T, dict) else T
    z, v, maha = fit(t, keys, target)
    shaped = t.b.shape(z)
    h = t.measure(z, held, shaped=shaped, jac=False)[0] if held else np.zeros(0)
    return z, v, maha, h, t.volume(shaped[0])


def main(names):
    a, ia, b, ib = sample()
    jobs = [(bool(p.female), list(GATE), p[list(GATE)].to_numpy(float), list(HELD_OUT)) for _, p in a.iloc[ia].iterrows()]
    jobs += [(bool(p.female), list(NHANES), p[list(NHANES)].to_numpy(float), []) for _, p in b.iloc[ib].iterrows()]
    for name in names:
        s = time.time()
        with get_context("spawn").Pool(4, init, (name,)) as pool:
            out = pool.map(one, jobs, chunksize=6)
        n = len(ia)
        np.savez(WORK / f"fit_{name}.npz", z=np.array([o[0] for o in out]), va=np.array([o[1] for o in out[:n]]), vb=np.array([o[1] for o in out[n:]]),
                 maha=np.array([o[2] for o in out]), held=np.array([o[3] for o in out[:n]]), volume=np.array([o[4] for o in out]))
        ta, tb = np.array([j[2] for j in jobs[:n]]), np.array([j[2] for j in jobs[n:]])
        ea, eb = np.abs(np.load(WORK / f"fit_{name}.npz")["va"] - ta), np.abs(np.load(WORK / f"fit_{name}.npz")["vb"] - tb)
        print(f"{name}: {time.time() - s:.0f} s | all within 10 mm: ANSUR {np.mean(ea.max(1) <= .01):.1%}, NHANES {np.mean(eb.max(1) <= .01):.1%}, together {np.mean(np.r_[ea.max(1), eb.max(1)] <= .01):.1%}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["gnm", "mhr", "current"])
