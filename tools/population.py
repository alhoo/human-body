"""Phase 1: the population model behind DNA v2.   python3 -I tools/human-body/population.py   -> work/population.npz

Height and BMI by sex and age come from NHANES. The shape expected for them comes from learn.py. What is left differs between
people of the same sex, height, weight and age; it is split into named axes, one after the other, each taking the share of the
remaining variation that goes with its contrast. Nothing is added or lost, so random DNA reproduces the learned spread.
"""

import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from bodies import R
from check_learned import Learned
from learn import STATURE, covariates
from people import nhanes
from raster import WORK
from tape import GATE, HELD_OUT, MORE, NHANES, Tape

# contrast of each axis: measurements in units of their own spread. "@" = position on the skin instead of a measurement.
AXES = {
    "strength": dict(shoulder_girth=1, chest_girth=0.7, biceps_girth=1, forearm_girth=1, calf_girth=0.7, neck_girth=0.6, waist_girth=-2.2),
    "frame": dict(wrist_girth=1, ankle_girth=0.7, biacromial_breadth=1, hand_breadth=0.7, foot_breadth=0.7),
    "leg": dict(crotch_height=1, hip_joint_height=1, midpatella_height=0.7),
    "reach": dict(sleeve_outseam=1, upper_arm_length=0.5, forearm_length=0.5),
    "hand": dict(hand_length=1, hand_breadth=0.7),
    "breast": {"@bust": 1},
    "waistHip": dict(waist_girth=1, buttock_girth=-1),
    "visceral": dict(waist_depth=1, waist_breadth=-1),
    "upperLower": dict(biceps_girth=1, shoulder_girth=0.7, thigh_girth=-1, calf_girth=-0.7),
    "torso": dict(sternum_height=1, navel_height=-1),
    "shoulderHip": dict(bideltoid_breadth=1, hip_breadth=-1),
    "ribcage": {"@rib": 1},
    "foot": dict(foot_length=1, foot_breadth=0.7, malleolus_height=0.7),
    "head": dict(head_breadth=1, head_length=1),
}
RESIDUAL = 12  # unnamed modes
SOFT = ["waist_girth_iliac", "hip_girth", "arm_girth"]
KEYS = ["stature", "bulk", *SOFT]
KNOTS = np.array([-3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3.0])
EXTRA = 3  # s*s, s*b, b*b*b: keep height and weight exact far from the average


def features(stature, bmi, age, female):
    p = covariates(stature, bmi, age, female, 0)[..., :5]
    s, b = p[..., 1], p[..., 2]
    return np.concatenate([p, np.stack([s * s, s * b, b**3], -1)], -1)


# Heavy people differ more from each other: in NHANES the hip spread at a given weight grows from 25 to 48 mm between a BMI
# under 25 and over 32 (men). The soft-tissue axes grow with BMI at the average rate of waist, hip and arm.
SOFT_AXES = ["strength", "breast", "waistHip", "visceral", "upperLower", "shoulderHip", "ribcage"]
SOFT_GROWTH = 0.2


def grown(F, g, axes):
    """Genes g (people x axes) as they act on bodies with features F."""
    soft = np.isin(axes, SOFT_AXES)
    return g * np.where(soft, np.exp(SOFT_GROWTH * F[..., 2:3]), 1.0)


# ------------------------------------------------------------------ who lives in the US


def wquant(x, w, q):
    i = np.argsort(x)
    c = np.cumsum(w[i])
    return np.interp(q, (c - 0.5 * w[i]) / c[-1], x[i])


def ncdf(z):
    from scipy.special import ndtr
    return ndtr(z)


def marginals(d):
    """Stature ~ N(quadratic in age, sd); BMI: median by age times a fixed quantile curve; and how the two go together."""
    out = {}
    for f in (0, 1):
        p = d[d.female == bool(f)]
        w = p.sample_weight.to_numpy()
        a = (p.age.to_numpy() - 45) / 17
        X = np.stack([np.ones_like(a), a, a * a], 1)
        ls = lambda y: np.linalg.solve((X * w[:, None]).T @ X, X.T @ (w * y))
        st = p.stature.to_numpy()
        hs = ls(st)
        r = st - X @ hs
        sd = np.sqrt((w * r * r).sum() / w.sum())
        lb = np.log(p.weight.to_numpy() / st**2)
        bs = ls(lb)
        e = lb - X @ bs
        q = wquant(e, w, ncdf(KNOTS))
        g = np.interp(e, q, KNOTS)
        out[f] = dict(height=np.r_[hs, sd], bmi=bs, curve=q, r=(w * g * r / sd).sum() / w.sum())
    return out


def person(m, female, age, zs, zm):
    """Height and BMI of people with standard-normal stature and mass genes."""
    a = (np.asarray(age) - 45) / 17
    X = np.stack([np.ones_like(a), a, a * a], -1)
    h, bm = np.empty(len(a)), np.empty(len(a))
    for f in (0, 1):
        i = np.asarray(female) == bool(f)
        q = m[f]
        h[i] = X[i] @ q["height"][:3] + q["height"][3] * zs[i]
        g = q["r"] * zs[i] + np.sqrt(1 - q["r"] ** 2) * zm[i]
        bm[i] = np.exp(X[i] @ q["bmi"] + np.interp(g, KNOTS, q["curve"]))
    return h, bm


# ------------------------------------------------------------------ axes


T = None


def init():
    global T
    os.nice(10)
    from bodies import SymmetricGNM
    T = Tape(SymmetricGNM())


def spot(t, y, x=0.0, front=True):
    """Skin vertex nearest to a height on the midline, or at a sideways distance, front or back."""
    V, N = t.V, t.N
    ok = t._in("torso") & t.b.skin & ((N[:, 2] > 0.2) if front else (N[:, 2] < -0.2))
    i = np.nonzero(ok)[0]
    return int(i[np.hypot(V[i, 0] - x, V[i, 1] - y).argmin()])


def rows(t, mu):
    """Gradient of every measurement and position used by a contrast, at the body mu."""
    ks = [*GATE, *HELD_OUT, *MORE]
    J = dict(zip(ks, t.measure(mu, ks)[1]))
    B, y, h = t.b.Bv, t.V[t.L["bust"], 1], t.H / 1.71
    mid, back = spot(t, y), spot(t, y, front=False)
    under = spot(t, y - 0.085 * h, t.V[t.L["bust"], 0])
    J["@rib"] = B[mid, 2] - B[back, 2]
    J["@bust"] = B[t.L["bust"], 2] - 0.5 * (B[mid, 2] + B[under, 2])
    return {k: v.astype(float) for k, v in J.items()}


def split(S, J, gram):
    """One unit-variance direction per axis; the rest by size on the skin. Returns directions and what stays unexplained."""
    D, total = [], np.trace(S @ gram)
    J0 = {k: v / np.sqrt(max(v @ S @ v, 1e-12)) for k, v in J.items()}
    for c in AXES.values():
        g = sum(w * J0[k] for k, w in c.items())
        d = S @ g / np.sqrt(g @ S @ g)
        D.append(d)
        S = S - np.outer(d, d)
    w, U = np.linalg.eigh(gram)
    root = U * np.sqrt(np.maximum(w, 0))
    w2, U2 = np.linalg.eigh(root.T @ S @ root)
    for i in np.argsort(w2)[::-1][:RESIDUAL]:
        g = root @ U2[:, i]
        d = S @ g / np.sqrt(g @ S @ g)
        D.append(d)
        S = S - np.outer(d, d)
    return np.array(D).T, S, np.trace(S @ gram) / total


def look(z):
    try:
        return T.measure(z, KEYS, jac=False)[0]
    except ValueError:
        return np.full(len(KEYS), np.nan)


def build(half):
    from bodies import SymmetricGNM
    d = nhanes()
    m = marginals(d[np.arange(len(d)) % 2 == 0] if half else d)
    l = Learned()
    t = Tape(SymmetricGNM())
    skin = t.b.skin
    X = t.b.Bv[skin].reshape(-1, t.b.K)
    w = skin[skin] * (1 + 3 * np.isin(t.b.region[skin], [R["r_hand"], R["l_hand"], R["r_foot"], R["l_foot"]]))  # small parts count too
    gram = ((X * np.repeat(w, 3)[:, None]).T @ X).astype(float) / w.sum()  # squared metres per skin vertex
    M, D, J, left, rest = [], [], [], [], []
    names = [*AXES, *[f"r{i + 1}" for i in range(RESIDUAL)]]
    off = l.off_n["bulk"]
    r = np.random.default_rng(5)
    jobs, info = [], []
    for f in (0, 1):
        mu = l.mean(bool(f), STATURE[bool(f)], 27, 45)
        J.append(rows(t, mu))
        dd, S, u = split(l.S[f], J[f], gram)
        D.append(dd)
        left.append(u)
        rest.append(np.sqrt(np.trace(S @ gram)) * 1e3)
        n = 160
        i = np.nonzero((d.female == bool(f)).to_numpy())[0]
        i = r.choice(i, n)
        h, bmi, age = d.stature.to_numpy()[i], (d.weight / d.stature**2).to_numpy()[i], d.age.to_numpy()[i]
        F = features(h, bmi, age, bool(f))
        Mf = np.concatenate([l.M[f][:, :5], np.zeros((161, EXTRA))], 1)
        M.append(Mf)
        info.append((F, h, np.cbrt(bmi * h * h / 1000) - off))
        jobs += list(F @ Mf.T + grown(F, r.normal(size=(n, dd.shape[1])), names) @ dd.T)
    t0 = time.time()
    with get_context("spawn").Pool(4, init) as pool:
        v = np.array(pool.map(look, jobs, chunksize=10))
    # A small polynomial in the features removes what is left of the height and volume error, and puts waist, hip and arm at
    # the NHANES average for that sex, height, weight and age (learn.py saw 500 residents, this sees all of them).
    for f, q in ((0, v[:160]), (1, v[160:])):
        F, h, bulk = info[f]
        p = d[(d.female == bool(f)) & ((np.arange(len(d)) % 2 == 0) | (not half))]
        Fp, w = features(p.stature, p.weight / p.stature**2, p.age, bool(f)), p.sample_weight.to_numpy()
        Yp = p[SOFT].to_numpy()
        C5 = np.linalg.solve((Fp * w[:, None]).T @ Fp, (Fp * w[:, None]).T @ Yp)
        target = np.c_[h, bulk, F @ C5 - [l.off_n[k] for k in SOFT]]
        e = target - q
        ok = np.isfinite(e).all(1)
        G = t.measure(l.mean(bool(f), STATURE[bool(f)], 27, 45), KEYS)[1]
        C = np.linalg.lstsq(F[ok], e[ok], rcond=None)[0]
        W = l.S[f] + 0.05 * np.eye(161)  # change what usually changes
        M[f] = M[f] + W @ G.T @ np.linalg.solve(G @ W @ G.T, C.T)
        left_e = np.abs(e[ok] - F[ok] @ C).mean(0)
        print(["men", "women"][f], "mean abs error before and after the correction:", ", ".join(f"{k} {x * 1e3:.1f} -> {y * 1e3:.1f} mm" for k, x, y in zip(KEYS, np.abs(e[ok]).mean(0), left_e)), f"({time.time() - t0:.0f} s)")
        res, b = Yp - Fp @ C5, Fp[:, 2]
        sd = lambda i: [np.sqrt((w[i] * res[i, j] ** 2).sum() / w[i].sum()) * 1e3 for j in range(3)]
        print("  spread at the same height, weight and age, NHANES (BMI < 25, 25-32, > 32) | model:", "; ".join("%s %s | %.0f" % (k, "/".join(f"{sd(i)[j]:.0f}" for i in (b < -0.385, (b >= -0.385) & (b < 0.85), b >= 0.85)), np.sqrt(G[j + 2] @ l.S[f] @ G[j + 2]) * 1e3) for j, k in enumerate(SOFT)))
        print("  share of same-weight variation left out by %d axes: %.1f%% (%.1f mm rms)" % (D[f].shape[1], left[f] * 100, rest[f]))
        ks = list(J[f])
        Jm = np.array([J[f][k] for k in ks])
        print("  effect of +1 on each axis, mm:")
        for i, (a, x) in enumerate(zip([*AXES, *[f"r{j}" for j in range(3)]], D[f].T)):
            e1 = Jm @ x * 1e3
            top = np.argsort(-np.abs(e1))[:6]
            print("   %-12s rms %4.1f  " % (a, np.sqrt(x @ gram @ x) * 1e3), ", ".join(f"{ks[k]} {e1[k]:+.0f}" for k in top))
    np.savez(WORK / ("population_half.npz" if half else "population.npz"), M=np.array(M), D=np.array(D), axes=names,
             height=np.array([m[f]["height"] for f in (0, 1)]), bmi=np.array([m[f]["bmi"] for f in (0, 1)]), curve=np.array([m[f]["curve"] for f in (0, 1)]),
             r=np.array([m[f]["r"] for f in (0, 1)]), bulk_offset=off)
    for f in (0, 1):
        print(["men", "women"][f], "height at 45", m[f]["height"].round(3), "BMI at 45 %.1f" % np.exp(m[f]["bmi"][0]), "r(height, BMI) %.2f" % m[f]["r"], "BMI curve", np.exp(m[f]["bmi"][0] + m[f]["curve"]).round(1))


if __name__ == "__main__":
    build("--half" in sys.argv)  # half: leaves every second resident out, for check_population.py
