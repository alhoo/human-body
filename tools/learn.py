"""Phase 1: how men and women of a given height, weight and age are shaped, learned from both surveys.

    python3 -I tools/human-body/learn.py            -> work/learned.npz

GNM's modes describe men and women together, so its average body is neither. For each sex this learns

    z = M @ covariates(stature, BMI, age, soldier) + residual,   residual ~ N(0, Sigma)

from people known only by their measurements. Each person's z is hidden: EM averages over every body that would measure the
same (GNM's own spread fills in what no tape can see). A constant offset per measurement, shared by both sexes, absorbs
differences in how it was taken: a caliper pushed into the crotch reads higher than the mesh there.
"""

import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from people import learning_set
from raster import WORK
from tape import GATE, HELD_OUT, MORE, NHANES, NHANES_MORE, Tape

KA = [*GATE, *HELD_OUT, *MORE, "bulk"]
KB = [*NHANES, *NHANES_MORE, "bulk"]
STATURE = {True: 1.613, False: 1.753}  # NHANES adults
# mm: measuring noise plus what the mesh cannot follow, and how far the survey's definition may sit from the tape's
NOISE = dict(stature=3, bulk=3, chest_girth=12, waist_girth=10, waist_girth_iliac=10, shoulder_girth=12, wrist_girth=2, calf_girth=4, ankle_girth=3,
             neck_girth=4, hand_length=2.5, hand_breadth=1.5, foot_length=3, foot_breadth=2, head_breadth=2, head_length=2, malleolus_height=2.5)
OFFSET = dict(stature=1, bulk=2, crotch_height=40, acromial_height=30, sleeve_outseam=20, bideltoid_breadth=8, calf_girth=5, wrist_girth=6,
              midpatella_height=15, lower_thigh_girth=12, shoulder_girth=15, biacromial_breadth=40, chest_height=20, navel_height=20,
              buttock_height=25, hip_joint_height=50, malleolus_height=15, upper_arm_length=40, forearm_length=40, hand_breadth=40,
              biceps_girth=40, forearm_girth=40, upper_leg_length=60, waist_girth=8, waist_girth_iliac=8, waist_breadth=8, waist_depth=8,
              buttock_girth=8, hip_girth=8, arm_girth=8, foot_length=8, foot_breadth=8, head_breadth=8, ankle_girth=8)
MEAN_SD, SLOPE_SD, NU = 0.12, 0.12, 40
SEX_OFFSET = 0.004  # m: a definition may also read this differently on men and women. Without it, |difference|/2 grows to 2.4 sd


def covariates(stature, bmi, age, female, soldier):
    s = (np.asarray(stature) - np.where(female, STATURE[True], STATURE[False])) / 0.07
    b = np.log(np.asarray(bmi) / 27) / 0.2
    a = (np.asarray(age) - 45) / 17
    return np.stack([np.ones_like(s), s, b, b * b, a, np.broadcast_to(soldier, s.shape).astype(float)], -1)


T = None


def init():
    global T
    os.nice(10)
    from bodies import SymmetricGNM
    T = Tape(SymmetricGNM())


def look(job):
    """Measurements and gradient at a body. A cut that misses the body is retried halfway to the average."""
    z, keys = job
    for f in (1, 0.5, 0.25, 0):
        try:
            return (z * f, *T.measure(z * f, keys))
        except ValueError:
            pass
    raise RuntimeError


class Study:
    def __init__(self, d, keys, soldier, drop=()):
        self.keys, self.d = keys, d
        self.fem = d.female.to_numpy(bool)
        self.y = d[keys].to_numpy(float)
        self.phi = covariates(d.stature, d.weight / d.stature**2, d.age, self.fem, soldier)
        self.R = np.array([NOISE.get(k, 7) for k in keys]) ** 2 * 1e-6
        self.R[[i for i, k in enumerate(keys) if k in drop]] = 1e4  # hidden from the learner
        self.tau = np.array([OFFSET.get(k, 10) for k in keys]) ** 2 * 1e-6

    def linear(self, out):
        self.z0, v, self.J = np.array([o[0] for o in out]), np.array([o[1] for o in out]), np.array([o[2] for o in out])
        self.t = self.y - v + np.einsum("imk,ik->im", self.J, self.z0)  # so that t = J z + offset + noise


def means(studies, Sig, k, p):
    """Regression matrices of both sexes and the offsets, jointly, by generalised least squares."""
    n = 2 * k * p + sum(len(s.keys) for s in studies)
    D = [np.diag(np.where(s.tau > 1e-5, SEX_OFFSET, 0.0005) ** 2) for s in studies]
    A, rhs = np.zeros((n, n)), np.zeros(n)
    prior = np.tile(np.r_[MEAN_SD, np.full(p - 1, SLOPE_SD)] ** -2, k)
    A[np.arange(2 * k * p), np.arange(2 * k * p)] = np.r_[prior, prior]
    o = 2 * k * p
    for s, Ds in zip(studies, D):
        m = len(s.keys)
        A[np.arange(o, o + m), np.arange(o, o + m)] = 1 / s.tau
        for g in (0, 1):
            i = np.nonzero(s.fem == bool(g))[0]
            J = s.J[i]
            W = np.linalg.inv(J @ Sig[g] @ J.transpose(0, 2, 1) + np.diag(s.R))
            WJ = W @ J
            JWJ = J.transpose(0, 2, 1) @ WJ
            f = s.phi[i]
            q = slice(g * k * p, (g + 1) * k * p)
            Aqq = np.einsum("iab,ic,id->acbd", JWJ, f, f, optimize=True).reshape(k * p, k * p)
            X = np.einsum("ima,ic->acm", WJ, f, optimize=True).reshape(k * p, m)
            Wt = np.einsum("imn,in->im", W, s.t[i])
            rq, ro, Ws = np.einsum("ima,im,ic->ac", J, Wt, f, optimize=True).ravel(), Wt.sum(0), W.sum(0)
            # the sex-specific part of the offset ~ N(0, D) is integrated out
            C = np.linalg.inv(Ws + np.linalg.inv(Ds))
            A[q, q] += Aqq - X @ C @ X.T
            A[q, o:o + m] += X - X @ C @ Ws
            A[o:o + m, q] += (X - X @ C @ Ws).T
            A[o:o + m, o:o + m] += Ws - Ws @ C @ Ws
            rhs[q] += rq - X @ C @ ro
            rhs[o:o + m] += ro - Ws @ C @ ro
        o += m
    x = np.linalg.solve(A, rhs)
    c, o = [], 2 * k * p
    for s in studies:
        c.append(x[o:o + len(s.keys)])
        o += len(s.keys)
    return x[: k * p].reshape(k, p), x[k * p: 2 * k * p].reshape(k, p), c


def conditioned(S, G, var=1e-6):
    """S given that G z is known."""
    X = S @ G.T
    return S - X @ np.linalg.solve(G @ X + var * np.eye(len(G)), X.T)


def expect(s, M, Sig, c):
    """Everyone's most likely z, and the summed uncertainty for each sex."""
    z, P = np.zeros((len(s.y), len(Sig[0]))), [0, 0]
    for g in (0, 1):
        i = np.nonzero(s.fem == bool(g))[0]
        J, mu = s.J[i], s.phi[i] @ M[g].T
        X = J @ Sig[g]
        K = np.linalg.solve(X @ J.transpose(0, 2, 1) + np.diag(s.R), X)
        z[i] = mu + np.einsum("imk,im->ik", K, s.t[i] - c - np.einsum("imk,ik->im", J, mu))
        P[g] = len(i) * Sig[g] - np.einsum("imk,iml->kl", K, X, optimize=True)
    return z, P


def learn(studies, Sig=None, iters=25):
    k, p = studies[0].J.shape[2], studies[0].phi.shape[1]
    # stature and weight are covariates, so the residual must not change them
    G = [np.concatenate([[s.J[s.fem == bool(g)][:, s.keys.index(x)].mean(0) for x in ("stature", "bulk")] for s in studies[:1]]) for g in (0, 1)]
    prior = lambda d: [conditioned(np.eye(k) - np.outer(d, d) * min(1, 0.95 / max(d @ d, 1e-9)), g) for g in G]
    Psi = prior(np.zeros(k))
    Sig = Sig or [x.copy() for x in Psi]
    for _ in range(iters):
        Mm, Mf, c = means(studies, Sig, k, p)
        # GNM's unit spread holds both sexes: half their difference belongs to it, and must not count again within each sex
        Psi = prior((Mf[:, 0] - Mm[:, 0]) / 2)
        M, new = (Mm, Mf), [NU * Psi[0], NU * Psi[1]]
        n, zs = [NU, NU], []
        for s, cc in zip(studies, c):
            z, P = expect(s, M, Sig, cc)
            zs.append(z)
            for g in (0, 1):
                i = s.fem == bool(g)
                d = z[i] - s.phi[i] @ M[g].T
                new[g] = new[g] + P[g] + d.T @ d
                n[g] += i.sum()
        Sig = [conditioned(new[g] / n[g], G[g]) for g in (0, 1)]
    return M, Sig, c, zs


def save(name, M, Sig, c):
    np.savez(WORK / name, M=np.array(M), Sigma=np.array(Sig), offset_ansur=c[0], offset_nhanes=c[1], keys_ansur=KA, keys_nhanes=KB)


def main(passes=3):
    a, b = learning_set()
    S = [Study(a, KA, 1), Study(b, KB, 0)]
    zs, Sig = [np.zeros((len(s.y), 161)) for s in S], None
    if "--again" in sys.argv:  # learn from the last measurements, after changing only the settings above
        f = np.load(WORK / "looks.npz")
        S[0].z0, S[1].z0 = np.split(f["z"], [len(a)])
        S[0].t, S[1].t, S[0].J, S[1].J, passes = f["ta"], f["tb"], f["Ja"].astype(float), f["Jb"].astype(float), 0
        M, Sig, c, zs = learn(S)
        print(f"|sex difference|/2 {np.linalg.norm(M[1][:, 0] - M[0][:, 0]) / 2:.2f}")
        save("learned.npz", M, Sig, c)
        return
    with get_context("spawn").Pool(4, init) as pool:
        for q in range(passes):
            t = time.time()
            if q == 0:  # everyone starts from the same average body
                out = [o for s, o in zip(S, pool.map(look, [(zz[0], s.keys) for s, zz in zip(S, zs)])) for _ in s.y]
            else:
                out = pool.map(look, [(z, s.keys) for s, zz in zip(S, zs) for z in zz], chunksize=10)
            S[0].linear(out[: len(a)])
            S[1].linear(out[len(a):])
            np.savez(WORK / "looks.npz", z=np.concatenate([s.z0 for s in S]), ta=S[0].t, tb=S[1].t, Ja=S[0].J.astype(np.float32), Jb=S[1].J.astype(np.float32))
            t1 = time.time()
            M, Sig, c, zs = learn(S, Sig, 12 if q == 0 else 25)
            print(f"pass {q}: measuring {t1 - t:.0f} s, learning {time.time() - t1:.0f} s, |sex difference|/2 {np.linalg.norm(M[1][:, 0] - M[0][:, 0]) / 2:.2f}", flush=True)
            save("learned.npz", M, Sig, c)
    # the same people without chest depth: does the model still get it right?
    H = [Study(a, KA, 1, drop=("chest_depth",)), Study(b, KB, 0)]
    for h, s in zip(H, S):
        h.z0, h.J, h.t = s.z0, s.J, s.t
    M2, Sig2, c2, _ = learn(H, None, 25)
    save("learned_nochest.npz", M2, Sig2, c2)
    print("offsets, mm (survey minus mesh)")
    for k, o in zip(KA, c[0]):
        print(f"  {k:20s} {o * 1e3:6.1f}", end="" if KA.index(k) % 4 < 3 else "\n")
    print("\n  NHANES", {k: round(o * 1e3, 1) for k, o in zip(KB, c[1])})


if __name__ == "__main__":
    main()
