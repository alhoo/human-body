"""Phase 4: do our joints bend like MHR's, whose correctives were trained on scans?   python3 -I tools/human-body/check_bends.py 104

First experiments/human-body/bend: node forMhr.mjs 104. MHR gets the shape and stance of our person at rest; our skin is then tied to MHR's, both are
bent alike (MHR's angles are solved from the parts of the limbs away from the joint) and the distance along the normal near the joint is measured.
"""
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")  # before numpy; forked workers must not share its threads

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.spatial import cKDTree

from bodies import MHR

OUT = Path(__file__).resolve().parents[2] / "experiments/human-body/bend/out"
RIG = Path(__file__).resolve().parents[2] / "experiments/human-body/bend/out/learn/rig.json"
ARM = ["clavicle_rx", "clavicle_ry", "clavicle_rz", "uparm_twist", "uparm_ry", "uparm_rz", "elbow_bend", "lowarm_twist"]
LEG = ["upleg_twist", "upleg_ry", "upleg_rz", "knee_bend", "lowleg_twist", "foot_bend"]
STANCE = ["root_tx", "root_ty", "root_tz", "root_rx", "root_ry", "root_rz", "spine_bend0", "spine_bend1", "neck_bend"] + [f"{s}_{n}" for s in "lr" for n in ARM + LEG]
REACH = {"elbow": ("elbow", 0.11), "arm": ("arm", 0.16), "knee": ("knee", 0.14), "hip": ("leg", 0.19), "legs": ("leg", 0.19)}


def normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    out = np.stack([sum(np.bincount(F[:, i], n[:, d], len(V)) for i in range(3)) for d in range(3)], 1)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)


def match(P, N, V, VN, far):
    """For points P (normals N): the nearest vertex of V that looks the same way. -> index, usable"""
    d, i = cKDTree(np.hstack([V, 0.03 * VN])).query(np.hstack([P, 0.03 * N]), distance_upper_bound=far)
    ok = np.isfinite(d)
    return np.where(ok, i, 0), ok


def fit(m, z, p, P, N, weight, free, shape, rounds, far=0.05):  # noqa: shape is the list of entries of z that move too
    """Gauss-Newton on point-to-plane distances. free: pose parameters to solve, shape: which entries of z move too, held near where they start."""
    z0 = z if len(shape) < m.K else np.zeros(m.K)
    x = np.array([p.get(k, 0.0) for k in free])
    unit = np.array([1.0 if k.startswith("root_t") else 0.02 for k in free])
    for r in range(rounds):
        now = dict(p, **dict(zip(free, x)))
        V, _ = m.full(z, now)
        VN = normals(V, m.F)
        i, ok = match(P, N, V, VN, far if r < rounds // 2 else 0.03)
        w = weight * ok
        res = ((V[i] - P) * N).sum(1)
        w = w / (1 + (res / 0.008) ** 2)
        J = []
        for k, u in zip(free, unit):
            J.append((((m.full(z, dict(now, **{k: now[k] + u}))[0] - V)[i] * N).sum(1)) / u)
        reg = [1e-4 if k.startswith("root") else 0.004 for k in free]
        want = [0.0] * len(free)
        if len(shape):
            for k in shape:
                e = z.copy()
                e[k] += 0.3
                J.append((((m.full(e, now)[0] - V)[i] * N).sum(1)) / 0.3)
            reg += [0.0008] * len(shape)
            want += list((z0 - z)[shape])
        J = np.array(J).T
        A = J * w[:, None]
        reg = np.array(reg) * np.sqrt(w.sum() / 1000)
        step = np.linalg.solve(A.T @ J + np.diag(reg**2 * 1000), -A.T @ res + reg**2 * 1000 * np.array(want))
        x = x + step[: len(free)]
        if len(shape):
            z = z.copy()
            z[shape] = np.clip(z[shape] + step[len(free):], m.lo[shape], m.hi[shape])
    return z, dict(p, **dict(zip(free, x))), np.sqrt((w * res**2).sum() / w.sum())


def run(q):
    return BEND(q)


def main(who):
    t0 = time.time()
    j = json.load(open(OUT / f"mhr-{who}.json"))
    raw = np.fromfile(OUT / f"mhr-{who}.bin", np.float32).reshape(-1, j["vertices"], 3).astype(float)
    F = np.array(json.load(open(RIG))["faces"]).reshape(-1, 3)
    S, used = raw[0], np.array(j["used"])
    J = {n: np.array(p) for n, p in zip(j["jointNames"], j["joints"])}
    m = MHR(correctives=True)
    pick = used[::3]
    N0 = normals(S, F)
    # stance: arms down to 45 degrees; start from the joints
    from scipy.optimize import least_squares
    bones = [m.jid[f"{s}_{b}"] for b in ("uparm", "lowarm", "wrist", "upleg", "lowleg", "foot") for s in "lr"]  # in the order of forMhr.mjs
    want = np.array(j["rest"])
    x0 = np.zeros(len(STANCE))
    f = lambda x: np.concatenate([((m.state(dict(zip(STANCE, x)))[0][bones] / 100 - want) * 10).ravel(), 0.05 * x[3:]])
    x = least_squares(f, x0, max_nfev=60).x
    z, p = np.zeros(m.K), dict(zip(STANCE, x))
    for r in (([], 6), (list(range(m.K)), 10)):
        z, p, e = fit(m, z, p, S[pick], N0[pick], np.ones(len(pick)), STANCE, *r)
        print(f"  at rest: {e * 1000:.2f} mm rms, {time.time() - t0:.0f} s", flush=True)
    V0, Jm = m.full(z, p)
    home = Jm[bones]
    VN0 = normals(V0, m.F)
    # tie our points to MHR's surface: three vertices of the nearest triangle and an offset in its frame
    tri = m.F
    mid, tn = V0[tri].mean(1), np.cross(V0[tri[:, 1]] - V0[tri[:, 0]], V0[tri[:, 2]] - V0[tri[:, 0]])
    tn /= np.linalg.norm(tn, axis=1, keepdims=True) + 1e-15
    _, c = cKDTree(np.hstack([mid, 0.02 * tn])).query(np.hstack([S[used], 0.02 * N0[used]]))
    T = tri[c]

    def frames(V):
        a, b = V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]
        n = np.cross(a, b)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15
        return a, b, n

    a, b, n = frames(V0)
    d = S[used] - V0[T[:, 0]]
    sol = np.stack([np.linalg.lstsq(np.stack([a[i], b[i], n[i]], 1), d[i], rcond=None)[0] for i in range(len(used))])
    good = np.linalg.norm(sol[:, 2:] * n, axis=1) < 0.012
    def bend(q):
        name = j["names"][q]
        joint, reach = REACH[name.split()[0]]
        near = np.min([np.linalg.norm(S[used] - J[f"{s}_{joint}"], axis=1) for s in ("left", "right")], 0)
        plain, ours, solved = raw[1 + q * 3], raw[2 + q * 3], raw[3 + q * 3]
        N = normals(solved, F)
        w = (near[::3] > reach * 0.8) * 1.0  # the joint itself does not take part
        free = [f"{s}_{k}" for s in "lr" for k in (ARM if joint in ("elbow", "arm") else LEG)] + STANCE[:9]
        # MHR's joints lie elsewhere than ours by up to a few cm: they follow the way ours go, from where they were
        scaled = {sc: u * v for sc, u, v in zip(m.SCALES, m.unit, z[45:])}
        y = np.array([p.get(k, 0.0) for k in free])
        for goal in j["ways"][q]:
            goal, y0 = home + np.array(goal) - want, y.copy()
            g = lambda y: np.concatenate([((m.state(dict(p, **scaled, **dict(zip(free, y))))[0][bones] / 100 - goal) * 20).ravel(), 0.03 * (y - y0)])
            y = least_squares(g, y0, max_nfev=30).x
        # its hinges lie elsewhere in the flesh: let the lengths beside the joint give, or the whole limb would count as misplaced flesh
        give = [45 + m.SCALES.index(k) for k in (("scale_uparms", "scale_lowarms", "scale_shoulder_width") if joint in ("elbow", "arm") else ("scale_uplegs", "scale_lowlegs", "scale_hip_width"))]
        zq, best, e = fit(m, z, dict(p, **dict(zip(free, y))), solved[pick], N[pick], w + 1e-3, free, give, 10)
        V, _ = m.full(zq, best)
        a, b, n = frames(V)
        like = V[T[:, 0]] + a * sol[:, :1] + b * sol[:, 1:2] + n * sol[:, 2:]
        sel = good & (near < reach)
        far = lambda X: np.abs(((X[used] - like) * N[used]).sum(1))[sel] * 1000
        r = [far(X) for X in (plain, ours, solved)]
        row = (name, e * 1000, *[(np.median(x), np.sqrt((x**2).mean()), np.percentile(x, 90)) for x in r], r[1])
        s = "  ".join(f"{t} {np.median(x):4.1f} /{np.sqrt((x**2).mean()):5.1f} /{np.percentile(x, 90):5.1f}" for t, x in zip(("plain", "ours", "solver"), r))
        print(f"  {name:18s} limbs fit to {e * 1000:3.1f} mm | from MHR, median/rms/90%, mm: {s}", flush=True)
        return row

    globals()["BEND"] = bend  # handed on by fork
    with get_context("fork").Pool(5) as pool:
        rows = pool.map(run, range(len(j["names"])), chunksize=1)
    whole = np.concatenate([r[-1] for r in rows])
    print(f"  ours, all bends: median {np.median(whole):.1f}, rms {np.sqrt((whole**2).mean()):.1f}, within 3 mm {np.mean(whole <= 3):.0%}, {time.time() - t0:.0f} s")
    json.dump([dict(name=r[0], limbs=r[1], plain=r[2], ours=r[3], solver=r[4]) for r in rows], open(OUT / f"mhr-result-{who}.json", "w"))


if __name__ == "__main__":
    for w in sys.argv[1:]:
        main(int(w))
