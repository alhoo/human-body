"""Phase 1: write the generator's data for the browser.   python3 -I tools/human-body/export.py -> experiments/human-body/model/

A generated body is average + covariates + axes, all linear on the skin, so each sex needs only its own few dozen shapes and
nothing is lost by leaving GNM's other modes behind. Shapes are 16-bit; the largest rounding error is printed.
"""
import json, os, sys, time
from multiprocessing import get_context
from pathlib import Path
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from bodies import GNM, R, SymmetricGNM
from check_learned import Learned
from check_population import init, load, look
from people import ansur, nhanes
from population import SOFT_AXES, SOFT_GROWTH, features, grown
from raster import HERE
from learn import STATURE

OUT = HERE.parents[1] / "experiments/human-body/model"
SKEW = 6
# what a tailor would read: survey keys predicted from DNA without building the mesh
TAPE = ["stature", "bulk", "waist_girth_iliac", "waist_girth", "hip_girth", "chest_girth", "shoulder_girth", "neck_girth", "arm_girth", "wrist_girth", "thigh_girth",
        "calf_girth", "crotch_height", "sleeve_outseam", "biacromial_breadth", "foot_length", "hand_length"]


def terms(F, g):
    """Predictors of a measurement: covariates, axes, and axes that grow or shrink with BMI."""
    return np.concatenate([F, g, g * F[:, 2:3]], 1)


def asian_leg():
    """Crotch height of US soldiers of Asian descent at the same sex, height, weight and age, minus the average soldier's (m)."""
    a = ansur(); a = a[a.age >= 18]
    out = []
    for f in (0, 1):
        d = a[a.female == bool(f)]
        X = np.c_[features(d.stature, d.weight / d.stature**2, d.age, bool(f))[:, :5]]
        e = d.crotch_height - X @ np.linalg.lstsq(X, d.crotch_height, rcond=None)[0]
        out.append((e[d.asian].mean(), e[d.asian].std() / np.sqrt(d.asian.sum())))
    return out


def kept(b):
    """Vertices and faces that the browser gets: skin and eyes, without the inner mouth and the cornea, which would hide the iris."""
    eyes = np.load(HERE / "work/gnm/gnm_body.npz")
    names = [str(x) for x in eyes["vertex_group_names"]]
    eye = (eyes["vertex_groups"][names.index("eyes")] > 0.5) & ~(eyes["vertex_groups"][names.index("eye_exteriors")] > 0.5)
    F = b.F[(b.skin | eye)[b.F].all(1)]
    return np.unique(F), F, eyes, names, eye


def main():
    p, _ = load()
    l = Learned()
    b = SymmetricGNM()
    raw = GNM()
    keep, F, eyes, names, eye = kept(b)
    F = np.searchsorted(keep, F).astype(np.uint16 if len(keep) < 65536 else np.uint32)
    # left-right differences: the part of GNM that the symmetric body drops
    A = raw.Bv[keep].reshape(-1, raw.K) - b.Bv[keep].reshape(-1, b.K)
    w, U = np.linalg.eigh((A.T @ A).astype(float) / len(keep))
    i = np.argsort(w)[::-1]
    skew = A @ U[:, i[:SKEW]].astype(np.float32)
    print("left-right differences: %.1f mm rms, %.0f%% of it in %d shapes" % (np.sqrt(w.sum()) * 1e3, 100 * w[i[:SKEW]].sum() / w.sum(), SKEW))
    OUT.mkdir(parents=True, exist_ok=True)
    F.tofile(OUT / "faces.bin")
    # swimwear painted on for display: shorts, top, eyes (1 white, 2 iris)
    V = b.T[keep]; reg = b.region[keep]
    from tape import Tape
    t = Tape(b)
    y = V[:, 1]; cr, nv, bu = (t.V[t.L[k], 1] for k in ("crotch", "navel", "bust"))
    mm = lambda d: np.clip(d * 1000, -100, 100).round().astype(np.int8)  # distance inside the hem, so that it can be drawn sharp
    iris = (eyes["vertex_groups"][[names.index("irises"), names.index("pupils")]] > 0.5).any(0)
    paint = np.stack([mm(np.where(np.isin(reg, [R["torso"], R["r_thigh"], R["l_thigh"]]), np.minimum(y - cr + 0.075, nv - 0.055 - y), -1)),
                      mm(np.where(np.isin(reg, [R["torso"], R["r_uparm"], R["l_uparm"]]), np.minimum(np.minimum(y - bu + 0.075, bu + 0.065 - y), 0.19 - np.abs(V[:, 0])), -1)),
                      np.where(iris[keep], 2, eye[keep]).astype(np.int8)], 1)
    paint.tofile(OUT / "paint.bin")
    axes = [str(x) for x in p["axes"]]
    meta = dict(source="GNM Body v4 (Google, Apache 2.0), reshaped with ANSUR II and NHANES 2017-18. Built by tools/human-body.", vertices=len(keep), triangles=len(F), indexBytes=F.itemsize,
                axes=axes, softAxes=SOFT_AXES, softGrowth=SOFT_GROWTH, skew=SKEW, joints=b.jn, parents=b.parent.tolist(), knots=[-3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3], tape=TAPE, sexes={})
    # what the tape reads, learned from random bodies
    N = nhanes(); r = np.random.default_rng(9); n = 420; jobs, info = [], []
    for f in (0, 1):
        d = N[N.female == bool(f)]; d = d.iloc[r.choice(len(d), n)]
        X = features(d.stature, d.weight / d.stature**2, d.age, bool(f)); g = grown(X, r.normal(size=(n, len(axes))), axes)
        info.append(terms(X, g)); jobs += [(z, TAPE) for z in X @ p["M"][f].T + g @ p["D"][f].T]
    s = time.time()
    with get_context("spawn").Pool(4, init) as pool: Y = np.array(pool.map(look, jobs, chunksize=12))
    print(f"measured {len(jobs)} bodies in {time.time() - s:.0f} s")
    off = {**l.off, **{k: l.off_n[k] for k in ("stature", "bulk", "waist_girth_iliac", "hip_girth", "arm_girth")}}
    leg = asian_leg()
    fixtures = []
    for f, sex in ((0, "male"), (1, "female")):
        C = np.concatenate([p["M"][f], p["D"][f]], 1).astype(np.float32)
        B = np.concatenate([b.Bv[keep].reshape(-1, b.K) @ C, skew], 1)
        base = (b.T[keep].ravel() + B[:, 0]).astype(np.float32); B = B[:, 1:]
        q = np.abs(B).max(0) / 32767
        Q = np.round(B / q).astype(np.int16)
        (OUT / f"{sex}.bin").write_bytes(base.tobytes() + q.astype(np.float32).tobytes() + Q.T.tobytes())
        x = r.normal(size=(20, B.shape[1])) * 2
        err = np.abs(x @ (B - Q * q).T).max()
        J = np.einsum("jck,kq->jcq", b.Bj, C)
        T, Yf = info[f], Y[f * n:(f + 1) * n]; ok = np.isfinite(Yf).all(1); tr = ok & (np.arange(n) % 5 > 0); te = ok & ~tr
        lam = np.diag(np.r_[np.zeros(8), np.full(T.shape[1] - 8, 0.5)])
        W = np.linalg.solve(T[tr].T @ T[tr] + lam, T[tr].T @ Yf[tr]); e = np.sqrt(((T[te] @ W - Yf[te]) ** 2).mean(0)) * 1e3
        print(sex, f"{len(keep)} vertices, {B.shape[1]} shapes, {(OUT / f'{sex}.bin').stat().st_size / 1e6:.1f} MB, rounding at most {err * 1e6:.0f} um; tape prediction error rms mm:", ", ".join(f"{k} {v:.1f}" for k, v in zip(TAPE, e)))
        W = np.linalg.solve(T[ok].T @ T[ok] + lam, T[ok].T @ Yf[ok]); W[0] += [off[k] for k in TAPE]
        crotch = W[8 + axes.index("leg"), TAPE.index("crotch_height")]
        rd = lambda a, k=6: np.round(np.asarray(a, float), k).tolist()
        meta["sexes"][sex] = dict(stature=STATURE[bool(f)], height=rd(p["height"][f]), bmi=rd(p["bmi"][f]), curve=rd(p["curve"][f]), r=round(float(p["r"][f]), 4),
                                  tape=rd(W.T), joints=rd(b.Tj + J[:, :, 0], 5), jointShapes=rd(J[:, :, 1:].transpose(2, 0, 1), 5), asianLeg=round(leg[f][0] / crotch, 3))
        print("   crotch height of soldiers of Asian descent at the same height: %+.0f mm (se %.0f) = %+.2f on the leg axis" % (leg[f][0] * 1e3, leg[f][1] * 1e3, leg[f][0] / crotch))
        # reference bodies for experiments/human-body/human-body.test.mjs, computed here without the export
        pick = np.linspace(0, len(keep) - 1, 60).astype(int)
        for _ in range(6):
            body = dict(age=int(r.integers(18, 80)), height=round(float(r.normal(STATURE[bool(f)], 0.07)), 4), bmi=round(float(np.exp(r.normal(3.35, 0.22))), 3))
            g, sk = r.normal(size=len(axes)).round(4), r.normal(size=SKEW).round(4)
            X = features(body["height"], body["bmi"], body["age"], bool(f))
            z = X @ p["M"][f].T + p["D"][f] @ grown(X[None], g[None], axes)[0]
            P = (b.shape(z)[0][keep] + (skew @ sk).reshape(-1, 3))[pick]
            fixtures.append(dict(sex=sex, body=body, axes=dict(zip(axes, g.tolist())), skew=sk.tolist(), vertices=pick.tolist(), positions=rd(P)))
    ref = {}
    for f, sex in ((0, "male"), (1, "female")):
        d = N[N.female == bool(f)]; w = d.sample_weight.to_numpy(); w = w / w.sum()
        x = np.c_[d.stature, d.weight, d.weight / d.stature**2, d.waist_girth_iliac, d.hip_girth, d.arm_girth]; mu = w @ x
        i = r.choice(len(d), 1500, p=w)
        ref[sex] = dict(keys=["height", "weight", "bmi", "waist_girth_iliac", "hip_girth", "arm_girth"], mean=rd(mu, 4), sd=rd(np.sqrt(w @ (x - mu) ** 2), 4), ages=d.age.to_numpy()[i].astype(int).tolist())
    (OUT.parent / "fixtures.json").write_text(json.dumps(dict(bodies=fixtures, nhanes=ref), separators=(",", ":")))
    (OUT / "model.json").write_text(json.dumps(meta, separators=(",", ":")))
    print("model.json %.0f KB" % ((OUT / "model.json").stat().st_size / 1e3))


if __name__ == "__main__":
    main()
