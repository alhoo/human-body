"""Do random people look like the measured population?   python3 -I tools/human-body/check_population.py [--stills]

NHANES: height, weight, waist, hip and arm of random DNA against the half of the survey that population.py did not use, at the
same sex and age. ANSUR II: 38 measurements of random bodies against soldiers that learn.py did not see, at the same sex, age,
height and weight, which tests the spread of shapes.
"""
import os, sys, time
from multiprocessing import get_context
from pathlib import Path
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from check_learned import Learned
from learn import KA, KB
from people import ansur, learning_set, nhanes
from population import features, grown, person
from raster import WORK, save, sheet, view
from tape import NHANES, Tape

T = None
def init():
    global T
    os.nice(10)
    from bodies import SymmetricGNM
    T = Tape(SymmetricGNM())

def look(job):
    z, keys = job
    try: return T.measure(z, keys, jac=False)[0]
    except ValueError: return np.full(len(keys), np.nan)

def load(name="population.npz"):
    p = np.load(WORK / name)
    m = {f: dict(height=p["height"][f], bmi=p["bmi"][f], curve=p["curve"][f], r=p["r"][f]) for f in (0, 1)}
    return p, m

def main(n=700):
    p, m = load("population_half.npz"); l = Learned(); r = np.random.default_rng(11)
    N = nhanes(); N = N[np.arange(len(N)) % 2 == 1].reset_index(drop=True)
    A = ansur(); L = learning_set()[0]; A = A[~A.index.isin(L.index) & (A.age >= 18)].reset_index(drop=True)
    keysN, keysA, jobs, who = [*NHANES, "bulk"], KA, [], []
    for f in (0, 1):
        w = (N.female == bool(f)) * N.sample_weight
        i = r.choice(len(N), n, p=w / w.sum())
        # stratified genes: the same distribution with far less luck in it
        g = lambda: r.permutation(np.sqrt(2) * __import__("scipy.special", fromlist=["x"]).erfinv(2 * (np.arange(n) + 0.5) / n - 1))
        age = N.age.to_numpy()[i]
        h, bmi = person(m, np.full(n, bool(f)), age, g(), g())
        F = features(h, bmi, age, bool(f))
        z = F @ p["M"][f].T + grown(F, np.stack([g() for _ in p["axes"]], 1), p["axes"]) @ p["D"][f].T
        jobs += [(x, keysN) for x in z]
        q = np.nonzero((A.female == bool(f)).to_numpy())[0]; q = r.choice(q, n, replace=False)
        B = A.iloc[q]; bm = (B.weight / B.stature**2).to_numpy()
        F = features(B.stature, bm, B.age, bool(f))
        z = F @ p["M"][f].T + l.M[f][:, 5] + grown(F, np.stack([g() for _ in p["axes"]], 1), p["axes"]) @ p["D"][f].T
        jobs += [(x, keysA) for x in z]
        who.append(B)
    t = time.time()
    with get_context("spawn").Pool(4, init) as pool: out = pool.map(look, jobs, chunksize=16)
    H = nhanes(); H = H[np.arange(len(H)) % 2 == 0]
    print(f"measured {len(jobs)} random bodies in {time.time() - t:.0f} s")
    for f in (0, 1):
        a = np.array(out[2 * n * f: 2 * n * f + n]) + [l.off_n[k] for k in keysN]
        a = np.c_[a[:, :4] * 100, a[:, 4] ** 3 * 1000, a[:, 4] ** 3 * 1000 / a[:, 0] ** 2]
        def stats(S):
            S = S[S.female == bool(f)]; w = S.sample_weight.to_numpy()
            s = np.c_[S[keysN[:4]].to_numpy() * 100, S.weight, S.weight / S.stature**2]
            mu = w @ s / w.sum(); return S, mu, np.sqrt(w @ (s - mu) ** 2 / w.sum()), w.sum() ** 2 / (w @ w)
        S, mu, sd, ne = stats(N); _, mu0, sd0, _ = stats(H)
        print(["men", "women"][f], f"against {len(S)} unseen residents (survey's own sampling error of an sd: {100 / np.sqrt(2 * ne):.1f}%); {np.isnan(a).any(1).sum()} bodies could not be measured")
        for j, k in enumerate(["height cm", "waist cm", "hip cm", "arm cm", "weight kg", "BMI"]):
            x = a[~np.isnan(a).any(1), j]
            print("   %-10s mean %6.1f vs %6.1f (%+.1f%%)   sd %5.2f vs %5.2f (%+.1f%%), and the half it learned from %5.2f (%+.1f%%)" % (k, x.mean(), mu[j], (x.mean() / mu[j] - 1) * 100, x.std(), sd[j], (x.std() / sd[j] - 1) * 100, sd0[j], (x.std() / sd0[j] - 1) * 100))
        a = np.array(out[2 * n * f + n: 2 * n * (f + 1)]) + [l.off[k] for k in keysA]
        s = who[f][keysA].to_numpy(float); ok = ~np.isnan(a).any(1)
        dm, ds = (a[ok].mean(0) / s.mean(0) - 1) * 100, (a[ok].std(0) / s.std(0) - 1) * 100
        print("   against %d unseen soldiers, %d measurements: mean off by %.1f%% on average, worst %s %+.1f%%; sd off by %.1f%% on average, within 5%%: %d, within 10%%: %d" % (
            len(s), len(keysA), np.abs(dm).mean(), keysA[np.abs(dm).argmax()], dm[np.abs(dm).argmax()], np.abs(ds).mean(), (np.abs(ds) <= 5).sum(), (np.abs(ds) <= 10).sum()))
        print("     sd error %: " + ", ".join(f"{k} {x:+.0f}" for k, x in sorted(zip(keysA, ds), key=lambda q: -abs(q[1]))[:14]))
        # how the measurements go together: correlations after taking out nothing
        ca, cs = np.corrcoef(a[ok].T), np.corrcoef(s.T); u = np.triu_indices(len(keysA), 1)
        print("     correlations between measurements: mean difference %.3f, 95th pct %.2f" % (np.abs(ca - cs)[u].mean(), np.percentile(np.abs(ca - cs)[u], 95)))

def stills():
    from bodies import SymmetricGNM
    p, m = load(); b = SymmetricGNM(); F = b.F[b.skin[b.F].all(1)]
    ax = list(p["axes"])
    for f in (1, 0):
        base = features(1.63 if f else 1.76, 25, 35, bool(f)) @ p["M"][f].T
        rows = []
        for yaw, sign in ((0, -2.5), (0, 2.5), (75, -2.5), (75, 2.5)):
            rows.append([view(b.shape(base + sign * p["D"][f][:, ax.index(k)])[0], F, yaw=yaw, size=(150, 350)) for k in ax[:16]])
        save(WORK / f"axes_{'women' if f else 'men'}.png", sheet(rows, 3))
    r = np.random.default_rng(4); rows = []
    for q in range(3):
        row = []
        for i in range(12):
            f = i % 2; age = r.integers(20, 75); h, bm = person(m, np.array([bool(f)]), np.array([age]), r.normal(size=1), r.normal(size=1))
            F = features(h, bm, np.array([age]), bool(f))
            z = F[0] @ p["M"][f].T + p["D"][f] @ grown(F, r.normal(size=(1, len(ax))), p["axes"])[0]
            row.append(view(b.shape(z)[0], F, yaw=25, size=(180, 380), centre=(0, 0.95, 0), span=2.0))
        rows.append(row)
    save(WORK / "random_people.png", sheet(rows, 3))

if __name__ == "__main__":
    stills() if "--stills" in sys.argv else main()
