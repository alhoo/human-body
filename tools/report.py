"""Scores the fits.  python3 -I tools/human-body/report.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from people import sample
from raster import WORK
from tape import GATE, HELD_OUT, NHANES

a, ia, b, ib = sample()
A, B = a.iloc[ia], b.iloc[ib]
n = len(ia)
sex = lambda d: d.female.to_numpy(float)[:, None]
X = lambda d, k: np.concatenate([np.ones((len(d), 1)), sex(d), d[k].to_numpy(float), d[k].to_numpy(float) ** 2], 1)


def regress(full, used, d, xk, y):
    """Yardstick: the best a quadratic regression on everybody not in the sample can do from the same inputs."""
    tr = full.drop(full.index[used])
    return X(d, xk) @ np.linalg.lstsq(X(tr, xk), tr[y].to_numpy(float), rcond=None)[0]


def ci(p, n):
    s = 1.96 * np.sqrt(p * (1 - p) / n + 0.96 / n**2) / (1 + 3.84 / n)
    m = (p + 1.92 / n) / (1 + 3.84 / n)
    return f"{p:6.1%} ({max(0, m - s):.1%}-{min(1, m + s):.1%})"


ta, tb = A[list(GATE)].to_numpy(float), B[list(NHANES)].to_numpy(float)
bmi = lambda d: (d.weight / d.stature**2).to_numpy(float)
ma, mb = bmi(A), bmi(B)
print(f"sample: ANSUR BMI {ma.min():.0f}-{ma.max():.0f}, NHANES BMI {mb.min():.0f}-{mb.max():.0f} ({np.mean(mb >= 30):.0%} at 30+), ages {B.age.min():.0f}-{B.age.max():.0f}\n")
for name in sys.argv[1:] or ["gnm", "mhr", "current"]:
    f = np.load(WORK / f"fit_{name}.npz")
    ea, eb = (f["va"] - ta) * 1000, (f["vb"] - tb) * 1000
    wa, wb = np.abs(ea).max(1), np.abs(eb).max(1)
    z = f["z"]
    print(f"=== {name}")
    print("gate, all measurements within 10 mm: both", ci(np.mean(np.r_[wa, wb] <= 10), 2 * n), "| ANSUR (12)", ci(np.mean(wa <= 10), n), "| NHANES (4)", ci(np.mean(wb <= 10), n))
    print("  worst measurement, median / 95th pct mm: ANSUR %.1f / %.1f, NHANES %.1f / %.1f" % (*np.percentile(wa, [50, 95]), *np.percentile(wb, [50, 95])))
    print("  how unusual the person is to the model, median squared distance: ANSUR %.0f (12 expected), NHANES %.0f (4 expected); beyond the 99%% limit %.0f%% / %.0f%%"
          % (np.median(f["maha"][:n]), np.median(f["maha"][n:]), 100 * np.mean(f["maha"][:n] > 26.2), 100 * np.mean(f["maha"][n:] > 13.3)))
    print("  parameters at the 3 sd limit: %.2f per ANSUR person; largest |z| median %.1f" % ((np.abs(z[:n]) > 2.999).sum(1).mean(), np.median(np.abs(z[:n]).max(1))))
    print("  %-20s %8s %8s" % ("gate mm", "mean err", "95th |e|"), " | ANSUR women, men within 10: %.0f%% %.0f%%" % tuple(100 * np.mean(wa[A.female.to_numpy() == s] <= 10) for s in (True, False)))
    for i, k in enumerate(GATE):
        print("  %-20s %8.1f %8.1f" % (k, ea[:, i].mean(), np.percentile(np.abs(ea[:, i]), 95)))
    print("  %-20s %8s %8s %8s   regression sd" % ("held out mm", "bias", "sd", "MAE"))
    for i, k in enumerate(HELD_OUT):
        e = (f["held"][:, i] - A[k].to_numpy(float)) * 1000
        r = (regress(a, ia, A, list(GATE), k) - A[k].to_numpy(float)) * 1000
        print("  %-20s %8.1f %8.1f %8.1f   %.1f" % (k, e.mean(), e.std(), np.abs(e).mean(), r.std()))
    for lab, d, v, full, used, ks in (("ANSUR", A, f["volume"][:n], a, ia, list(GATE)), ("NHANES", B, f["volume"][n:], b, ib, list(NHANES))):
        w = d.weight.to_numpy(float)
        e = v / w - 1
        r = regress(full, used, d, ks, "weight") / w - 1
        print("  weight from volume (1.00 kg/l), %-6s bias %+.1f%%, sd %.1f%% (regression sd %.1f%%), women %+.1f%% men %+.1f%%" % (lab, 100 * e.mean(), 100 * e.std(), 100 * r.std(), *(100 * e[d.female.to_numpy() == s].mean() for s in (True, False))))
    hi = mb >= 35
    print("  NHANES BMI 35+ (n=%d): within 10 mm %.0f%%, weight bias %+.1f%%\n" % (hi.sum(), 100 * np.mean(wb[hi] <= 10), 100 * (f["volume"][n:] / B.weight.to_numpy(float) - 1)[hi].mean()))
