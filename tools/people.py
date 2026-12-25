"""The 500 adults of the Phase 0 gate: 250 soldiers (ANSUR II, 12 measurements) and 250 US residents (NHANES 2017-18, 4)."""

import numpy as np
import pandas as pd

from raster import WORK
from tape import GATE, HELD_OUT, MORE, NHANES, NHANES_MORE


def ansur():
    d = pd.concat([pd.read_csv(WORK / f"ansur/ANSUR_II_{s}_Public.csv", encoding="latin1").assign(female=s == "FEMALE") for s in ("MALE", "FEMALE")], ignore_index=True)
    out = d[["female", "Age"]].rename(columns={"Age": "age"})
    for k, c in {**GATE, **HELD_OUT, **MORE}.items():
        out[k] = d[c] / 1000
    out["weight"] = d["weightkg"] / 10
    out["asian"] = d["DODRace"] == 4
    out["bulk"] = np.cbrt(out.weight / 1000)
    return out


def nhanes():
    d = pd.read_sas(WORK / "nhanes/BMX_J.XPT").merge(pd.read_sas(WORK / "nhanes/DEMO_J.XPT"), on="SEQN")
    d = d[(d.RIDAGEYR >= 18) & (d.RIDEXPRG != 1)].dropna(subset=[*NHANES.values(), "BMXWT"]).reset_index(drop=True)
    out = pd.DataFrame({"female": d.RIAGENDR == 2, "age": d.RIDAGEYR, "sample_weight": d.WTMEC2YR, "weight": d.BMXWT, "asian": d.RIDRETH3 == 6})
    out["bulk"] = np.cbrt(out.weight / 1000)
    for k, c in {**NHANES, **NHANES_MORE}.items():
        out[k] = d[c] / 100
    return out


def sample(n=250, seed=20261223):
    """n from each survey: half women in ANSUR II; NHANES by its own sampling weights, so it mirrors US adults."""
    r = np.random.default_rng(seed)
    a, b = ansur(), nhanes()
    ia = np.concatenate([r.choice(np.nonzero(a.female == f)[0], n // 2, replace=False) for f in (False, True)])
    ib = r.choice(len(b), n, replace=False, p=b.sample_weight / b.sample_weight.sum())
    return a, ia, b, ib


def learning_set(na=350, nb=500, seed=7):
    """People for learn.py: adults outside the gate's sample, so that the gate stays a test. na soldiers per sex, nb residents."""
    a, ia, b, ib = sample()
    r = np.random.default_rng(seed)
    free = lambda d, used: ~d.index.isin(used) & (d.age >= 18)
    ja = np.concatenate([r.choice(np.nonzero(free(a, ia) & (a.female == f))[0], na, replace=False) for f in (False, True)])
    ok = free(b, ib) & b[list(NHANES_MORE)].notna().all(axis=1)
    w = b.sample_weight * ok
    return a.iloc[ja], b.iloc[r.choice(len(b), nb, replace=False, p=w / w.sum())]
