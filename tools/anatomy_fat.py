"""Phase 3: how fat and lean mass divide over the body, from the body scans (DXA) of NHANES 2015-18 (age 18-59) and 2003-04 (all ages).
python3 -I tools/human-body/anatomy_fat.py -> work/anatomy/fat.json

For each sex, with s = (height - mean) / 7 cm, b = ln(BMI / 27) / 0.2, a = (age - 45) / 17, w = ln(waist / height), g = ln(upper arm / height)
and f = ln(fat share):
the log ratio of fat to lean in arms, legs and trunk, the visceral fat area at L4, and the shares of the lean mass. The head is left
out: the scanner cannot see fat beside so much bone and fills in an assumed share. Checks on people left out.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from raster import WORK

OUT = WORK / "anatomy"
STAT = {False: 1.753, True: 1.618}


def cycle(k):
    r = lambda f: pd.read_sas(WORK / f"nhanes/{f}_{k}.XPT")
    d = r("DXX")
    if "_MULT_" in d: d = d.groupby("SEQN").mean(numeric_only=True).reset_index()  # mean of the five imputations
    d = d.merge(r("DEMO")[["SEQN", "RIAGENDR", "RIDAGEYR", "WTMEC2YR"]], on="SEQN").merge(r("BMX"), on="SEQN")
    if k != "C": d = d.merge(r("DXXAG")[["SEQN", "DXXVFATA", "DXXVFATM"]], on="SEQN", how="left")
    d["old"] = float(k == "C"); return d[(d.RIDAGEYR >= 18)]


def data():
    d = pd.concat([cycle(k) for k in "JIC"], ignore_index=True); o = pd.DataFrame({"female": d.RIAGENDR == 2, "age": d.RIDAGEYR, "old": d.old, "w": d.WTMEC2YR, "h": d.BMXHT / 100, "kg": d.BMXWT, "waist": d.BMXWAIST / 100, "armc": d.BMXARMC / 100})
    two = lambda p: (d[f"DXXL{p[0]}{p[1:]}"] + d[f"DXXR{p[0]}{p[1:]}"]) / 1e3; lean = lambda q: (d[f"DXDL{q}LE"] + d[f"DXDR{q}LE"]) / 1e3
    o["fat_arm"], o["fat_leg"], o["fat_trunk"], o["fat_head"] = two("AFAT"), two("LFAT"), d.DXXTRFAT / 1e3, d.DXXHEFAT / 1e3
    o["lean_arm"], o["lean_leg"], o["lean_trunk"], o["lean_head"] = lean("A"), lean("L"), d.DXDTRLE / 1e3, d.DXDHELE / 1e3
    o["fat"], o["lean"], o["vat"], o["vat_g"], o["tri"], o["sub"] = d.DXDTOFAT / 1e3, d.DXDTOLE / 1e3, d.DXXVFATA, d.DXXVFATM, d.get("BMXTRI"), d.get("BMXSUB")
    return o.dropna(subset=["h", "kg", "waist", "armc", "fat", "lean", "fat_arm", "fat_leg", "fat_trunk"]).reset_index(drop=True)


def design(o, sex):
    s, b, a = (o.h - STAT[sex]) / 0.07, np.log(o.kg / o.h**2 / 27) / 0.2, (np.minimum(o.age, 80) - 45) / 17; w = np.log(o.waist / o.h / 0.57) / 0.14; f = np.log(o.fat / (o.fat + o.lean) / (0.4 if sex else 0.28)) / 0.2
    g = np.log(o.armc / o.h / 0.2) / 0.12
    return np.stack([np.ones(len(o)), s, b, b * b, a, a * a, w, g, f, f * f], 1)


def main():
    o = data(); print(len(o), "adults"); out = {"columns": "1 s b b^2 a a^2 w g f f^2".split(), "stature": [STAT[False], STAT[True]], "sexes": {}}; test = np.random.default_rng(5).random(len(o)) < 0.25
    share = lambda q: np.log(q.fat / (q.fat + q.lean))
    T = {"fat": share, "arm": lambda q: np.log(q.fat_arm / q.lean_arm), "leg": lambda q: np.log(q.fat_leg / q.lean_leg), "trunk": lambda q: np.log(q.fat_trunk / q.lean_trunk), "vat": lambda q: np.log(q.vat),
         "leanArm": lambda q: np.log(q.lean_arm / q.lean), "leanLeg": lambda q: np.log(q.lean_leg / q.lean), "tri": lambda q: np.log(q.tri), "sub": lambda q: np.log(q["sub"])}
    for sex in (False, True):
        m = (o.female == sex).to_numpy(); q = o[m]; X = design(q, sex); t = test[m]; res = {}
        for k, fn in T.items():
            y = fn(q).to_numpy(float); ok = np.isfinite(y); A = X if k in ("vat", "tri", "sub") else np.c_[X, q.old]
            if k == "fat": A = np.c_[X[:, :8], 0 * X[:, 8:], q.old]  # the fat share itself: not from the fat share
            W = np.sqrt(q.w.to_numpy())[:, None]; c = np.linalg.lstsq((A * W)[ok & ~t], (y[:, None] * W)[ok & ~t], rcond=None)[0][:, 0]; e = (y - A @ c)[ok & t]; res[k] = [round(float(v), 5) for v in c[:10]]
            print("woman" if sex else "man  ", f"{k:8s} n {ok.sum():5d}  people left out: spread {100 * np.std(y[ok & t]):5.1f} %  after the model {100 * e.std():5.1f} %  bias {100 * e.mean():5.1f} %")
        c = np.array(res["fat"]); own = 100 * np.exp(X[:, :8] @ c[:8]); e = own - 100 * q.fat / (q.fat + q.lean); new = (q.old == 0).to_numpy(); print("   this model for the fat share against the newer scans: %+.1f points, spread %.1f; by BMI" % (np.average(e[new], weights=q.w[new]), e[new].std()), [round(float(np.average(e[g & new], weights=q.w[g & new])), 1) for g in [(q.kg / q.h**2).between(*r) for r in ((15, 22), (22, 27), (27, 32), (32, 60))]])
        rfm = (76 if sex else 64) - 20 * q.h / q.waist; e = rfm - 100 * q.fat / (q.fat + q.lean); print("   waist-height rule for the fat share against the scans: %+.1f points, spread %.1f; by BMI" % (np.average(e, weights=q.w), e.std()), [round(float(np.average(e[g], weights=q.w[g])), 1) for g in [(q.kg / q.h**2).between(*r) for r in ((15, 22), (22, 27), (27, 32), (32, 60))]])
        out["sexes"]["female" if sex else "male"] = res; b = q[(q.kg / q.h**2).between(20, 24) & (q.age < 45) & (q.old == 0)]; print("   BMI 20-24, under 45: fat %.1f kg of %.1f; arms %.1f legs %.1f trunk %.1f head %.1f; lean %.1f; visceral %.0f cm2" % tuple(np.average(b[k].fillna(b[k].mean()), weights=b.w) for k in ("fat", "kg", "fat_arm", "fat_leg", "fat_trunk", "fat_head", "lean", "vat")))
    json.dump(out, open(OUT / "fat.json", "w")); print("saved")


if __name__ == "__main__":
    main()
