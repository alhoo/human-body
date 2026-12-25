"""Phase 2: write the skeleton and skin weights for the browser.   python3 -I tools/human-body/export_rig.py -> experiments/human-body/model/rig.*

Bodies are exported standing (arms down), but they are skinned from GNM's own rest pose, arms at 45 degrees, where clothes can be
cut without the arms touching the trunk. rig.json therefore holds the rotations of the standing pose, which the browser undoes.
Each vertex keeps its four strongest joints. rig-fixtures.json has poses computed here with all weights, to check the browser.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from bodies import R, SymmetricGNM, rotvec
from check_population import load
from export import OUT, kept
from population import features, grown

FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
unit = lambda v: v / np.linalg.norm(v)


def finger_axes(b):
    """Axis per finger joint, at rest, about which a positive turn bends the finger into the palm; and the one that spreads it."""
    J, out = b.J0.astype(float), {}
    for s in ("left", "right"):
        j = lambda f, i: J[b.jid[f"{s}_hand_{f}_{i}"]]
        across = j("index", 1) - j("pinky", 1)
        palm = np.cross(j("middle", 2) - j("middle", 1), across)
        # the thumb lies on the palm's side of the knuckles
        palm = unit(palm) * np.sign(palm @ (j("thumb", 4) - (j("index", 1) + j("pinky", 1)) / 2))
        for f in FINGERS:
            for i in (1, 2, 3):
                d = unit(j(f, i + 1) - j(f, i))
                into = palm if f != "thumb" else unit(palm - 0.9 * unit(across))  # a thumb bends across the palm
                flex = unit(np.cross(d, into))
                out[f"{s}_hand_{f}_{i}"] = dict(flex=flex.round(5).tolist(), spread=unit(np.cross(flex, d)).round(5).tolist())
    return out


def landmarks(b, keep, eyes, names):
    """The crotch, and the same points of the face that the character generator measures on its heads (bases.js), as vertex numbers."""
    V, skin = b.V0[keep], b.skin[keep]
    x, y, z = V.T
    eye_y = (b.J0[b.jid["left_eye"], 1] + b.J0[b.jid["right_eye"], 1]) / 2
    pick = lambda mask, score: int(np.nonzero(mask & skin)[0][np.argmax(score[mask & skin])])
    nose = pick((abs(x) < 0.012) & (y < eye_y - 0.01) & (y > eye_y - 0.08), z)
    chin = pick((abs(x) < 0.015) & (y < y[nose]) & (y > eye_y - 0.2) & (z > z[nose] - 0.035), -y)
    ear = lambda s: pick((y > eye_y - 0.05) & (y < eye_y + 0.01) & (abs(x) < 0.12), s * x)
    lips = eyes["vertex_groups"][[i for i, n in enumerate(names) if "lip" in n]][:, keep].max(0) > 0.5 if any("lip" in n for n in names) else None
    m = np.nonzero(lips & (abs(x) < 0.004))[0]
    from tape import Tape
    crotch = int(np.searchsorted(keep, Tape(b).L["crotch"]))
    out = dict(crotch=crotch, top=pick(y > 0, y), nose=nose, chin=chin, earL=ear(1), earR=ear(-1), back=pick((abs(x) < 0.02) & (abs(y - eye_y - 0.02) < 0.02), -z),
               mouth=int(m[np.argmin(abs(y[m] - np.median(y[m])))]))
    print("landmarks:", {k: V[v].round(3).tolist() for k, v in out.items()}, "eyes at", round(float(eye_y), 3))
    return out


def main():
    p, _ = load()
    b = SymmetricGNM()
    keep, F, eyes, names, eye = kept(b)
    W = b.W[:, keep].T
    top = np.argsort(-W, 1)[:, :4]
    w = np.take_along_axis(W, top, 1)
    print("weight outside the four strongest joints: mean %.4f %%, worst %.1f %%" % ((1 - w.sum(1).mean()) * 100, (1 - w.sum(1).min()) * 100))
    w /= w.sum(1, keepdims=True)
    q = np.round(w * 65535).astype(np.uint16)
    (OUT / "rig.bin").write_bytes(top.astype(np.uint8).tobytes() + q.tobytes())
    G, D = b.transforms(b.standing())
    helpers = [dict(name=f"{b.jn[b.ctrl[d]]}_twist_{(d - 64) % 3 + 1}", on=b.jn[b.ctrl[d]], follows=b.jn[b.driver[d]], share=round(float(b.frac[d]), 3)) for d in range(len(b.jn), len(D))]
    # the shoulder cap and the hip do not turn with the limb: share 0
    helpers += [dict(name=f"{b.jn[d]}_twist_0", on=b.jn[d], follows=b.jn[d], share=0.0) for d in range(len(b.jn)) if b.driver[d] == d and b.frac[d] == 0]
    rd = lambda a, k=6: np.round(np.asarray(a, float), k).tolist()
    # joints at rest are linear in the same coefficients as the standing ones
    flip = np.array([-1, 1, 1.0]); swap = [b.jid[n.replace("left", "#").replace("right", "left").replace("#", "right")] for n in b.jn]
    J0 = (b.J0 + b.J0[swap] * flip) / 2
    Bj = b.Bj0.transpose(1, 2, 0); Bj = (Bj + Bj[swap] * flip[:, None]) / 2
    rig = dict(joints=b.jn, parents=b.parent.tolist(), helpers=helpers, axes=rd(b.axes[: len(b.jn)], 5), standing=rd(D), sexes={},
               fingers=finger_axes(b), landmarks=landmarks(b, keep, eyes, names),
               lips=np.nonzero(eyes["vertex_groups"][[names.index("upper_lip"), names.index("lower_lip")]][:, keep].max(0) > 0.5)[0].tolist(),
               pupils=np.nonzero(eyes["vertex_groups"][names.index("pupils")][keep] > 0.5)[0].tolist())
    fixtures, r = [], np.random.default_rng(4)
    V0 = (b.V0 + b.V0[b.mirror] * flip) / 2
    for f, sex in ((0, "male"), (1, "female")):
        C = np.concatenate([p["M"][f], p["D"][f]], 1)
        J = np.einsum("jck,kq->jcq", Bj, C)
        rig["sexes"][sex] = dict(joints=rd(J0 + J[:, :, 0], 5), jointShapes=rd(J[:, :, 1:].transpose(2, 0, 1), 5))
        axes = [str(x) for x in p["axes"]]
        for k in range(4):
            body = dict(age=int(r.integers(20, 75)), height=round(float(r.normal(1.76 - 0.13 * f, 0.07)), 4), bmi=round(float(np.exp(r.normal(3.3, 0.2))), 3))
            g = r.normal(size=len(axes)).round(4)
            X = features(body["height"], body["bmi"], body["age"], bool(f))
            z = X @ p["M"][f].T + p["D"][f] @ grown(X[None], g[None], axes)[0]
            V = V0 + np.tensordot(z, b.Bv0, 1); V = V.astype(float)
            V = (V + V[b.mirror] * flip) / 2
            pose = {n: rd(r.normal(size=3) * (0.12 if n.startswith(("hips", "spine", "neck", "head", "left_shoulder", "right_shoulder")) else 0.15 if "hand_" in n else 0.45), 4)
                    for n in b.jn if not n.endswith(("_4", "eye"))} if k else {}
            for n in pose:  # an elbow only bends; turning the forearm belongs to the hand
                if n.endswith("elbow"):
                    ax = b.axes[b.jid[n]]; v = np.array(pose[n]); pose[n] = rd(v - ax * (v @ ax), 6)
            Gp, Dp = b.transforms({n: np.array(v) for n, v in pose.items()})
            b._M = np.tensordot(b.W.T, Dp.astype(np.float32), 1)
            P, Jp = b.posed(V.astype(np.float32), J0 + Bj @ z, Gp, Dp)
            pick = np.sort(r.choice(len(keep), 160, replace=False))
            fixtures.append(dict(sex=sex, body=body, axes=dict(zip(axes, g.tolist())), pose=pose, vertices=pick.tolist(), positions=rd(P[keep][pick], 5), joints=rd(Jp, 5)))
    (OUT / "rig.json").write_text(json.dumps(rig, separators=(",", ":")))
    (OUT.parent / "rig-fixtures.json").write_text(json.dumps(fixtures, separators=(",", ":")))
    print("rig.json %.0f KB, rig.bin %.0f KB, %d reference poses" % ((OUT / "rig.json").stat().st_size / 1e3, (OUT / "rig.bin").stat().st_size / 1e3, len(fixtures)))
    for s in ("left",):
        for k, v in rig["fingers"].items():
            if k.startswith(s): print(k, v)


if __name__ == "__main__":
    main()
