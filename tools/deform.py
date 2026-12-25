"""Phase 0: the same two people bent at shoulder, elbow, hip and knee in each body.  python3 -I tools/human-body/deform.py

Numbers per pose: change of body volume, and the area of the cut through the joint along its bisecting plane, divided by
the area of a limb that keeps its shape (area at rest / cos(angle / 2)). 1.0 keeps the limb's thickness, 0.5 has lost half.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

import raster
from bodies import GNM, MHR, Current, euler_q, qmul, rotvec
from people import sample
from raster import WORK
from tape import Tape

D = np.pi / 180
X, Z = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
# pose: [(joint, world axis, degrees)], the joint to cut, its angle
POSES = {
    "elbow 90": ([("r_elbow", -X, 90)], "r_elbow", 90), "elbow 140": ([("r_elbow", -X, 140)], "r_elbow", 140),
    "arm out 90": ([("r_clav", -Z, 12), ("r_shoulder", -Z, 78 - 9)], "r_shoulder", 0),
    "arm up 160": ([("r_clav", -Z, 30), ("r_shoulder", -Z, 130 - 9)], "r_shoulder", 0),
    "knee 90": ([("r_knee", X, 90)], "r_knee", 90), "knee 140": ([("r_knee", X, 140)], "r_knee", 140),
    "hip 90": ([("r_hip", -X, 90), ("r_knee", X, 90)], "r_hip", 90),
    "hip 120": ([("r_hip", -X, 120), ("r_knee", X, 120)], "r_hip", 120),
    "palm turned 150": ([("r_wrist", "arm", 150)], "r_wrist", 0),
}
GJ = {"r_elbow": "right_elbow", "r_clav": "right_shoulder", "r_shoulder": "right_arm", "r_knee": "right_knee", "r_hip": "right_leg", "r_wrist": "right_hand"}
BJ = {"r_elbow": 12, "r_clav": 10, "r_shoulder": 11, "r_knee": 19, "r_hip": 18, "r_wrist": 13}
MJ = {"r_elbow": ("r_lowarm", ["r_elbow_bend"]), "r_clav": ("r_clavicle", ["r_clavicle_rx", "r_clavicle_ry", "r_clavicle_rz"]),
      "r_shoulder": ("r_uparm", ["r_uparm_twist", "r_uparm_ry", "r_uparm_rz"]), "r_knee": ("r_lowleg", ["r_knee_bend"]),
      "r_hip": ("r_upleg", ["r_upleg_twist", "r_upleg_ry", "r_upleg_rz"]), "r_wrist": ("r_wrist_twist", ["r_lowarm_twist"])}


def world_rotations(parent, local):
    G = np.empty((len(parent), 3, 3))
    for i, p in enumerate(parent):
        G[i] = rotvec(local.get(i, np.zeros(3))) if p < 0 else G[p] @ rotvec(local.get(i, np.zeros(3)))
    return G


def log(R):
    a = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w / (np.linalg.norm(w) or 1) * a


def bend_local(parent, local, moves, idx, arm):
    """Rotate joints (with everything below them) about world axes, on top of a pose given as local rotation vectors."""
    local = dict(local)
    for j, ax, deg in moves:
        i = idx[j]
        G = world_rotations(parent, local)
        W = rotvec((arm if isinstance(ax, str) else ax) * deg * D)
        Gp = G[parent[i]]
        local[i] = log(Gp.T @ W @ G[i])
    return local


class Posable:
    def __init__(self, body, z, correct=True):
        self.b, self.z = body, z
        self.kind = type(body).__name__
        self.correct = correct

    def standing(self):
        return self.pose([])

    def pose(self, moves):
        b = self.b
        if self.kind == "GNM":
            base = {b.jid[k]: v for k, v in b.standing().items()}
            V, J = b.V0 + np.tensordot(self.z.astype(np.float32), b.Bv0, 1), b.J0 + np.tensordot(self.z.astype(np.float32), b.Bj0, 1)
            G = world_rotations(b.parent, base)
            fore = G[b.jid["right_elbow"]] @ (b.J0[b.jid["right_hand"]] - b.J0[b.jid["right_elbow"]])
            loc = bend_local(b.parent, base, moves, {k: b.jid[v] for k, v in GJ.items()}, fore / np.linalg.norm(fore))
            G, Dd = b.transforms({b.jn[k]: v for k, v in loc.items()})
            b._M = np.tensordot(b.W.T, Dd.astype(np.float32), 1)
            V, J = b.posed(V, J, G, Dd)
            return V.astype(float), J.astype(float)
        if self.kind == "Current":
            V, J = b.rest(b.params(self.z))
            par = np.array([-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20])
            G = world_rotations(par, b.pose)
            fore = G[12] @ (b.J0[13] - b.J0[12])
            return b.skinned(V, J, bend_local(par, b.pose, moves, BJ, fore / np.linalg.norm(fore)))
        p = dict(b.pose)
        for j, ax, deg in moves:
            joint, names = MJ[j]
            i = b.jid[joint]
            T, Q, _, _ = b.state(p)
            if isinstance(ax, str) or j in ("r_elbow", "r_knee"):  # MHR's own hinge or twist axis; pick the sign that flexes
                def tip(s):
                    q = {**p, names[0]: p.get(names[0], 0) + s * deg * D}
                    t = b.state(q)[0]
                    return t[b.jid["r_wrist" if j == "r_elbow" else "r_foot"]][2] * (1 if j == "r_elbow" else -1)
                s = 1 if isinstance(ax, str) or tip(1) > tip(-1) else -1
                p[names[0]] = p.get(names[0], 0) + s * deg * D
                continue
            h = deg * D / 2
            want = qmul(np.append(ax * np.sin(h), np.cos(h)), Q[i])
            x0 = np.array([p.get(n, 0.0) for n in names])
            # only this joint moves, so solve its own rotation below the fixed parent
            par, rows = b.r["joint_parents"][i], slice(7 * i + 3, 7 * i + 6)
            cols = [b.pid[n] for n in names]
            PT = b.r["parameter_transform"][rows].astype(float)
            rest = PT @ np.array([p.get(str(n), 0.0) for n in b.r["parameter_names"]]) - PT[:, cols] @ x0
            pre = qmul(Q[par], b.r["joint_prerotations"][i].astype(float))

            def f(x):
                q = qmul(pre, euler_q(rest + PT[:, cols] @ x))
                return q - want if q @ want > 0 else q + want

            best = min((least_squares(f, x0 + d) for d in ([0, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0])), key=lambda r: r.cost)
            p.update(zip(names, best.x))
            self.miss = max(getattr(self, "miss", 0), np.degrees(2 * np.sqrt(2 * best.cost)))
        C, b.C = b.C, b.C if self.correct else None
        out = b.full(self.z, p)
        b.C = C
        return out


def area(t, V, J, joint, angle, deg):
    """Outline area of the cut through a joint, in the plane that halves the angle between its two segments."""
    a, c, e = {"r_elbow": ("r_shoulder", "r_elbow", "r_wrist"), "r_knee": ("r_hip", "r_knee", "r_ankle")}[joint]
    j = lambda n: J[t.b.joint(n)]
    u, w = j(c) - j(a), j(e) - j(c)
    n = u / np.linalg.norm(u) + w / np.linalg.norm(w)
    n /= np.linalg.norm(n)
    ed = t.edges["arm" if joint == "r_elbow" else "lower_thigh"]
    p, _ = t.cut(V, ed, n, j(c) @ n, None)
    r = 0.09 if joint == "r_elbow" else 0.13
    p = p[np.linalg.norm(p - j(c), axis=1) < r]
    s = np.cross(n, X)
    q = np.stack([p @ X, p @ (s / np.linalg.norm(s))], 1)
    return ConvexHull(q).volume


def main():
    a, ia, _, _ = sample()
    P = a.iloc[ia].reset_index(drop=True)
    from tape import GATE
    who = {}
    for f in (True, False):
        d = P[P.female == f]
        x = d[list(GATE)]
        who[f] = int((((x - x.mean()) / x.std()) ** 2).sum(axis=1).idxmin())
    g, m = GNM(), MHR(correctives=True)
    fg, fm, fc = (np.load(WORK / f"fit_{n}.npz")["z"] if (WORK / f"fit_{n}.npz").exists() else None for n in ("gnm", "mhr", "current"))
    stills = {}
    print("%-6s %-22s" % ("", "") + "".join("%16s" % p for p in POSES))
    for f, i in who.items():
        cur = Current("female" if f else "male")
        bodies = [("GNM", Posable(g, fg[i]), Tape(g)), ("MHR + correctives", Posable(m, fm[i]), Tape(m)), ("MHR skinning only", Posable(m, fm[i], False), Tape(m))]
        bodies += [("Current", Posable(cur, fc[i][:9]), Tape(cur))] if fc is not None else []
        for name, b, t in bodies:
            t.jac = False
            V0, J0 = b.standing()
            vol0 = t.volume(V0)
            row = []
            for pn, (moves, joint, ang) in POSES.items():
                V, J = b.pose(moves)
                s = "%+.0f ml" % ((t.volume(V) - vol0) * 1000)
                if joint in ("r_elbow", "r_knee"):
                    s += " %.2f" % (area(t, V, J, joint, ang, ang) / (area(t, V0, J0, joint, 0, 0) / np.cos(ang * D / 2)))
                row.append(s)
                if name != "MHR skinning only":
                    stills[f, name, pn] = (V, t.b.F, J, V[t.b.skin, 1].min())
            print("%-6s %-22s" % ("woman" if f else "man", name) + "".join("%16s" % r for r in row) + ("  pose error %.1f deg" % b.miss if hasattr(b, "miss") else ""), flush=True)
    views = {"elbow 140": ("r_elbow", 70, 0.5), "arm up 160": ("r_shoulder", 0, 0.7), "arm out 90": ("r_shoulder", 0, 0.7), "knee 140": ("r_knee", 70, 0.8), "hip 90": ("r_hip", 60, 0.9), "palm turned 150": ("r_elbow", 60, 0.6)}
    for f in who:
        rows = []
        for name in ("Current", "GNM", "MHR + correctives")[fc is None:]:
            t = {"Current": Current("female" if f else "male"), "GNM": g, "MHR + correctives": m}[name]
            rows.append([raster.view(stills[f, name, p][0], stills[f, name, p][1], yaw, size=(330, 330), centre=stills[f, name, p][2][t.joint(j)], span=sp) for p, (j, yaw, sp) in views.items()])
        raster.save(WORK / f"deform_{'woman' if f else 'man'}.png", raster.sheet(rows))


if __name__ == "__main__":
    main()
