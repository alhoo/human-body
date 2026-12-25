"""Phase 3: pose and shape GNM Body onto the skin and joints of the BodyParts3D man.   python3 -I tools/human-body/anatomy_fit.py -> work/anatomy/fit.npz

Closest-point fit (Gauss-Newton) of GNM's 161 shape numbers and its joint rotations. Joint centres measured on the bones (femoral
head, condyles, humeral head, finger joints...) hold the skeleton in place where skin alone would not.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.spatial import cKDTree
from bodies import SymmetricGNM, rotvec
from check_population import load
from population import features
from raster import WORK, normals

OUT = WORK / "anatomy"
FINGER = dict(thumb="thumb", index="index finger", middle="middle finger", ring="ring finger", pinky="little finger")
META = dict(thumb="first", index="second", middle="third", ring="fourth", pinky="fifth")


class Parts:
    def __init__(self):
        self.d = np.load(OUT / "parts.npz"); self.t = self.d["table"]

    def pick(self, label=None, side=None, layer=None, exact=None):
        return [k for k, t in enumerate(self.t) if (label is None or t[2] == label) and (side is None or int(t[3]) == side) and (layer is None or t[1] == layer) and (exact is None or t[4].lower() == exact)]

    def mesh(self, ks):
        V, F, n = [], [], 0
        for k in ks:
            v, f = self.d[f"v{k}"].astype(float), self.d[f"f{k}"].astype(np.int64)
            V.append(v); F.append(f + n); n += len(v)
        return np.concatenate(V), np.concatenate(F)


def sphere(P):
    A = np.c_[2 * P, np.ones(len(P))]; x = np.linalg.lstsq(A, (P**2).sum(1), rcond=None)[0]
    return x[:3]


def ends(V):
    """Both ends of a long bone along its main axis, and the axis from the upper to the lower end."""
    c = V.mean(0); a = np.linalg.svd(V[:: max(1, len(V) // 3000)] - c, full_matrices=False)[2][0]
    a = a * -np.sign(a[1]); s = (V - c) @ a
    return V[s < s.min() + 0.06 * np.ptp(s)].mean(0), V[s > s.max() - 0.06 * np.ptp(s)].mean(0), a


def joints(p):
    """Joint centres from the bones of the left side: {GNM joint: (point, weight)}."""
    out = {}
    v = lambda label, **k: p.mesh(p.pick(label, 1, **k))[0]
    fem, hum, tib, talus, uln, rad = (v(k) for k in ("femur", "humerus", "tibia", "talus", "ulna", "radius"))
    # femoral head: the innermost upper part; humeral head: the inner upper part
    top = fem[fem[:, 1] > fem[:, 1].max() - 0.05]; head = top[top[:, 0] < top[:, 0].min() + 0.03]; out["left_leg"] = sphere(head)
    top = hum[hum[:, 1] > hum[:, 1].max() - 0.035]; head = top[top[:, 0] < np.median(top[:, 0])]; out["left_arm"] = sphere(head)
    low = fem[fem[:, 1] < fem[:, 1].min() + 0.035]; back = low[low[:, 2] < np.median(low[:, 2])]; out["left_knee"] = np.array([low[:, 0].mean(), back[:, 1].mean(), back[:, 2].mean()])
    out["left_foot"] = np.array([talus[:, 0].mean(), talus[:, 1].max() - 0.016, talus[talus[:, 1] > talus[:, 1].max() - 0.012][:, 2].mean()])
    low = hum[hum[:, 1] < hum[:, 1].min() + 0.022]; out["left_elbow"] = low.mean(0)
    carp = p.mesh(p.pick("carpals", 1))[0]; r0, r1, _ = ends(rad)
    out["left_hand"] = 0.5 * (r1 + carp[carp[:, 1] > np.percentile(carp[:, 1], 70)].mean(0))
    for f in FINGER:
        m = v(f"{META[f]} metacarpal bone"); a = ends(m)
        px = v(f"proximal phalanx of {FINGER[f]}"); b = ends(px)
        ds = v(f"distal phalanx of {FINGER[f]}"); d = ends(ds)
        if f == "thumb":
            out.update({"left_hand_thumb_1": a[0], "left_hand_thumb_2": (a[1] + b[0]) / 2, "left_hand_thumb_3": (b[1] + d[0]) / 2, "left_hand_thumb_4": d[1]})
        else:
            md = ends(v(f"middle phalanx of {FINGER[f]}"))
            out.update({f"left_hand_{f}_1": (a[1] + b[0]) / 2, f"left_hand_{f}_2": (b[1] + md[0]) / 2, f"left_hand_{f}_3": (md[1] + d[0]) / 2, f"left_hand_{f}_4": d[1]})
    eye = p.mesh(p.pick("eye", 1))[0]; out["left_eye"] = (eye.min(0) + eye.max(0)) / 2
    for k in list(out):
        out[k.replace("left", "right")] = out[k] * [-1, 1, 1]
    return out


class Fit:
    def __init__(self):
        self.b = b = SymmetricGNM()
        flip = np.array([-1, 1, 1.0], np.float32)
        swap = [b.jid[n.replace("left", "#").replace("right", "left").replace("#", "right")] for n in b.jn]
        self.V0 = (b.V0 + b.V0[b.mirror] * flip) / 2; self.J0 = (b.J0 + b.J0[swap] * flip) / 2
        self.Bv = np.stack([(v + v[b.mirror] * flip) / 2 for v in b.Bv0]); self.Bj = np.stack([(v + v[swap] * flip) / 2 for v in b.Bj0])
        self.move = [n for n in b.jn if not n.endswith(("_4", "eye")) and not n.startswith("right") and n != b.jn[0]]
        self.root = b.jn[0]

    def pose(self, w):
        """w: rotation vectors of the left and middle joints -> symmetric pose."""
        p = {}
        for n, r in zip(self.move, w.reshape(-1, 3)):
            if n.startswith("left"):
                p[n] = r; p[n.replace("left", "right")] = r * [1, -1, -1]
            else:
                p[n] = np.array([r[0], 0, 0])  # the middle joints only bend forward and back
        return p

    def rest(self, z, sel=slice(None)):
        return self.V0[sel] + np.tensordot(z.astype(np.float32), self.Bv[:, sel], 1), (self.J0 + np.tensordot(z, self.Bj, 1)).astype(float)

    def body(self, z, w, move, scale, pick=None, rest=None):
        G, D = self.b.transforms(self.pose(w))
        sel = slice(None) if pick is None else pick
        W = self.b.W[:, sel].T
        V, J = rest or self.rest(z, sel)
        P = np.empty_like(J)
        for i, q in enumerate(self.b.parent):
            P[i] = J[i] if q < 0 else P[q] + G[q] @ (J[i] - J[q])
        t = P[self.b.ctrl] - np.einsum("dij,dj->di", D, J[self.b.ctrl])
        M = np.tensordot(W, D.astype(np.float32), 1)
        X = np.einsum("vij,vj->vi", M, V) + W @ t.astype(np.float32)
        return X * scale + move, P * scale + move, M


def main():
    s0 = time.time()
    p = Parts(); f = Fit(); b = f.b
    S, SF = p.mesh(p.pick("skin")); N = normals(S, SF); tree = cKDTree(S)
    J = joints(p); names = [n for n in J if n in b.jid]; jt = np.array([J[n] for n in names]); ji = [b.jid[n] for n in names]
    jw = np.array([3.0 if n.endswith(("_leg", "_arm", "knee", "elbow", "foot", "_hand")) else 2.0 for n in names])
    r = np.random.default_rng(0)
    skin = np.nonzero(b.skin)[0]
    # sparse and even: a few thousand vertices, more on hands, feet and face, which have small features
    dens = np.ones(len(b.V0)); dens[np.isin(b.region, [2 + 2, 7, 10, 13])] = 1.6
    pick = np.sort(r.choice(skin, 2200, replace=False, p=dens[skin] / dens[skin].sum()))
    K = len(f.V0) and f.Bv.shape[0]; nw = 3 * len(f.move)
    # start and centre of the prior: the average lean man of his height
    learned, _ = load(); zp = learned["M"][0] @ features(1.72, 22.0, 30, False)
    z, w, move, scale = zp.copy(), np.zeros(nw), np.zeros(3), 1.0
    stiff = np.repeat([200.0 if n.endswith("_shoulder") else 40.0 if n.startswith(("spine", "neck", "head")) else 1.0 for n in f.move], 3)
    back_pts = r.choice(len(S), 4000, replace=False)
    n = K + nw + 3
    X, P, _ = f.body(z, w, move, scale, pick); move = (jt.mean(0) - P[ji].mean(0))
    for it in range(44):
        rest = f.rest(z, pick)
        X, P, M = f.body(z, w, move, scale, pick, rest)
        # jacobian: shapes are exact, rotations by differences
        A = np.empty((3 * len(pick), n), np.float32); Aj = np.empty((3 * len(ji), n))
        G, D = b.transforms(f.pose(w)); W = b.W[:, pick].T
        for k in range(K):
            Jk = f.Bj[k].astype(float); Pk = np.empty_like(Jk)
            for a, q in enumerate(b.parent):
                Pk[a] = Jk[a] if q < 0 else Pk[q] + G[q] @ (Jk[a] - Jk[q])
            t = Pk[b.ctrl] - np.einsum("dij,dj->di", D, Jk[b.ctrl])
            A[:, k] = ((M @ f.Bv[k][pick][:, :, None])[:, :, 0] + W @ t.astype(np.float32)).ravel(); Aj[:, k] = Pk[ji].ravel()
        h = 1e-3
        for k in range(nw):
            if not f.move[k // 3].startswith("left") and k % 3:
                A[:, K + k] = 0; Aj[:, K + k] = 0; continue
            w2 = w.copy(); w2[k] += h; X2, P2, _ = f.body(z, w2, move, scale, pick, rest)
            A[:, K + k] = ((X2 - X) / h).ravel(); Aj[:, K + k] = ((P2 - P)[ji] / h).ravel()
        A[:, -3:] = np.tile(np.eye(3), (len(pick), 1)); Aj[:, -3:] = np.tile(np.eye(3), (len(ji), 1))
        use_skin = it >= 10
        H = np.zeros((n, n)); g = np.zeros(n)
        wj = (0.4 if it < 20 else 0.12) * jw.repeat(3)
        e = (jt - P[ji]).ravel(); H += Aj.T @ (Aj * wj[:, None] ** 2) * 60; g += Aj.T @ (e * wj**2) * 60
        if use_skin:
            d, idx = tree.query(X); q = S[idx]; nn = N[idx]
            Xn = normals(f.body(z, w, move, scale)[0], b.F)[pick]
            ok = ((Xn * nn).sum(1) > 0.4) & (d < (0.05 if it < 20 else 0.02))
            rob = ok / (1 + (d / 0.008) ** 2)
            pl = (A.reshape(len(pick), 3, n) * nn[:, :, None].astype(np.float32)).sum(1); ep = ((q - X) * nn).sum(1)
            H += (pl.T * rob) @ pl; g += pl.T @ (rob * ep)
            Ap = A.reshape(len(pick), 3, n); wp = 0.05 * rob
            db, ib = cKDTree(X).query(S[back_pts]); okb = ((Xn[ib] * N[back_pts]).sum(1) > 0.4) & (db < (0.05 if it < 20 else 0.025))
            ib, tb = ib[okb], back_pts[okb]; eb = ((S[tb] - X[ib]) * N[tb]).sum(1); rb = 0.5 / (1 + (eb / 0.008) ** 2)
            pb = np.einsum("vci,vc->vi", Ap[ib], N[tb].astype(np.float32)); H += (pb.T * rb) @ pb; g += pb.T @ (rb * eb)
            H += np.einsum("vci,v,vcj->ij", Ap, wp, Ap, optimize=True); g += np.einsum("vci,v,vc->i", Ap, wp, q - X, optimize=True)
        reg = np.concatenate([np.full(K, 3e-3 if it < 10 else 1e-3 if it < 20 else 4e-5), (1e-3 if it < 10 else 2e-5) * stiff, np.full(3, 1e-9)])
        x = np.concatenate([z, w, np.zeros(3)]); x0 = np.concatenate([zp, np.zeros(nw + 3)])
        dx = np.linalg.solve(H + np.diag(reg + 1e-9), g - reg * (x - x0))
        dx[:K] = np.clip(dx[:K], -1, 1); dx[K:K + nw] = np.clip(dx[K:K + nw], -0.35, 0.35)
        z += dx[:K]; w += dx[K:K + nw]; move += dx[-3:]
        if it % 5 == 0 or it == 43:
            X, P, _ = f.body(z, w, move, scale); d, idx = tree.query(X[skin])
            pl = np.abs(((S[idx] - X[skin]) * N[idx]).sum(1)) * 1e3
            print(f"{it:3d} {time.time() - s0:5.0f} s  skin distance median {np.median(pl):.2f} mm, 95% {np.percentile(pl, 95):.2f}; joints {np.linalg.norm(P[ji] - jt, axis=1).mean() * 1e3:.1f} mm; |z| {np.sqrt((z**2).mean()):.2f} max {np.abs(z).max():.1f}", flush=True)
    X, P, _ = f.body(z, w, move, scale)
    for k in np.argsort(-np.linalg.norm(P[ji] - jt, axis=1))[:10]:
        print("  ", names[k], ((P[ji[k]] - jt[k]) * 1e3).round(1))
    np.savez(OUT / "fit.npz", z=z, w=w, move=move, V=X.astype(np.float32), J=P, names=np.array(names), measured=jt, moved=np.array(f.move))


if __name__ == "__main__":
    main()
