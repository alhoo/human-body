"""Phase 1 coverage test: can the generator reach the builds in the photo set?   python3 -I photofit.py [--some N] [--weak] [--average] [--strict] [--stills]

Reads the colour-coded masks and the joints from pose.swift, never the photos. Per photo it adjusts BMI, the DNA axes (within
3 sd), pose and camera until the outline agrees with the mask. Fits stay in work/ and are only used for the scores: nothing
here feeds the generator. Overlap (IoU) is counted where the mask says body or background; hair, face, phones, hands, feet,
men's loose shorts and everything unlabelled below them do not count either way.
"""
import ctypes, json, os, sys, time, zipfile
from multiprocessing import get_context
from pathlib import Path
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from bodies import GNM, R, between, rotvec
from learn import STATURE
from population import SOFT_GROWTH, features, grown
import raster
from raster import WORK, normals, save, sheet

DATA = WORK.parents[2] / "data/Human Body Dataset"
hexes = lambda s: [tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) for h in s.split()]
# colours per folder: skin or tight clothing; things in the way; men's shorts. The rest is background.
LEGEND = {
    "Men I": ("FFFFFF FF0000 7D0000 190000 CDCDCD", "00FF00 FFFF00", ""),
    "Men II": ("FFFFFF FF0000 7D0000 190000 CDCDCD 7D007D 007D7D 96FF00 7D7D00", "00FF00 FFFF00", "00FAFA"),
    "Men Neuro": ("FFFFFF FF0000 7D0000 190000 CDCDCD 7D007D 007D7D 96FF00 7D7D00", "00FF00 FFFF00", "00FAFA"),
    "Women I": ("E63CFF 96FF00 4664FF 5AC8FF 6E00FF FF8C00 E1C83C C8C8C8 28A028 7D7D7D 1400FF FFBE78 3CC896 AA46B4 FF82BE 284646 FFFF00", "FFFFFF FF0000 FF9696", ""),
    "Women II": ("003200 320000 FFFFFF FF0000 00FAFA FF00FF 808080", "00FF00 7D0000", ""),
    "Women III": ("FFFFFF 00FAFA FF00FF", "00FF00", ""),
    "Women IV": ("FFFFFF 00FAFA FF00FF FF0000 7D7D00", "00FF00 7D0000 FFFF00", ""),
}
AVERAGE = "--average" in sys.argv  # control: only pose and camera may change, the body stays average
STRICT = "--strict" in sys.argv  # pose held near the detected joints and camera 1.5-6 m away, so that they cannot stand in for shape
FITS = WORK / f"photofit{'_strict' * STRICT}{'_average' * AVERAGE}.npz"
SIZE = 420  # longest side of the working image
ARMS = ("right_arm", "left_arm"); ELBOWS = ("right_elbow", "left_elbow")
JOINTS = [("hips", 3), ("spine_1", 3), ("spine_3", 3), ("right_shoulder", 3), ("left_shoulder", 3), ("right_arm", 3), ("left_arm", 3),
          ("right_elbow", 3), ("left_elbow", 3), ("right_leg", 3), ("left_leg", 3), ("right_knee", 3), ("left_knee", 3)]
POSE_SD = dict(hips=0.4, spine_1=0.15, spine_3=0.15, right_shoulder=0.15, left_shoulder=0.15, right_arm=0.5, left_arm=0.5, right_elbow=0.5, left_elbow=0.5,
               right_leg=0.3, left_leg=0.3, right_knee=0.25, left_knee=0.25)
KEYPOINTS = {"right_shoulder_1_joint": "right_arm", "left_shoulder_1_joint": "left_arm", "right_forearm_joint": "right_elbow", "left_forearm_joint": "left_elbow",
             "right_hand_joint": "right_hand", "left_hand_joint": "left_hand", "right_upLeg_joint": "right_leg", "left_upLeg_joint": "left_leg",
             "right_leg_joint": "right_knee", "left_leg_joint": "left_knee", "right_foot_joint": "right_foot", "left_foot_joint": "left_foot"}


def read_png(path):
    import subprocess
    w, h = map(int, subprocess.run(["magick", "identify", "-format", "%w %h", str(path)], capture_output=True, text=True).stdout.split())
    k = SIZE / max(w, h)
    W, H = round(w * k), round(h * k)
    raw = subprocess.run(["magick", str(path), "-alpha", "off", "-filter", "point", "-resize", f"{W}x{H}!", "-depth", "8", "rgb:-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3), k


def corner(torso):
    """Row where the outline of the torso meets its lower edge: the higher of the two sides."""
    y, x = np.nonzero(torso)
    low = y > y.max() - 0.12 * np.ptp(y)
    a, b = np.percentile(x[low], [4, 96])
    return min(y[np.abs(x - a) < 2].max(), y[np.abs(x - b) < 2].max())


FOREARM = {"Men I": "FF0000", "Men II": "FF0000", "Men Neuro": "FF0000", "Women I": "E63CFF", "Women II": "FF0000", "Women IV": "FF0000"}


def target(folder, path):
    """0 background, 1 body, 2 does not count."""
    img, k = read_png(path)
    pal = [(c, v) for cols, v in zip(LEGEND[folder], (1, 2, 3)) for c in hexes(cols)] + [((0, 0, 0), 0)]
    P = np.array([c for c, _ in pal], float)
    lab = np.array([v for _, v in pal])[((img[:, :, None].astype(float) - P) ** 2).sum(-1).argmin(-1)]
    body = nd.binary_closing(lab == 1, iterations=2) & (lab != 3)
    holes = nd.binary_fill_holes(body) & ~body
    n, c = nd.label(holes)
    for i in range(1, c + 1):  # jewellery, tattoos and piercings are black in some folders
        if (n == i).sum() < 0.004 * body.sum(): body |= n == i
    n, c = nd.label(body)
    if c > 1:  # crumbs
        sz = nd.sum(body, n, range(1, c + 1)); body = np.isin(n, 1 + np.nonzero(sz > 0.03 * sz.max())[0])
    out = np.where(body, 1, 0)
    out[nd.binary_dilation(lab == 2, iterations=4) & ~body] = 2
    out[lab == 2] = 2
    if folder.startswith("Men"):  # below the waist nothing is labelled
        shorts = lab == 3
        torso = (np.abs(img.astype(int) - 255).sum(-1) < 60) & body
        waist = np.percentile(np.nonzero(shorts)[0], 4) if shorts.sum() > 60 else corner(torso)
        yy = np.arange(len(out))[:, None]
        out[(yy > waist - 3) & (out == 0)] = 2
        out[nd.binary_dilation(shorts, iterations=3) & (out == 0)] = 2
        out[shorts] = 2
    arms = []
    if folder in FOREARM:
        fa = nd.binary_opening(((img.astype(float) - hexes(FOREARM[folder])[0]) ** 2).sum(-1) < 900)
        n, c = nd.label(fa)
        for i in range(1, c + 1):
            if (n == i).sum() > 0.012 * body.sum(): arms.append(n == i)
    return out, k, arms


class Fitter:
    def __init__(self):
        self.b = b = GNM(pose={})  # template pose: basis in the frame that skinning starts from
        self.p = np.load(WORK / "population.npz")
        self.axes = list(self.p["axes"])
        sym_v = lambda B: (B + B[b.mirror] * np.array([-1, 1, 1], np.float32)[:, None]) / 2
        swap = [b.jid[n.replace("left", "#").replace("right", "left").replace("#", "right")] for n in b.jn]
        self.sex = {}
        Bv0 = b.Bv0.transpose(1, 2, 0); Bj0 = b.Bj0.transpose(1, 2, 0)
        fl = np.array([-1, 1, 1], np.float32)
        self.V0 = (b.V0 + b.V0[b.mirror] * fl) / 2; self.J0 = (b.J0 + b.J0[swap] * fl) / 2
        for f in (0, 1):
            C = np.concatenate([self.p["M"][f], self.p["D"][f]], 1).astype(np.float32)
            v = Bv0.reshape(-1, b.K) @ C; v = sym_v(v.reshape(-1, 3, C.shape[1]))
            j = (Bj0.reshape(-1, b.K) @ C).reshape(-1, 3, C.shape[1]); j = (j + j[swap] * fl[:, None]) / 2
            self.sex[f] = v, j
        keep = b.skin
        reg = b.region
        self.part = np.isin(reg, [R["head"], R["r_hand"], R["l_hand"], R["r_foot"], R["l_foot"]])
        F = b.F[keep[b.F].all(1)]
        pf = self.part[F]
        self.Fb, self.Fp = F[~pf.all(1)].astype(np.int32), F[pf.any(1)].astype(np.int32)
        self.W = b.W.T
        b.Bv = b.Bj = None
        self.npose = sum(n for _, n in JOINTS)
        self.lib = None

    # ---------------------------------------------------------------- forward

    def shaped(self, f, beta, g, idx=slice(None)):
        F = features(np.array([STATURE[bool(f)]]), np.array([27 * np.exp(0.2 * beta)]), np.array([35.0]), bool(f))
        c = np.r_[F[0], grown(F, g[None], self.axes)[0]].astype(np.float32)
        v, j = self.sex[f]
        return self.V0[idx] + v[idx] @ c, self.J0 + j @ c

    def rot(self, q):
        return {n: q[3 * i:3 * i + 3] for i, (n, _) in enumerate(JOINTS)}

    def posed(self, V, J, q, idx=slice(None)):
        G, D = self.b.transforms(self.rot(q))
        P = np.empty_like(J)
        for i, p in enumerate(self.b.parent): P[i] = J[i] if p < 0 else P[p] + G[p] @ (J[i] - J[p])
        t = P[self.b.ctrl] - np.einsum("dij,dj->di", D, J[self.b.ctrl])
        w = self.W[idx]
        M = (w @ D.reshape(-1, 9).astype(np.float32)).reshape(-1, 3, 3)
        return np.einsum("vij,vj->vi", M, V) + w @ t.astype(np.float32), P, M

    def project(self, X, cam):
        """cam: log scale (px per m at the hips), x, y of the hips, log distance."""
        s, d = np.exp(cam[0]), np.exp(cam[3])
        k = s * d / (d - X[:, 2] + self.root[2])
        return np.stack([cam[1] + k * (X[:, 0] - self.root[0]), cam[2] - k * (X[:, 1] - self.root[1])], 1)

    def raster(self, uv, z, F, shape):
        if self.lib is None: self.lib = raster._lib()
        h, w = shape
        S = np.c_[uv, z].astype(np.float32); img = np.zeros((h, w, 3), np.uint8); zb = np.full((h, w), -1e9, np.float32)
        N = np.zeros_like(S); N[:, 2] = 1
        ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        self.lib.draw(ptr(S), ptr(N), ptr(np.ones_like(S)), ptr(F), len(F), w, h, ptr(zb), ptr(img))
        return zb > -1e8

    # ---------------------------------------------------------------- start from the detected pose

    def start(self, e, k, f):
        p3 = {n.replace("human_", "").replace("_3D", ""): np.array(v) for n, v in e["p3"].items()}
        C = np.array(e["cam"])  # rows: columns of the root -> camera matrix
        X = {n: v @ C[:3] for n, v in p3.items()}
        J, ji = self.J0.astype(float), self.b.jid
        frame = lambda across, up: (lambda x, z: np.stack([x, np.cross(z, x), z], 1))(across / np.linalg.norm(across), np.cross(across, up) / np.linalg.norm(np.cross(across, up)))
        hipT = frame(J[ji["left_leg"]] - J[ji["right_leg"]], J[ji["neck"]] - J[ji["hips"]])
        shT = frame(J[ji["left_arm"]] - J[ji["right_arm"]], J[ji["neck"]] - J[ji["hips"]])
        up = X["center_shoulder"] - X["root"]
        Gh = frame(X["left_hip"] - X["right_hip"], up) @ hipT.T
        Gs = frame(X["left_shoulder"] - X["right_shoulder"], up) @ shT.T
        from scipy.spatial.transform import Rotation as Ro
        q = {n: np.zeros(3) for n, _ in JOINTS}
        q["hips"] = Ro.from_matrix(Gh).as_rotvec()
        rel = Ro.from_matrix(Gh.T @ Gs).as_rotvec()
        q["spine_1"], q["spine_3"] = rel / 2, rel / 2
        G = Gh @ rotvec(rel)
        for s in ("right", "left"):
            for a, b_, c, par in ((f"{s}_arm", f"{s}_elbow", f"{s}_hand", G), (f"{s}_leg", f"{s}_knee", f"{s}_foot", Gh)):
                n1, n2, n3 = ("shoulder", "elbow", "wrist") if "arm" in a else ("hip", "knee", "ankle")
                r1 = between(J[ji[b_]] - J[ji[a]], par.T @ (X[f"{s}_{n2}"] - X[f"{s}_{n1}"]))
                Ga = par @ rotvec(r1)
                q[a], q[b_] = r1, between(J[ji[c]] - J[ji[b_]], Ga.T @ (X[f"{s}_{n3}"] - X[f"{s}_{n2}"]))
        q = np.concatenate([q[n] for n, _ in JOINTS])
        # camera from the detected 2D joints
        self.kp = [(ji[n], np.array(e["p2"][m][:2]) * k, e["p2"][m][2]) for m, n in KEYPOINTS.items() if e["p2"].get(m, [0, 0, 0])[2] > 0.3]
        V, Js = self.shaped(f, -0.4, np.zeros(len(self.axes)), slice(0, 1))
        P = self.posed(V, Js, q, slice(0, 1))[1]
        self.root = np.zeros(3)
        A, y = [], []
        for j, uv, c in self.kp:
            A += [[P[j, 0], 1, 0], [-P[j, 1], 0, 1]]; y += list(uv)
        s, x, yy = np.linalg.lstsq(np.array(A), np.array(y), rcond=None)[0]
        self.root = P[0].copy()
        cam = np.array([np.log(max(s, 20)), x + s * P[0, 0], yy - s * P[0, 1], np.log(2.3)])
        return q, cam

    # ---------------------------------------------------------------- fit

    def score(self, th, f, tgt):
        q, cam, beta, g = self.unpack(th)
        V, J = self.shaped(f, beta, g)
        X, P, _ = self.posed(V, J, q)
        self.root = P[0].copy()
        uv = self.project(X, cam)
        m = self.raster(uv, X[:, 2], self.Fb, tgt.shape)
        part = nd.binary_dilation(self.raster(uv, X[:, 2], self.Fp, tgt.shape), iterations=5)
        D = (tgt != 2) & ~part
        S = tgt == 1
        i, u = (m & S & D).sum(), ((m | S) & D).sum()
        return i / max(u, 1), m, part, uv, X, P

    def unpack(self, th):
        n = self.npose
        return th[:n], th[n:n + 4], th[n + 4], th[n + 5:]

    def fit(self, e, tgt, k, f, arms):
        """Weak fits are tried again from other starts: joints trusted longer, elbows bent the other way."""
        best = (-1, None)
        for firm, bend, neutral in ((1.0, 0, 0), (1.0, 0.5, 0)) if STRICT else ((2.5, 0, 0), (1.0, 0, 0), (1.0, 0.5, 0), (2.5, -0.5, 0), (5.0, 0, 0), (2.5, 0, 1), (1.0, 0.8, 0), (2.5, 0, 2), (1.0, 0, 3), (1.0, 0, 4)):
            r = self.descend(e, tgt, k, f, arms, firm, bend, neutral)
            if r[0] > best[0]: best = r
            if best[0] > 0.945: break
        return best

    def descend(self, e, tgt, k, f, arms, firm, bend, neutral, iters=26):
        q0, cam0 = self.start(e, k, f)
        if neutral:  # upright, facing the camera, sized to the mask; arms as detected (1), by the sides (2), or out (3, 4: size from the mask alone)
            keep = {n: q0[3 * i:3 * i + 3].copy() for i, (n, _) in enumerate(JOINTS)}
            st = self.b.standing(arm={3: 80.0, 4: 40.0}.get(neutral, 25.0))
            q0 = np.concatenate([keep[n] if neutral == 1 and n in ARMS + ELBOWS else np.asarray(st.get(n, np.zeros(3)), float) for n, _ in JOINTS])
            sh = [uv for j, uv, _ in self.kp if j in (self.b.jid["right_arm"], self.b.jid["left_arm"])]
            if neutral > 2:  # the detector may have found somebody else: neck and torso width of the mask, no joints
                body = (tgt == 1) & ~np.any(arms, 0) if arms else tgt == 1
                rows = np.nonzero(body.sum(1) > 4)[0]
                w = np.median(body[rows].sum(1)); s = w / 0.33
                x = np.median(np.nonzero(body)[1])
                cam0 = np.array([np.log(s), x, rows[0] + s * (self.J0[self.b.jid["neck"], 1] - self.J0[0, 1]), np.log(2.3)])
                self.kp = []
            elif len(sh) == 2:
                s = np.linalg.norm(sh[0] - sh[1]) / np.linalg.norm(self.J0[self.b.jid["right_arm"]] - self.J0[self.b.jid["left_arm"]])
                cam0 = np.array([np.log(s), (sh[0] + sh[1])[0] / 2, (sh[0] + sh[1])[1] / 2 + s * (self.J0[self.b.jid["left_arm"], 1] - self.J0[0, 1]), np.log(2.3)])
                self.kp = [q for q in self.kp if q[0] in (self.b.jid["right_arm"], self.b.jid["left_arm"])] if neutral == 2 else self.kp
        for i, (n_, _) in enumerate(JOINTS):
            if bend and n_ in ELBOWS + ARMS: q0[3 * i:3 * i + 3] += bend * np.array([0.6, 0, 0.3 if n_.startswith("left") else -0.3])
        fphi = [nd.distance_transform_edt(~a) for a in arms]
        fgrad = [np.gradient(a) for a in fphi]
        fore = [np.nonzero(self.b.skin & (self.b.region == R[s]))[0][::60] for s in ("r_forearm", "l_forearm")]
        n, A = self.npose, len(self.axes)
        th = np.r_[q0, cam0, -0.4, np.zeros(A)]
        prior = np.r_[np.concatenate([np.full(m, POSE_SD[x]) for x, m in JOINTS]), 0.5, 200, 200, 0.35, 1.0, np.ones(A)]
        if STRICT: prior[: len(q0)] *= 0.4; prior[len(q0) + 3] = 0.15
        mean = th.copy()
        S, bg = tgt == 1, tgt == 0
        phi = nd.gaussian_filter(nd.distance_transform_edt(~S) - nd.distance_transform_edt(S), 0.7)
        gy, gx = np.gradient(phi)
        rim = S & nd.binary_dilation(bg)
        rim[[0, -1]] = False; rim[:, [0, -1]] = False
        ry, rx = np.nonzero(rim)
        sub = np.random.default_rng(0).permutation(len(ry))[:420]
        rp = np.c_[rx, ry][sub].astype(float) + 0.5
        rn = np.c_[gx[ry, rx], gy[ry, rx]][sub]; rn /= np.maximum(np.linalg.norm(rn, axis=1, keepdims=True), 1e-6)
        size = np.sqrt(S.sum())
        best = (-1, th)
        lam = 1.0
        for it in range(iters):
            iou, m, part, uv, X, P = self.score(th, f, tgt)
            if iou > best[0]: best = (iou, th.copy())
            q, cam, beta, g = self.unpack(th)
            sdm = nd.distance_transform_edt(~m) - nd.distance_transform_edt(m)
            edge, (my, mx) = np.abs(sdm), np.gradient(nd.gaussian_filter(sdm, 1.0))
            H, Wd = tgt.shape
            ui = np.floor(uv).astype(int); inside = (ui[:, 0] > 1) & (ui[:, 0] < Wd - 2) & (ui[:, 1] > 1) & (ui[:, 1] < H - 2)
            c = np.nonzero(inside & self.b.skin & ~self.part)[0]
            c = c[edge[ui[c, 1], ui[c, 0]] < 1.8]
            if len(c) < 20: break
            c = np.random.default_rng(it).permutation(c)[:420]
            # reverse: every rim pixel pulls the nearest outline vertex
            d, near = cKDTree(uv[c]).query(rp)
            reach = (0.30 if it < 8 else 0.12) * size
            use = d < reach
            idx = np.r_[c, c[near[use]]]
            nrm = np.r_[np.c_[gx[ui[c, 1], ui[c, 0]], gy[ui[c, 1], ui[c, 0]]], rn[use]]
            r = np.r_[phi[ui[c, 1], ui[c, 0]], ((uv[c[near[use]]] - rp[use]) * rn[use]).sum(1)]
            out2 = np.c_[mx[ui[c, 1], ui[c, 0]], my[ui[c, 1], ui[c, 0]]]; out2 /= np.maximum(np.linalg.norm(out2, axis=1, keepdims=True), 1e-6)
            facing = (out2 * nrm[: len(c)]).sum(1) > 0.1  # an inner thigh must not be pulled to the outside of the hip
            ok = np.r_[(tgt[ui[c, 1], ui[c, 0]] != 2) & ~part[ui[c, 1], ui[c, 0]] & (np.abs(r[: len(c)]) < reach) & facing, np.ones(use.sum(), bool)]
            idx, nrm, r = idx[ok], nrm[ok], r[ok]
            # body that the model leaves uncovered pulls the nearest outline over it
            hy, hx = np.nonzero(S & ~m & ~part)
            if len(hy) > 12:
                hp = np.c_[hx, hy][np.random.default_rng(it).permutation(len(hy))[:160]] + 0.5
                d, near = cKDTree(uv[c]).query(hp)
                far = d < reach
                rr = ((uv[c[near]] - hp) * out2[near]).sum(1)
                take = far & (rr < 0)
                idx, nrm, r = np.r_[idx, c[near[take]]], np.r_[nrm, out2[near[take]]], np.r_[r, rr[take]]
            # forearms belong on their label
            if arms:
                mid = [uv[v].mean(0) for v in fore]
                cen = [np.array(nd.center_of_mass(a))[::-1] for a in arms]
                for s_, v in enumerate(fore):
                    i_ = int(np.argmin([np.linalg.norm(mid[s_] - x) for x in cen]))
                    if len(arms) > 1 and np.linalg.norm(mid[1 - s_] - cen[i_]) < np.linalg.norm(mid[s_] - cen[i_]): i_ = 1 - i_ if len(arms) == 2 else i_
                    if len(arms) == 1 and np.linalg.norm(mid[1 - s_] - cen[0]) < np.linalg.norm(mid[s_] - cen[0]): continue
                    v = v[inside[v]]
                    pv = fphi[i_][ui[v, 1], ui[v, 0]]; ggy, ggx = fgrad[i_]
                    on = (pv > 1) & (pv < 0.8 * size)
                    v = v[on]
                    idx, nrm, r = np.r_[idx, v], np.r_[nrm, np.c_[ggx[ui[v, 1], ui[v, 0]], ggy[ui[v, 1], ui[v, 0]]]], np.r_[r, pv[on]]
            un, inv = np.unique(idx, return_inverse=True)
            # derivatives of the outline vertices
            Vs, Js = self.shaped(f, beta, g, un)
            x0, p0, M = self.posed(Vs, Js, q, un)
            jidx = np.array([j for j, _, _ in self.kp], int)
            pr = lambda x, p, cm: (setattr(self, "root", p[0].copy()), np.r_[self.project(x, cm), self.project(p[jidx], cm)])[1]
            u0 = pr(x0, p0, cam)
            full = it >= 6
            cols, Ju = [], []
            for a in range(len(th)):
                if a >= n + 5 and not full or a >= n + 4 and AVERAGE: break
                h = 1e-3 if a < n or a == n + 3 else 1e-3 if a == n else 0.5 if a < n + 3 else 0.02
                t2 = th.copy(); t2[a] += h
                q2, c2, b2, g2 = self.unpack(t2)
                if a < n: x, p, _ = self.posed(Vs, Js, q2, un)
                elif a < n + 4: x, p = x0, p0
                else:
                    v2, j2 = self.shaped(f, b2, g2, un); x, p, _ = self.posed(v2, j2, q2, un)
                Ju.append((pr(x, p, c2) - u0) / h); cols.append(a)
            Ju = np.stack(Ju, 2)
            Jc = np.einsum("ic,icp->ip", nrm, Ju[: len(un)][inv])
            sig = 0.010 * size * np.sqrt(max(len(r), 1) / 160)
            w = 1 / np.maximum(1, np.abs(r) / (0.05 * size)) / sig**2
            Hs = (Jc * w[:, None]).T @ Jc; gr = Jc.T @ (w * r)
            ks = (0.03 if STRICT else 0.05) * size * (1 if it < 10 else firm)
            for i, (_, uvk, conf) in enumerate(self.kp):
                rk = u0[len(un) + i] - uvk; Jk = Ju[len(un) + i]
                wk = conf / ks**2 / max(1, np.linalg.norm(rk) / (2 * ks))
                Hs += wk * Jk.T @ Jk; gr += wk * Jk.T @ rk
            cols = np.array(cols)
            pw = (0.35 if it > 14 else 1.0) / prior[cols] ** 2
            if STRICT: pw[: n + 4] = 1 / prior[: n + 4] ** 2
            Hs[np.diag_indices(len(cols))] += pw + 1e-9; gr += pw * (th - mean)[cols]
            step = -np.linalg.solve(Hs + 0.02 * np.diag(np.diag(Hs)), gr)
            step[: n] = np.clip(step[: n], -0.25, 0.25)
            th[cols] += step
            if STRICT: th[n + 3] = np.clip(th[n + 3], np.log(1.5), np.log(6))
            th[n + 4] = np.clip(th[n + 4], -2.9, 4.0); th[n + 5:] = np.clip(th[n + 5:], -3, 3)
        iou = self.score(th, f, tgt)[0]
        if iou > best[0]: best = (iou, th.copy())
        return best


def photos():
    # Detection on the cropped person, else on the whole image if its joints fall on the masked person.
    full, crop, boxes, d = json.loads((WORK / "poses_full.json").read_text()), {}, json.loads((WORK / "boxes.json").read_text()), {}
    for p in WORK.glob("poses_[0-9].json"): crop.update(json.loads(p.read_text()))
    for n, b in boxes.items():
        def on_person(e):
            q = [v[:2] for v in (e or {}).get("p2", {}).values() if v[2] > 0.3]
            return q and np.mean([b[0] * e["w"] < x < b[2] * e["w"] and b[1] * e["h"] < y < b[3] * e["h"] for x, y in q]) > 0.9
        c = [e for e in (crop.get(n), full.get(n)) if on_person(e)]
        d[n] = next((e for e in c if not usable(e)), c[0] if c else None)
    out = []
    for folder in LEGEND:
        masks = sorted(p for p in (DATA / folder / "masks").iterdir() if p.suffix.lower() == ".png")
        stems = {Path(k.split("/", 1)[1]).stem: v for k, v in d.items() if k.startswith(folder + "/")}
        for m in masks:
            s = m.stem
            e = stems.get(s) or stems.get(Path(s).stem) or stems.get(s.split(".")[0])
            out.append((folder, m, e))
    return out


def usable(e):
    """Decided before fitting: a pose was found, both shoulders are visible, and the person faces the camera within 50 degrees."""
    if not e or "p3" not in e or "p2" not in e: return "no pose found"
    if min(e["p2"].get(f"{s}_shoulder_1_joint", [0, 0, 0])[2] for s in ("left", "right")) < 0.3: return "shoulder out of view"
    C = np.array(e["cam"])[:3]
    a = (np.array(e["p3"]["human_left_shoulder_3D"]) - np.array(e["p3"]["human_right_shoulder_3D"])) @ C
    return "" if abs(a[0]) / np.linalg.norm(a[[0, 2]]) > np.cos(np.radians(50)) else "turned away"


def overlay(tgt, m, part):
    """Grey: does not count. Green: both. Red: mask only. Blue: model only."""
    img = np.full((*tgt.shape, 3), 255, np.uint8)
    S, D = tgt == 1, (tgt != 2) & ~part
    img[~D] = 205
    img[S & m & D] = (120, 190, 130); img[S & ~m & D] = (220, 60, 50); img[~S & m & D] = (50, 90, 220)
    return img


def stills(n=24):
    """The n worst fits, worst first."""
    P, r = photos(), np.load(WORK / "photofit.npz")
    f = Fitter(); cells = []
    for i in np.argsort(r["iou"])[:n]:
        folder, path, e = P[r["index"][i]]
        tgt, k, _ = target(folder, path)
        f.start(e, k, int(folder.startswith("Women")))
        iou, m, part, *_ = f.score(r["th"][i], int(folder.startswith("Women")), tgt)
        c = np.full((SIZE, 300, 3), 240, np.uint8); o = overlay(tgt, m, part)[:, :300]; c[: o.shape[0], : o.shape[1]] = o
        cells.append(c[::1, ::1])
        print(folder, path.name, round(float(r["iou"][i]), 3), end=" | ")
    save(WORK / "photofit_worst.png", sheet([cells[i:i + 8] for i in range(0, n, 8)]))


def box(job):
    """Masked person with a margin, as shares of the image. Loose matching of file names: a.jpg <-> a.jpg.png."""
    folder, path = job
    img, _ = read_png(path)
    y, x = np.nonzero(img.any(-1))
    H, W = img.shape[:2]; mx, my = 0.12 * np.ptp(x), 0.08 * np.ptp(y)
    return [max(0, (x.min() - mx) / W), max(0, (y.min() - my) / H), min(1, (x.max() + mx) / W), min(1, (y.max() + my) / H)]


FIT = None
def init():
    global FIT
    os.nice(10)
    FIT = Fitter()


def one(job):
    folder, path, e = job
    t = time.time()
    tgt, k, arms = target(folder, path)
    try:
        iou, th = FIT.fit(e, tgt, k, int(folder.startswith("Women")), arms)
        return iou, th, time.time() - t
    except Exception as x:
        return 0.0, repr(x), time.time() - t


if __name__ == "__main__":
    if "--stills" in sys.argv: stills(); sys.exit()
    if "--boxes" in sys.argv:
        jobs, names = [], []
        for fo in LEGEND:
            im = {p.name: p for p in (DATA / fo / "img").iterdir()}
            for m in sorted(p for p in (DATA / fo / "masks").iterdir() if p.suffix.lower() == ".png"):
                q = next((n for n in im if n == m.name or n == m.stem or Path(n).stem == m.stem or Path(n).stem == Path(m.stem).stem), None)
                if q: jobs.append((fo, m)); names.append(f"{fo}/{q}")
        with get_context("spawn").Pool(4) as pool: out = pool.map(box, jobs)
        (WORK / "boxes.json").write_text(json.dumps(dict(zip(names, out)))); print(len(out), "boxes"); sys.exit()
    P = photos()
    why = [usable(e) for _, _, e in P]
    U = [i for i, w in enumerate(why) if not w]
    print(len(P), "photos:", len(U), "usable;", {w: why.count(w) for w in set(why) if w})
    if "--some" in sys.argv:
        n = int(sys.argv[sys.argv.index("--some") + 1]); U = U[:: max(1, len(U) // n)][:n]
    t = time.time()
    old = np.load(FITS) if "--weak" in sys.argv else None  # try only the weak ones again, keep the better fit
    todo = [i for i in U if old is None or i not in old["index"] or old["iou"][list(old["index"]).index(i)] < 0.945]
    with get_context("spawn").Pool(4, init) as pool: new = dict(zip(todo, pool.map(one, [P[i] for i in todo], chunksize=1)))
    if old is not None:
        for i, a, th in zip(old["index"], old["iou"], old["th"]):
            if i not in new or new[i][0] < a: new[int(i)] = (a, th, new.get(i, (0, 0, 0))[2])
    out = [new[i] for i in U]
    iou = np.array([o[0] for o in out])
    np.savez(FITS, index=U, iou=iou, th=np.array([o[1] if not isinstance(o[1], str) else np.zeros(39 + 5 + 26) for o in out]))
    print(f"{time.time() - t:.0f} s, {np.mean([o[2] for o in out]):.1f} s per photo; overlap median {np.median(iou):.3f}, 10th pct {np.percentile(iou, 10):.3f}, at least 0.93: {np.mean(iou >= .93):.0%}")
    for fo in LEGEND:
        x = iou[[P[i][0] == fo for i in U]]
        if len(x): print(f"  {fo:10s} n {len(x):2d} median {np.median(x):.3f} worst {x.min():.3f} >= 0.93: {(x >= .93).sum()}")
    print([o[1] for o in out if isinstance(o[1], str)][:3])
