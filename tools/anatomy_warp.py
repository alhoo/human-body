"""Phase 3: carry the parts into the generator's rest pose, on the average lean man and woman.
python3 -I tools/human-body/anatomy_warp.py -> work/anatomy/male.npz, female.npz

1. Unpose. Bones move rigidly with their joint; the radius rolls around the ulna as the palm turns; soft tissue blends the
   transforms of the skin around it with that of the nearest bone.
2. Reshape. The displacement between two bodies, known at every skin vertex and joint, is extended inwards by a smooth
   (biharmonic) interpolant. A limb comes out close to affine, so bones keep their form.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from numba import njit, prange
from scipy.spatial import cKDTree
from anatomy_fit import OUT, Fit, Parts, ends, sphere
from bodies import R, rotvec
from check_population import load
from population import features
from raster import WORK, normals

ARM = ("biceps brachii|triceps brachii|brachialis|brachioradialis|coracobrachialis|supinator|pronator quadratus|pronator teres|palmaris longus|flexor carpi radialis|flexor carpi ulnaris|"
       "flexor digitorum profundus|flexor digitorum superficialis|extensor carpi radialis|wrist extensors|thumb long|hand").split("|")
SHOULDER = "deltoid|pectoralis major|teres major|teres minor|subscapularis|supraspinatus|infraspinatus|latissimus dorsi".split("|")
LEG = ("gluteus maximus|gluteus medius|gluteus minimus|tensor fasciae latae|iliotibial tract|sartorius|rectus femoris|vastus lateralis|vastus medialis|vastus intermedius|gracilis|pectineus|adductor longus|adductor brevis|"
       "adductor magnus|semimembranosus|semitendinosus|biceps femoris long|biceps femoris short|soleus|tibialis anterior|tibialis posterior|calf deep|calf tendon|fibularis|gastrocnemius medial|gastrocnemius lateral|"
       "toe extensors|foot|hip rotators|iliacus|psoas major").split("|")
LEAN = dict(male=(1.755, 22.0, 35), female=(1.62, 21.0, 35))  # height, BMI, age of the two template bodies


@njit(parallel=True, fastmath=True, cache=True)
def rbf_eval(X, C, A, L):
    """Sum of A_j |x - c_j| plus a linear part."""
    out = np.empty_like(X)
    for i in prange(len(X)):
        a = b = c = 0.0
        for j in range(len(C)):
            r = np.sqrt((X[i, 0] - C[j, 0]) ** 2 + (X[i, 1] - C[j, 1]) ** 2 + (X[i, 2] - C[j, 2]) ** 2)
            a += r * A[j, 0]; b += r * A[j, 1]; c += r * A[j, 2]
        out[i, 0] = a + L[0, 0] + X[i, 0] * L[1, 0] + X[i, 1] * L[2, 0] + X[i, 2] * L[3, 0]
        out[i, 1] = b + L[0, 1] + X[i, 0] * L[1, 1] + X[i, 1] * L[2, 1] + X[i, 2] * L[3, 1]
        out[i, 2] = c + L[0, 2] + X[i, 0] * L[1, 2] + X[i, 1] * L[2, 2] + X[i, 2] * L[3, 2]
    return out


class Extend:
    """Smooth extension of values given at centres C. `solve` once, then any number of value sets."""

    def __init__(self, C, smooth=0.0):
        self.C = np.asarray(C, float); n = len(C)
        K = np.linalg.norm(self.C[:, None] - self.C[None], axis=2)
        P = np.c_[np.ones(n), self.C]
        M = np.zeros((n + 4, n + 4)); M[:n, :n] = K - np.eye(n) * smooth; M[:n, n:] = P; M[n:, :n] = P.T
        self.inv = np.linalg.inv(M)

    def __call__(self, D, X):
        a = self.inv @ np.vstack([D, np.zeros((4, D.shape[1]))])
        return rbf_eval(np.ascontiguousarray(X, float), self.C, a[:-4], a[-4:])


def spread(P, n, weight=None, seed=1):
    """n well-spread points of P: farthest-point sampling on a random subset."""
    r = np.random.default_rng(seed); i = [int(r.integers(len(P)))]
    d = np.linalg.norm(P - P[i[0]], axis=1); w = np.ones(len(P)) if weight is None else weight
    for _ in range(n - 1):
        k = int(np.argmax(d * w)); i.append(k); d = np.minimum(d, np.linalg.norm(P - P[k], axis=1))
    return np.array(i)


def bone_joint(label, side):
    """The joint that carries a bone, or None for bones that blend (spine, ribs)."""
    s = {1: "left_", -1: "right_"}.get(side, "")
    if label in ("skull", "teeth", "eye"): return "head"
    if label == "mandible": return "head"
    if label in ("sacrum", "hip bone"): return "hips"
    if label in ("clavicle", "scapula"): return s + "shoulder"
    if label == "humerus": return s + "arm"
    if label in ("ulna", "radius"): return s + "elbow"
    if label == "femur": return s + "leg"
    if label in ("tibia", "fibula", "patella"): return s + "knee"
    if label in ("talus", "calcaneus", "tarsals") or "metatarsal" in label: return s + "foot"
    if label == "sesamoids" or ("phalanx" in label and "toe" in label): return s + "toe_base"
    if label == "carpals": return s + "hand"
    for f, w in (("thumb", "thumb|first metac"), ("index", "index|second metac"), ("middle", "middle finger|third metac"), ("ring", "ring|fourth metac"), ("pinky", "little finger|fifth metac")):
        if any(k in label for k in w.split("|")):
            if "metacarpal" in label: return s + ("hand_thumb_1" if f == "thumb" else "hand")
            if f == "thumb": return s + ("hand_thumb_2" if label.startswith("proximal") else "hand_thumb_3")
            return s + f"hand_{f}_" + ("1" if label.startswith("proximal") else "2" if label.startswith("middle phalanx") else "3")
    return None


class Unpose:
    def __init__(self, p, f, q):
        self.f, b = f, f.b
        self.z, w, move = q["z"], q["w"], q["move"]
        self.X, self.P = q["V"].astype(float), q["J"]                    # posed like the man
        V0, J0 = f.rest(self.z); self.R, self.RJ = V0.astype(float), J0   # same person at rest
        pose = f.pose(w); self.G, self.D = b.transforms(pose)
        S, SF = p.mesh(p.pick("skin")); N = normals(S, SF)
        # what the body model misses of his skin, smoothed; genitals and other places far off are left out
        Xn = normals(self.X, b.F); d, i = cKDTree(S).query(self.X)
        e = (S[i] - self.X); e = N[i] * (e * N[i]).sum(1, keepdims=True); ok = ((Xn * N[i]).sum(1) > 0.5) & (d < 0.025) & b.skin
        w_ = ok.astype(float)[:, None]; E = b.F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        num, den = e * w_, w_.copy()
        for _ in range(12):
            a, c = num.copy(), den.copy()
            for k in range(3): a[:, k] += np.bincount(E[:, 0], num[E[:, 1], k], len(a)) + np.bincount(E[:, 1], num[E[:, 0], k], len(a))
            c[:, 0] += np.bincount(E[:, 0], den[E[:, 1], 0], len(a)) + np.bincount(E[:, 1], den[E[:, 0], 0], len(a))
            deg = 1 + 2 * np.bincount(E.ravel(), minlength=len(a))[:, None] / 2 * 2 / 2
            num, den = a / deg, c / deg
        self.miss = num / np.maximum(den, 1e-3)
        self.Xs = self.X + self.miss                                      # the model's vertices on his real skin
        # skin that the fit places well, by limb. Under the arms the model's own skinning folds in, so nothing may follow it there.
        self.skin = np.nonzero(b.skin)[0]; d = np.linalg.norm(S[cKDTree(S).query(self.Xs)[1]] - self.Xs, axis=1)
        good = b.skin & ok & (d < 0.008); side = np.sign(self.X[:, 0]); self.groups = {}
        for g, regs in (("arm", (R["l_uparm"], R["l_forearm"], R["l_hand"], R["r_uparm"], R["r_forearm"], R["r_hand"])), ("leg", (R["torso"], R["l_thigh"], R["l_shank"], R["l_foot"], R["r_thigh"], R["r_shank"], R["r_foot"])), ("core", (R["torso"], R["head"]))):
            m = good & np.isin(b.region, regs)
            for sd in (1, -1, 0):
                if g == "core":
                    k = np.nonzero(m & (np.abs(self.X[:, 0]) < 0.19 if sd == 0 else self.X[:, 0] * sd > -0.03))[0]
                else:
                    k = np.nonzero(m & ((side == sd) if sd else True))[0]
                self.groups[g, sd] = (k, cKDTree(self.Xs[k]))
        self.tree = cKDTree(self.Xs[np.nonzero(good)[0]])
        self.t = self.P[b.ctrl] - np.einsum("dij,dj->di", self.D, J0[b.ctrl])
        self.twist = {}
        for s in ("left", "right"):
            ax = b.axes[b.jid[f"{s}_elbow"]]; r = pose[f"{s}_hand"]; h = np.linalg.norm(r) / 2
            self.twist[s] = 2 * np.arctan2(0.5 * np.sinc(h / np.pi) * (r @ ax), np.cos(h))
        self.radius = {}
        for side, s in ((1, "left"), (-1, "right")):
            u, r = p.mesh(p.pick("ulna", side))[0], p.mesh(p.pick("radius", side))[0]
            self.radius[side] = (ends(r)[0], ends(u)[1], s)
        print("palms turned back by %.0f degrees" % np.degrees(self.twist["left"]))

    def joint(self, n):
        j = self.f.b.jid[n]; G = self.G[j]
        return lambda x: (x - self.P[j]) @ G + self.RJ[j]

    def by_skin(self, x, group=("core", 0), k=16):
        """Blend of the skin's own transforms, inverted, with the skin's misfit removed near the surface."""
        out = np.empty_like(x); idx, tree = self.groups[group]; W = self.f.b.W[:, idx].T
        for a in range(0, len(x), 60000):
            y = x[a:a + 60000]; d, i = tree.query(y, k=k)
            w = 1 / (d + 0.002) ** 2; w /= w.sum(1, keepdims=True)
            ww = np.einsum("nk,nkd->nd", w, W[i])
            M = np.tensordot(ww, self.D, 1); t = ww @ self.t
            near = np.exp(-(d[:, 0] / 0.02) ** 2)[:, None]
            m = np.einsum("nk,nkc->nc", w, self.miss[idx][i]) * near
            out[a:a + 60000] = np.linalg.solve(M, (y - m - t)[:, :, None])[:, :, 0]
        return out

    def bone(self, x, label, side):
        if label == "radius":
            a, c, s = self.radius[side]; ax = (c - a) / np.linalg.norm(c - a); G = self.G[self.f.b.jid[f"{s}_elbow"]]
            axis = G @ self.f.b.axes[self.f.b.jid[f"{s}_elbow"]]
            x = (x - a) @ rotvec(ax * -self.twist[s] * np.sign(ax @ axis)).T + a
        n = bone_joint(label, side)
        return self.joint(n)(x) if n else None

    def rigid_blend(self, x):
        """A vertebra or rib: one rigid motion, the best fit to where the blended skin would take it."""
        y = self.by_skin(x[:: max(1, len(x) // 800)], k=200); a = x[:: max(1, len(x) // 800)]
        ca, cy = a.mean(0), y.mean(0); U, _, Vt = np.linalg.svd((a - ca).T @ (y - cy)); R = (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt)
        return (x - ca) @ R + cy


def glb(path):
    """Meshes of a .glb file: {name: (V, F)}. Positions and indices only."""
    import json, struct
    b = path.read_bytes(); n = struct.unpack("<I", b[12:16])[0]; j = json.loads(b[20:20 + n]); data = b[28 + n:]
    kind = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}; width = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4)

    def read(i):
        a = j["accessors"][i]; v = j["bufferViews"][a["bufferView"]]; t = np.dtype(kind[a["componentType"]]); w = width[a["type"]]
        o = v.get("byteOffset", 0) + a.get("byteOffset", 0); st = v.get("byteStride") or t.itemsize * w
        raw = np.frombuffer(data, np.uint8, st * (a["count"] - 1) + t.itemsize * w, o)
        return np.lib.stride_tricks.as_strided(raw, (a["count"], t.itemsize * w), (st, 1)).copy().view(t).reshape(a["count"], w)

    out = {}
    for nd in j["nodes"]:
        if "mesh" in nd:
            V, F, m = [], [], 0
            for q in j["meshes"][nd["mesh"]]["primitives"]:
                v = read(q["attributes"]["POSITION"]).astype(float); V.append(v); F.append(read(q["indices"]).astype(np.int64).reshape(-1, 3) + m); m += len(v)
            out[nd["name"]] = (np.concatenate(V), np.concatenate(F))
    return out


def join(parts):
    V, F, n = [], [], 0
    for v, f in parts:
        V.append(v); F.append(f + n); n += len(v)
    return np.concatenate(V), np.concatenate(F)


def female_pelvis(p, d, V, J, f):
    """Morph the pelvis of the female template onto that of a scanned woman. Returns the warp of all points and her pelvic organs.

    Her pelvis is placed by the hip joints and scaled to the template's distance between them, then matched point by point."""
    b = f.b; H = {}
    for x in ("pelvis", "uterus", "urinary-bladder", "ovary-l", "ovary-r", "fallopian-tube-l", "fallopian-tube-r"):
        H[x] = glb(WORK / f"hra/3d-vh-f-{x}.glb")
    T, TF = join([v for k, v in H["pelvis"].items() if "spongy" not in k]); TN = normals(T, TF)
    ks = [k for k, t in enumerate(p.t) if t[2] in ("hip bone", "sacrum")]
    M, MF = join([(d[f"v{k}"].astype(float), p.d[f"f{k}"].astype(np.int64)) for k in ks]); MN = normals(M, MF)
    r = np.random.default_rng(2); i = r.choice(len(M), min(len(M), 9000), replace=False); m, mn = M[i], MN[i]
    # similarity, by closest points that face the same way
    s, Q, t = 1.0, np.eye(3), T.mean(0) - m.mean(0); tree = cKDTree(np.c_[T, TN * 0.02])
    for _ in range(60):
        x = s * m @ Q + t; e, j = tree.query(np.c_[x, mn @ Q * 0.02]); ok = e < np.percentile(e, 85)
        a, c = m[ok], T[j[ok]]; ca, cc = a.mean(0), c.mean(0); U, S, Vt = np.linalg.svd((a - ca).T @ (c - cc)); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        Q = U @ D @ Vt; s = (S * np.diag(D)).sum() / ((a - ca) ** 2).sum(); t = cc - s * ca @ Q
    x = s * m @ Q + t; e, j = tree.query(np.c_[x, mn @ Q * 0.02])
    print("   her pelvis is %.0f%% of the template's size, tilted %.0f degrees; matched to %.1f mm before morphing" % (100 * s, np.degrees(np.arccos((np.trace(Q) - 1) / 2)), np.median(e) * 1e3))
    # hip sockets of the scan: where the template's sockets land, refined on the spherical surface around them
    hips = np.array([J[b.jid["left_leg"]], J[b.jid["right_leg"]]]); sock = s * hips @ Q + t
    for h in range(2):
        for _ in range(12):
            v = T - sock[h]; l = np.linalg.norm(v, axis=1); near = (l < 0.031) & (l > 0.018) & ((TN * v).sum(1) < -0.8 * l)
            sock[h] = 0.5 * sock[h] + 0.5 * sphere(T[near])
    lift = np.linalg.norm(hips[0] - hips[1]) / np.linalg.norm(sock[0] - sock[1])
    a = (sock[0] - sock[1]) / np.linalg.norm(sock[0] - sock[1]); h = (hips[0] - hips[1]) / np.linalg.norm(hips[0] - hips[1])
    P = (sock[0] + sock[1]) / 2; back = Q.T @ rotvec(np.cross(a @ Q.T, h) if np.linalg.norm(np.cross(a @ Q.T, h)) > 1e-9 else np.zeros(3)).T
    place = lambda x: (x - P) @ back * lift + hips.mean(0)
    T2, N2 = place(T), TN @ back; tree = cKDTree(np.c_[T2, N2 * 0.02])
    print("   scaled by %.3f to the template's hip distance of %.0f mm; width across the crests %.0f mm" % (lift, 1e3 * np.linalg.norm(hips[0] - hips[1]), 1e3 * np.ptp(T2[:, 0])))
    # morph in steps, from stiff to loose; symmetric, as the template is
    c = m[spread(m, 420)]; ct = cKDTree(m); ci = ct.query(c)[1]; now = m.copy(); flip = np.array([-1, 1, 1.0])
    for step, sm in enumerate((0.3, 0.1, 0.03, 0.01, 0.01, 0.004, 0.004)):
        e, j = tree.query(np.c_[now, mn * 0.02]); g = T2[j] - now
        w = np.exp(-(e / (0.02 if step < 3 else 0.012)) ** 2)
        k = ct.query(c, k=14)[1]; D = (g[k] * w[k][:, :, None]).sum(1) / (w[k].sum(1)[:, None] + 0.3) + (now[ci] - m[ci])
        mir = ct.query(c * flip); D2 = (now - m); near = mir[0] < 0.006
        D[near] = 0.5 * D[near] + 0.5 * (Dm := (g[mir[1]] * w[mir[1]][:, None] + D2[mir[1]]) * flip)[near]
        ex = Extend(c, sm); now = m + ex(D, m)
    e = np.linalg.norm(T2[cKDTree(T2).query(now)[1]] - now, axis=1)
    print("   morphed: median %.1f mm, 90%% %.1f mm from the scan" % (np.median(e) * 1e3, np.percentile(e, 90) * 1e3))
    # everything around follows; the skin, the thigh bones, the spine above L4 and the ribs stay
    fixed = [V[spread(V, 900)]] + [d[f"v{k}"][:: max(1, len(d[f"v{k}"]) // 40)].astype(float) for k, q in enumerate(p.t) if q[1] == "bone" and (q[2] in ("femur", "L1", "L2", "L3") or "rib" in q[2] or q[2].startswith("T"))]
    fx = np.concatenate(fixed); A = np.vstack([c, fx]); ex2 = Extend(A, 0.002); D = np.vstack([D, np.zeros_like(fx)])
    organs = {"uterus": [v for k, v in H["uterus"].items() if "os" not in k.split("_")[-1]], "bladder": list(H["urinary-bladder"].values()),
              "ovary": [*H["ovary-l"].values(), *H["ovary-r"].values()], "uterine tube": [*H["fallopian-tube-l"].values(), *H["fallopian-tube-r"].values()]}
    return lambda x: x + ex2(D, x), {k: [(place(v), q) for v, q in vs] for k, vs in organs.items()}


def lean_body(f, learned, sex):
    h, bmi, age = LEAN[sex]; s = int(sex == "female")
    return learned["M"][s] @ features(h, bmi, age, bool(s))


def main():
    s0 = time.time(); p = Parts(); f = Fit(); b = f.b; q = np.load(OUT / "fit.npz"); u = Unpose(p, f, q); learned, _ = load()
    rest = {}
    bones = [k for k, t in enumerate(p.t) if t[1] in ("bone", "cartilage")]
    for k in bones:
        x = p.d[f"v{k}"].astype(float); label, side = p.t[k][2], int(p.t[k][3])
        y = u.bone(x, label, side)
        rest[k] = u.rigid_blend(x) if y is None else y
    print(f"{len(bones)} bones and cartilages moved, {time.time() - s0:.0f} s", flush=True)
    # soft tissue: near a bone it moves like the bone, near the skin like the skin. Limb and trunk are kept apart; muscles that
    # cross the shoulder pass from one to the other by their distance to the humerus and to the trunk's bones.
    r = np.random.default_rng(0); cloud = {}
    kind = lambda l: "arm" if l in ("humerus", "radius", "ulna", "carpals") or "metacarpal" in l or "finger" in l or "thumb" in l else "leg" if l in ("femur", "tibia", "fibula", "patella", "talus", "calcaneus", "tarsals", "sesamoids") or "metatarsal" in l or "toe" in l else "core"
    for k in bones:
        i = r.choice(len(rest[k]), min(len(rest[k]), 260), replace=False); g, sd = kind(p.t[k][2]), int(p.t[k][3])
        cloud.setdefault((g, sd if g != "core" else 0), []).append((p.d[f"v{k}"][i].astype(float), rest[k][i]))
    hips = [(p.d[f"v{k}"][::9].astype(float), rest[k][::9]) for k in bones if p.t[k][2] in ("hip bone", "sacrum", "L3", "L4", "L5")]
    clouds = {}
    for (g, sd), v in cloud.items():
        if g == "leg": v = v + hips
        A, B = (np.concatenate([x[i] for x in v]) for i in (0, 1)); clouds[g, sd] = (cKDTree(A), B - u.by_skin(A, (g, sd)))

    def follow(x, group):
        y = u.by_skin(x, group); ds = u.groups[group][1].query(x)[0]; bt, shift = clouds[group]
        db, i = bt.query(x, k=10); w = 1 / (db + 0.003) ** 2; w /= w.sum(1, keepdims=True)
        return y + (ds / (ds + db[:, 0] + 1e-4))[:, None] * np.einsum("nk,nkc->nc", w, shift[i]), db[:, 0]

    for k, t in enumerate(p.t):
        if k in rest or t[1] == "skin":
            continue
        x = p.d[f"v{k}"].astype(float); sd = int(t[3])
        if t[2] in ARM: rest[k] = follow(x, ("arm", sd))[0]
        elif t[2] in SHOULDER:
            (a, da), (c, dc) = follow(x, ("arm", sd)), follow(x, ("core", 0)); f_ = np.clip(1.25 * dc / (da + dc + 1e-6) - 0.125, 0, 1)[:, None]; f_ = f_ * f_ * (3 - 2 * f_)
            rest[k] = a * f_ + c * (1 - f_)
        elif t[2] in LEG and sd: rest[k] = follow(x, ("leg", sd))[0]
        else: rest[k] = follow(x, ("core", 0))[0]
    print(f"soft parts moved, {time.time() - s0:.0f} s", flush=True)
    # reshape onto the two templates
    sk = u.skin; c = sk[spread(u.R[sk], 2600, np.where(np.isin(b.region[sk], [4, 7]), 2.0, np.where(np.isin(b.region[sk], [1, 10, 13]), 1.4, 1.0)))]
    js = [i for i, n in enumerate(b.jn) if n not in ("root",)]
    ext = Extend(np.vstack([u.R[c], u.RJ[js]]))
    for sex in ("male", "female"):
        z = lean_body(f, learned, sex); V, J = f.rest(z); V = V.astype(float)
        D = np.vstack([V[c] - u.R[c], J[js] - u.RJ[js]])
        chk = r.choice(sk, 3000); err = np.linalg.norm(ext(D, u.R[chk]) - (V - u.R)[chk], axis=1)
        out = {f"v{k}": (x + ext(D, x)).astype(np.float32) for k, x in rest.items()}
        extra = {}
        if sex == "female":
            warp, organs = female_pelvis(p, out, V, J, f)
            for k in list(out): out[k] = warp(out[k].astype(float)).astype(np.float32)
            extra = {f"{n}|{i}|{a}": x for n, vs in organs.items() for i, vf in enumerate(vs) for a, x in zip("vf", (vf[0].astype(np.float32), vf[1].astype(np.int32)))}
        np.savez(OUT / f"{sex}.npz", V=V.astype(np.float32), J=J, z=z, **out, **extra)
        print(f"{sex}: skin between the {len(c)} centres off by {np.median(err) * 1e3:.2f} mm, 99% {np.percentile(err, 99) * 1e3:.2f}; {time.time() - s0:.0f} s", flush=True)
    np.savez(OUT / "own.npz", V=u.R.astype(np.float32), J=u.RJ, z=u.z)


if __name__ == "__main__":
    main()
