"""Phase 3: one map of the template body's inside, in which every point belongs to exactly one tissue.
python3 -I tools/human-body/anatomy_solid.py male|female -> work/anatomy/<sex>_solid.npz

The parts are turned into 2 mm voxels (finer in hands, feet and head: space is stretched around them first). Bone wins over organ,
organ over muscle. What the source lacks is then filled in from its neighbours: lungs, belly fat, spinal cord and eight muscles
(see `Map.fill`). Last, muscles grow into the gaps between them, as they do in a real limb.
"""
import ctypes, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from numba import njit, prange
from scipy import ndimage as ndi, sparse
from scipy.spatial import ConvexHull, cKDTree
from anatomy_fit import OUT, Parts
from bodies import R, SymmetricGNM
from export import kept
from raster import HERE, WORK, normals

H = 0.0024
BG = 255
# reference organ masses with their blood and contents, g: ICRP Publication 89, table 2.8 (man 73 kg, 176 cm; woman 60 kg, 163 cm); bladder: wall plus about 120 ml
ORGANS = dict(male=dict(liver=1800, spleen=150, kidney=310, pancreas=140, stomach=400, adrenal=14, gallbladder=68, heart=840, brain=1450, **{"small bowel": 1000, "large bowel": 670, "bladder": 170}),
              female=dict(liver=1400, spleen=130, kidney=275, pancreas=120, stomach=370, adrenal=13, gallbladder=56, heart=620, brain=1300, uterus=80, ovary=11, **{"small bowel": 880, "large bowel": 680, "bladder": 150}))
# least distance from skin to muscle, mm, on the lean template (skin 1-2 mm included)
COVER = dict(male=dict(head=2.6, r_hand=2.4, r_foot=2.8, r_forearm=3.4, r_uparm=4, r_shank=4, r_thigh=5.5, back=6, chest=5.5, belly=8, buttock=11),
             female=dict(head=3, r_hand=2.4, r_foot=3, r_forearm=6.5, r_uparm=11, r_shank=6.5, r_thigh=11, back=8.5, chest=8, belly=12, buttock=19))
ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)


def lib():
    so, src = WORK / "anatomy_voxel.dylib", HERE / "anatomy_voxel.c"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["cc", "-O3", "-shared", "-o", str(so), str(src), "-lm"], check=True)
    return ctypes.CDLL(str(so))


@njit(parallel=True, cache=True)
def unwarp(Y, C, Q, M):
    """Inverse of Space.warp, and how much larger a small volume is there."""
    X = np.empty_like(Y); D = np.empty(len(Y))
    for i in prange(len(Y)):
        x = Y[i].copy()
        for it in range(200):
            e = Y[i] - x
            for l in range(len(Q)):
                d = x - C[l]; r = np.sqrt((d * d).sum()); e -= d * (M[l] - 1) * min(1.0, Q[l] / max(r, 1e-9))
            x += 0.6 * e
            if np.abs(e).max() < 1e-7: break
        J = np.eye(3)
        for l in range(len(Q)):
            d = x - C[l]; r = np.sqrt((d * d).sum())
            if r < Q[l]:
                for a in range(3): J[a, a] += M[l] - 1
            else:
                k = (M[l] - 1) * Q[l] / r
                for a in range(3):
                    for b in range(3): J[a, b] += k * ((a == b) - d[a] * d[b] / (r * r))
        X[i] = x
        D[i] = J[0, 0] * (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]) - J[0, 1] * (J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0]) + J[0, 2] * (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0])
    return X, D


@njit(parallel=True, cache=True)
def sample(G, q, step):
    """Trilinear lookup of a coarse lattice (last axis: values) at voxel positions q."""
    out = np.empty((len(q), G.shape[3]), np.float32)
    for i in prange(len(q)):
        a, b, c = q[i, 0] / step, q[i, 1] / step, q[i, 2] / step
        i0, j0, k0 = min(int(a), G.shape[0] - 2), min(int(b), G.shape[1] - 2), min(int(c), G.shape[2] - 2); a -= i0; b -= j0; c -= k0
        for v in range(G.shape[3]):
            s = 0.0
            for e in range(8):
                x, y, z = e >> 2, e >> 1 & 1, e & 1
                s += G[i0 + x, j0 + y, k0 + z, v] * (a if x else 1 - a) * (b if y else 1 - b) * (c if z else 1 - c)
            out[i, v] = s
    return out


class Space:
    """World metres <-> voxel units. Around each lens centre distances are stretched by m within radius r and shifted beyond."""
    STEP = 5

    def __init__(self, J, jid, V):
        g = lambda n: J[jid[n]]; self.lens = []
        for s in ("left", "right"):
            self.lens += [(g(f"{s}_hand") * 0.35 + g(f"{s}_hand_middle_2") * 0.65, 0.105, 1.8), (g(f"{s}_foot") * 0.45 + g(f"{s}_toe_base") * 0.55, 0.125, 1.4)]
        self.lens.append((g("head") * 0.35 + (g("left_eye") + g("right_eye")) / 2 * 0.65, 0.11, 1.25))
        q = self.warp(V); self.o = q.min(0) - 4 * H; self.n = tuple(int(v) for v in np.ceil((q.max(0) + 4 * H - self.o) / H))
        g = np.stack(np.meshgrid(*[np.arange(0, k + 2 * self.STEP, self.STEP) for k in self.n], indexing="ij"), -1); x, j = self.back(g.reshape(-1, 3), True); self.grid = np.c_[x, j].reshape(*g.shape[:3], 4).astype(np.float32)

    def warp(self, x):
        y = np.array(x, float)
        for c, r, m in self.lens:
            d = x - c; l = np.linalg.norm(d, axis=1, keepdims=True); y += d * (m - 1) * np.minimum(1, r / np.maximum(l, 1e-9))
        return y

    def to(self, x):
        return (self.warp(np.asarray(x, float)) - self.o) / H

    def back(self, v, stretch=False):
        x, j = unwarp(np.asarray(v, float) * H + self.o, *(np.array([l[i] for l in self.lens]) for i in range(3)))
        return (x, j) if stretch else x

    def look(self, q):
        """Position and stretch of voxels, from the lattice."""
        return sample(self.grid, np.asarray(q, np.float32) + 0.5, self.STEP)


def cover(sex, b, V, J, vid):
    """Least distance from skin to muscle at every skin vertex, metres."""
    c, reg = COVER[sex], b.region[vid]; out = np.zeros(len(vid)); T = reg == R["torso"]; hip, arm = J[b.jid["left_leg"]], J[b.jid["left_arm"]]
    for n in ("head", "r_hand", "r_foot", "r_forearm", "r_uparm", "r_shank", "r_thigh"):
        for m in {n, n.replace("r_", "l_")}: out[reg == R[m]] = c[m if n == "head" else n]
    out[out == 0] = c["head"]; y, z = V[:, 1], V[:, 2]; waist = hip[1] + 0.40 * (arm[1] - hip[1]); mid = J[b.jid["spine_1"]][2]
    out[T] = np.where(z[T] < mid - 0.01, c["back"], np.where(y[T] < waist + 0.05, c["belly"], c["chest"]))
    out[(T | (reg == R["r_thigh"]) | (reg == R["l_thigh"])) & (z < hip[2]) & (y < hip[1] + 0.09) & (y > hip[1] - 0.13)] = c["buttock"]
    return out / 1e3


class Skin:
    def __init__(self, V, F, use):
        self.V, self.F = V, F; self.use = np.nonzero(use)[0]; self.N = normals(V, F); E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); A = sparse.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (len(V),) * 2).tocsr(); A = ((A + A.T) > 0).astype(float)
        self.A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; self.tree = cKDTree(V[use])

    def smooth(self, x, rounds):
        for _ in range(rounds): x = 0.5 * x + 0.5 * (self.A @ x)
        return x

    def depth(self, X):
        """Signed distance below the skin, the outward normal there and the skin vertices it came from."""
        d, i = self.tree.query(X, k=5, workers=-1); i = self.use[i]; w = 1 / (d + 1e-3) ** 2; w /= w.sum(1, keepdims=True); n = np.einsum("ij,ijk->ik", w, self.N[i]); n /= np.linalg.norm(n, axis=1, keepdims=True)
        s = np.einsum("ij,ijk,ik->i", w, self.V[i] - X[:, None], n)
        return np.where(d[:, 0] > 0.02, np.sign(s) * d[:, 0], s), n, i, w


def squeeze(sex, b, skin, vid, J, X, layer, mouth):
    """Push what lies too close under the skin inwards; the push fades out over 5 cm of depth, so sheets keep their thickness."""
    s, n, i, w = skin.depth(X); base = skin.smooth(cover(sex, b, skin.V, J, vid), 12); need = np.where(layer == "muscle", 1.0, 0.0) * base[i[:, 0]] + np.where(layer == "muscle", 0, np.minimum(0.003, base[i[:, 0]]))
    p = np.zeros(len(skin.V)); use = ~mouth & (s < 0.03); np.maximum.at(p, i[use, 0], np.minimum(need - s, 0.022)[use]); p = np.maximum(p, 0)
    for _ in range(2): p = np.maximum(p, (skin.A.sign().multiply(p[None, :])).max(1).toarray().ravel())
    p = skin.smooth(p, 10); q = np.einsum("ij,ij->i", w, p[i]); f = np.clip(1 - s / 0.05, 0, 1); f = f * f * (3 - 2 * f) * (0.75 + 0.25 * (s < 0)); q = np.where(mouth, 0, q * np.where(s < 0, 1, f))
    return X - n * q[:, None], s, q


class Map:
    """Rules for what the source leaves empty. Lengths in metres. Work happens in a box of voxels (`focus`)."""

    def __init__(self, sex):
        self.t0 = time.time(); self.sex = sex; self.C = lib(); self.p = p = Parts(); self.d = d = np.load(OUT / f"{sex}.npz"); self.b = b = SymmetricGNM(); self.J, V = d["J"], d["V"].astype(float)
        self.vid, F, *_ = kept(b); self.F = np.searchsorted(self.vid, F); self.V = V[self.vid]; self.names, self.layer = ["outside"], ["outside"]
        self.sp = Space(self.J, b.jid, self.V); self.n = self.sp.n; self.L = np.zeros(self.n, np.uint8); self.say(sex, "grid", self.n, "%.0f million voxels" % (np.prod(self.n) / 1e6))
        # parts, squeezed under the skin
        own = {}
        for q in d.files:
            if q.endswith("|v"): own.setdefault(q.split("|")[0], []).append((d[q].astype(float), d[q[:-1] + "f"]))
        rows = []
        for lay in ("bone", "cartilage", "organ", "vessel", "tree", "muscle"):
            for l in sorted({t[2] for t in p.t if t[1] == lay}):
                if l in ("linea alba", "platysma") or (own and l in ("bladder", "prostate")): continue
                rows += [(lay, l, k, d[f"v{k}"].astype(float), p.d[f"f{k}"]) for k in p.pick(l, layer=lay)]
        rows += [("organ", l, -1, v, f) for l, g in own.items() for v, f in g]; self.rows = rows
        X = np.concatenate([r[3] for r in rows]); lay = np.repeat([r[0] for r in rows], [len(r[3]) for r in rows]); mouth = np.repeat([r[1] in ("teeth", "tongue", "mandible", "eye", "throat", "larynx", "nose cartilage") for r in rows], [len(r[3]) for r in rows])
        self.skin = Skin(self.V, self.F, b.skin[self.vid]); X, s, q = squeeze(sex, b, self.skin, self.vid, self.J, X, lay, mouth)
        self.say("squeezed: %.1f%% of points moved more than 2 mm, 99%% %.1f mm, most %.1f mm" % (100 * (q > 0.002).mean(), np.percentile(q, 99) * 1e3, q.max() * 1e3)); at = np.cumsum([0] + [len(r[3]) for r in rows]); self.pushed = {}
        for k, r in enumerate(rows): a = slice(at[k], at[k + 1]); o = self.pushed.get(r[1], (0, 0)); self.pushed[r[1]] = (max(o[0], q[a].max() * 1e3), max(o[1], -s[a].min() * 1e3))
        self.rows = [(*r[:3], X[at[k]:at[k + 1]], r[4]) for k, r in enumerate(rows)]

    def say(self, *a):
        print(f"{time.time() - self.t0:4.0f} s", *a, flush=True)

    # ---------------------------------------------------------------- parts to voxels
    def solid(self, v, f):
        n, q = self.n, self.sp.to(v).astype(np.float32); a = np.maximum(np.floor(q.min(0)).astype(int) - 1, 0); e = np.minimum(np.ceil(q.max(0)).astype(int) + 1, n); m = e - a; o = np.zeros(m, np.uint8); f = np.ascontiguousarray(f, np.int32)
        k = self.C.raster(ptr(np.ascontiguousarray(q)), ptr(f), len(f), *map(int, a), *map(int, m), ptr(o)); return tuple(slice(x, y) for x, y in zip(a, e)), o, k

    def shell(self, v, f):
        """A part whose surface is not closed, or hollow: everything its walls enclose."""
        t = v[f]; w = np.random.default_rng(1).dirichlet((1, 1, 1), (12, len(f))); q = self.sp.to(np.concatenate([v, np.einsum("kfi,fij->kfj", w, t).reshape(-1, 3)])).astype(int); a = q.min(0) - 4; o = np.zeros(q.max(0) + 5 - a, bool); o[tuple((q - a).T)] = True
        o = ndi.binary_fill_holes(self.dist(o) <= 6); return tuple(slice(x, x + y) for x, y in zip(a, o.shape)), ((self.dist(~o) > 6) * 255).astype(np.uint8), 0

    def voxelise(self):
        L = self.L; S, occ = np.zeros(self.n, np.uint8), np.zeros(self.n, np.uint8); open_ = 0
        for lays in (("bone", "cartilage"), ("organ",), ("vessel", "tree"), ("muscle",)):
            new = np.zeros(self.n, np.uint8)
            for lay, l, k, v, f in self.rows:
                if lay not in lays: continue
                c = self.code(l, lay); s, o, bad = self.shell(v, f) if k < 0 else self.solid(v, f); open_ += bad > 0
                o = (o.astype(np.uint16) * (255 - occ[s]) // 255).astype(np.uint8); w = o > np.maximum(S[s], 90); L[s][w] = c; S[s] = np.maximum(S[s], np.where(w, o, 0).astype(np.uint8)); new[s] = np.maximum(new[s], o)
            np.maximum(occ, new, out=occ)
        s, o, _ = self.solid(self.V, self.F); inside = np.zeros(self.n, bool); inside[s] = o > 127
        self.whole(); eye = self.J[self.b.jid["left_eye"]]; lip = self.sp.to([[0, eye[1] - 0.065, eye[2]]])[0]; a, r = lip.astype(int), 48  # the mouth is a hollow of the skin: fill it
        m = tuple(slice(max(0, a[i] - r), a[i] + r) for i in range(3)); sub = inside[m].copy(); self.box = m; self.k = 1.3; sub = self.close(sub, 0.004); inside[m] |= self.holes(sub) | self.holes(sub.transpose(1, 0, 2)).transpose(1, 0, 2); self.whole()
        self.say("parts and skin; %d parts not closed; outside the skin: %.2f%% of the voxels" % (open_, 100 * np.count_nonzero((L > 0) & ~inside) / np.count_nonzero(L)))
        self.depth = self.dist(~inside); L[(self.depth < 4)] = 0; L[(self.depth >= 4) & (L == 0)] = BG

    # ---------------------------------------------------------------- tools
    def code(self, n, lay):
        if n not in self.names: self.names.append(n); self.layer.append(lay)
        return self.names.index(n)

    def whole(self):
        self.box = (slice(None),) * 3; self.k = 1.0; self.pts = None

    def focus(self, lo, hi, over=()):
        """Limit the work to a box given in metres and list the voxels that may be filled: the empty ones and those of `over`."""
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]); q = self.sp.to(c); a = np.maximum(q.min(0).astype(int), 0); e = np.minimum(q.max(0).astype(int) + 1, self.n)
        self.box = tuple(slice(x, y) for x, y in zip(a, e)); self.open = np.zeros(256, bool); self.open[[BG] + [self.names.index(x) for x in over if x in self.names]] = True; self.pts = np.nonzero(self.open[self.L[self.box]]); q = self.sp.look(np.stack(self.pts, 1) + a)
        self.P = q[:, :3]; self.k = float(np.cbrt(np.median(q[:, 3]))); self.d_ = self.at(self.depth[self.box]) / self.m; return np.abs(q[:, 0]), q[:, 1], q[:, 2]

    @property
    def m(self): return 3 * self.k / H  # thirds of a voxel in a metre

    def at(self, vol): return vol[self.pts]

    def dist(self, mask):
        out = np.empty(mask.shape, np.uint8); q = np.ascontiguousarray(mask, np.uint8); self.C.chamfer(ptr(q), *q.shape, ptr(out)); return out

    def close(self, mask, r):
        t = int(r * self.m); pad = np.pad(mask, 2); return (self.dist(self.dist(pad) > t) > t)[2:-2, 2:-2, 2:-2]

    def lut(self, x):
        l = np.zeros(256, bool); l[x] = True; return l[self.L[self.box]]

    def is_(self, *names): return self.lut([self.names.index(n) for n in names if n in self.names])

    def of(self, *layers): return self.lut([i for i, l in enumerate(self.layer) if l in layers])

    def near(self, *names): return self.at(self.dist(self.is_(*names))) / self.m

    def put(self, sel, name, lay="muscle"):
        sub = self.L[self.box]; v = sub[self.pts]; v[sel & self.open[v]] = self.code(name, lay); sub[self.pts] = v

    def free(self): return self.at(self.L[self.box]) == BG

    def grow(self, sources, reach, fill=BG):
        s = np.zeros(256, np.uint8); s[[self.names.index(n) for n in sources if n in self.names]] = 1; sub = np.ascontiguousarray(self.L[self.box]).copy(); self.C.spread_labels(ptr(sub), *sub.shape, fill, ptr(s), int(reach * self.m)); self.L[self.box] = sub

    def v(self, label, side=None):
        return np.concatenate([r[3] for r in self.rows if r[1] == label and (side is None or int(self.p.t[r[2]][3]) == side)])

    def holes(self, ring):
        """Enclosed space, slice by slice from head to foot."""
        out = np.zeros_like(ring)
        for j in range(ring.shape[1]): out[:, j] = ndi.binary_fill_holes(ring[:, j])
        return out

    def resize(self, name, ml, into):
        """Grow or shrink one tissue in even layers until it has the wanted volume."""
        c = self.names.index(name); me = self.L == c if name in ("brain",) else None
        if me is None: full = np.zeros(self.n, bool); full[self.box] = self.L[self.box] == c; me = full
        w = np.nonzero(me); box = tuple(slice(max(0, a.min() - 16), a.max() + 17) for a in w); q = self.sp.look(np.stack(w, 1)[::50])[:, 3]; cell = H**3 / q.mean() * 1e6; have = len(w[0]) * cell; diff = int(abs(ml - have) / cell); sub = self.L[box]; m = me[box]; up = ml > have
        D = self.dist(m if up else ~m); free = np.isin(sub, [self.names.index(x) for x in into if x in self.names]) if up else m; c_ = np.cumsum(np.bincount(D[free], minlength=256)); t = min(int(np.searchsorted(c_, diff)), 45); ring = free & (D == t); inner = free & (D < t)
        left = diff - (c_[t - 1] if t else 0); i = np.nonzero(ring); keep = np.random.default_rng(1).permutation(len(i[0]))[:max(left, 0)] if False else np.arange(len(i[0]))[: 0]; sub[inner] = c if up else self.names.index(into[0])
        if left > len(i[0]) / 2: sub[i] = c if up else self.names.index(into[0])
        self.sized[name] = (have / ml, np.count_nonzero(sub == c) * cell / ml)

    # ---------------------------------------------------------------- filling
    def fill(self):
        L, names, say, J, jid, v = self.L, self.names, self.say, self.J, self.b.jid, self.v; self.sized = {}; put, near = self.put, self.near; mid = lambda k: v(k).mean(0)
        spine = [f"{r}{i}" for r, k in (("C", 7), ("T", 12), ("L", 5)) for i in range(1, k + 1)]; canal = np.array(sorted((mid(k)[1], v(k)[:, 2].max() - 0.034) for k in spine if k != "C1")).T
        ribs = [f"{x} rib" for x in "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split()]; belly = ["liver", "gallbladder", "stomach", "spleen", "pancreas", "kidney", "adrenal", "small bowel", "large bowel", "bladder", "uterus", "ovary", "uterine tube", "prostate"]
        T7, T9, T12, L5 = (mid(k)[1] for k in ("T7", "T9", "T12", "L5")); hip = v("hip bone", 1); crest, seat = hip[:, 1].max(), hip[:, 1].min(); pubis = hip[hip[:, 0] < 0.03][:, 1].max(); sac = v("sacrum"); arm = J[jid["left_arm"]]; eye = J[jid["left_eye"]]
        # ---- head
        top = self.V[:, 1].max(); X, Y, Z = self.focus([-0.1, mid("C3")[1], self.V[:, 2].min()], [0.1, top, self.V[:, 2].max()]); inside = self.close(self.is_("skull", "brain"), 0.016)
        put(self.at(inside) & (near("brain") < 0.014) & (Y > v("brain")[:, 1].min()), "brain fluid", "fill"); self.resize("brain", ORGANS[self.sex]["brain"] / 1.05, ["brain fluid"])
        jaw = v("mandible"); ram = jaw[np.abs(jaw[:, 0]) > np.abs(jaw[:, 0]).max() - 0.022]; dj, dk = near("mandible"), near("skull"); rz = np.median(ram[:, 2]); arch = eye[1] - 0.022; low = ram[:, 1].min()
        rx = np.interp(Y, [low, arch], [np.percentile(np.abs(ram[:, 0]), 30), np.percentile(np.abs(ram[:, 0]), 75)])
        put((dj < 0.012) & (X > rx) & (Y > low - 0.002) & (Y < arch + 0.004) & (np.abs(Z - rz) < 0.021 - 0.15 * (arch - Y)) & (self.d_ > 0.006), "masseter"); put((dj < 0.013) & (X < rx) & (X > 0.018) & (Y > low + 0.004) & (Y < arch) & (np.abs(Z - rz + 0.002) < 0.019), "pterygoids")
        fan = ((Z - rz + 0.012) / 0.052) ** 2 + ((Y - arch) / 0.075) ** 2 < 1; put((X > 0.035) & (dk < 0.012) & fan & (Y > arch - 0.012) & (self.d_ > 0.004), "temporalis"); say("head")
        # ---- trunk
        X, Y, Z = self.focus([-arm[0] - 0.03, seat - 0.04, self.V[:, 2].min()], [arm[0] + 0.03, mid("C1")[1], self.V[:, 2].max()]); cz = np.interp(Y, *canal); d = self.d_; y_of = lambda y: int(self.sp.to([[0, y, 0]])[0, 1]) - self.box[1].start
        put((X < 0.0095) & (np.abs(Z - cz + 0.012) < 0.0105) & (Y > L5) & (near(*spine) < 0.009), "spinal cord", "organ"); put(self.at(self.close(self.is_("heart"), 0.006)) & (Y < mid("T3")[1]), "heart", "organ")
        cage = self.is_(*ribs, "sternum", "rib cartilage", "intercostals", *[f"T{i}" for i in range(1, 13)]); q = np.stack(np.nonzero(cage), 1); q = q[np.argsort(q[:, 1])]; js = q[:, 1]; hull = np.zeros(cage.shape, bool); gx, gz = np.ogrid[:cage.shape[0], :cage.shape[2]]
        for j in range(js[0], js[-1] + 1):
            w = q[np.searchsorted(js, j - 4):np.searchsorted(js, j + 5)][:, [0, 2]]
            if len(np.unique(w[:, 0])) < 4: continue
            ins = np.ones(cage.shape[::2], bool)
            for a, b_, c in ConvexHull(np.unique(w, axis=0)).equations: ins &= a * gx + b_ * gz + c < -1.2
            hull[:, j] = ins
        under = self.is_("diaphragm", "liver", "stomach", "spleen"); dome = np.where(under.any(1), under.shape[1] - 1 - np.argmax(under[:, ::-1], 1), -1); dome = dome[tuple(ndi.distance_transform_edt(dome < 0, return_distances=False, return_indices=True))].astype(np.float32)
        above = np.arange(under.shape[1])[None, :, None] > ndi.gaussian_filter(dome, 1.5)[:, None, :]
        wall = self.close(cage | self.is_("diaphragm"), 0.011); room = hull & above & ~wall & (L[self.box] == BG) | self.is_("bronchial tree"); room[:, : y_of(v("L1")[:, 1].min())] = False; room[:, y_of(v("first rib")[:, 1].max() + 0.012):] = False
        core = self.dist(~room) > 9; lab, k = ndi.label(core); size = np.bincount(lab.ravel()); size[0] = 0; core = (size > 0.03 * size.sum())[lab] & (lab > 0); lung = room & (self.dist(core) < 14)
        gap = (near("heart", "great vessels", "gullet", "windpipe", "thymus") < 0.004) | ((X < 0.02) & (near(*[f"T{i}" for i in range(1, 13)]) < 0.006)); put(self.at(lung) & ~gap, "lung", "organ"); L[self.box][self.is_("bronchial tree")] = self.code("lung", "organ")
        put(self.at(wall & hull & above) & (near(*ribs, "rib cartilage") < 0.012) & (X > 0.03), "intercostals"); put(self.at(hull & above), "loose tissue", "fill"); say("chest")
        # deep back: multifidus against the spine, erector spinae beside it, quadratus lumborum in front
        tip = np.interp(Y, *np.array(sorted((v(k)[:, 1].min(), v(k)[:, 2].min()) for k in spine)).T); back = (cz - 0.012 + tip) / 2; half = (cz - 0.012 - tip) / 2 + 0.004; tail = np.interp(Y, [sac[:, 1].min() + 0.03, L5, mid("L3")[1], T12, T7, T7 + 0.1], [0.35, 0.85, 1.05, 1, 0.75, 0.55])
        behind = (Z < cz - 0.010) & (Y > sac[:, 1].min() + 0.03) & (d > COVER[self.sex]["back"] / 1e3)
        put(behind & ((X / 0.026) ** 2 + ((Z - back) / half) ** 2 < 1) & (Y < mid("C3")[1]), "multifidus"); put(behind & (((X - 0.044) / (0.036 * tail)) ** 2 + ((Z - back - 0.002) / (half * tail)) ** 2 < 1) & (Y < T7 + 0.05), "erector spinae")
        r12 = v("twelfth rib"); put((((X - 0.06) / 0.027) ** 2 + ((Z - cz + 0.004) / 0.017) ** 2 < 1) & (Y > crest - 0.02) & (Y < r12[:, 1].mean()), "quadratus lumborum"); say("deep back")
        symph = hip[hip[:, 0] < 0.02][:, 2].mean(); soft = ("small bowel", "large bowel", "stomach", "liver"); trunk = ([-arm[0] - 0.03, seat - 0.04, self.V[:, 2].min()], [arm[0] + 0.03, mid("C1")[1], self.V[:, 2].max()]); X, Y, Z = self.focus(*trunk, over=soft); cz = np.interp(Y, *canal); d = self.d_
        # wall of the belly: inwards from the outer oblique, which is a sheet that reaches the midline
        do, dr = near("external oblique"), near("rib cartilage"); q = np.stack(np.nonzero(self.is_("external oblique")), 1)[::7]; k = np.nonzero(do < 0.014)[0]; behind = np.zeros(len(X), bool)
        behind[k] = d[k] > self.depth[self.box][tuple(q.T)][cKDTree(q).query(np.stack([a[k] for a in self.pts], 1), workers=-1)[1]] / self.m  # deeper than the oblique next to it
        front = Z > cz + 0.05; oval = np.interp(Y, [pubis, pubis + 0.1, T9], [0.035, 0.066, 0.075])
        put(front & (X < oval) & (Y > pubis - 0.012) & (Y < T9 + 0.02) & ((do < 0.0125) & behind | (dr < 0.008)) & (d > 0.008) & (X > 0.003), "rectus abdominis"); put(front & (X <= 0.003) & (Y > pubis - 0.012) & (Y < T9) & (do < 0.0125) & behind, "abdominal wall")
        put((do < 0.0105) & behind & (Y > pubis - 0.005) & (Y < v("tenth rib")[:, 1].mean()) & (Z > cz - 0.03) & (X > 0.03), "abdominal wall"); say("belly wall"); X, Y, Z = self.focus(*trunk); cz = np.interp(Y, *canal); d = self.d_
        solid = self.of("bone", "cartilage", "muscle") | self.is_("great vessels"); ring = self.close(solid, 0.009); hol = self.holes(ring | self.is_(*belly)); core = hol & ~ring; core[:, y_of(T7):] = False; core[:, : y_of(pubis - 0.03)] = False
        lab, k = ndi.label(self.dist(~core) > 6); hit = np.bincount(lab[self.is_(*belly) & (lab > 0)], minlength=k + 1); hit[0] = 0; core &= self.dist((hit > 0.02 * hit.sum())[lab]) < 9; cav = self.dist(core) <= 0.009 * self.m
        put((self.at(cav) | (near(*belly) < 0.004) & self.at(hol)) & (Y < T7) & (Z > cz + 0.002) & (Y > pubis - 0.02) & ((Y > pubis + 0.006) | (Z < symph)), "belly fat", "fill"); put(self.at(self.close(self.is_(*belly), 0.012)) & (Y < pubis), "loose tissue", "fill")
        for x, g in ORGANS[self.sex].items():
            if x != "brain": self.resize(x, g / 1.05, ["loose tissue", "lung"] if x == "heart" else ["belly fat", "liver"] if x == "gallbladder" else ["belly fat", "loose tissue"])
        say("belly")
        X, Y, Z = self.focus(*trunk); cz = np.interp(Y, *canal); d = self.d_
        # broad muscle of the back: a sheet on the ribs and the deep muscles, from the spine and the hip to the armpit
        deep = self.close(self.of("bone", "cartilage", "muscle", "organ", "fill"), 0.014); az = np.degrees(np.arctan2(X, -(Z - cz - 0.03))); lift = np.interp(az, [0, 40, 62, 85, 110], [T7 - 0.01, T7, T7 + 0.06, arm[1] - 0.075, arm[1] - 0.085])
        first = np.interp(Y, [crest - 0.02, crest + 0.03, T12, T7], [48, 42, 16, 0]); thick = np.interp(az, [0, 25, 60, 95], [0.003, 0.005, 0.0095, 0.010]) * (1 if self.sex == "male" else 0.75)
        lat = (X < arm[0] - 0.005) & (az > first) & (az < 98) & (Y > crest - 0.02 + 0.0009 * np.maximum(az - 45, 0)) & (Y < lift) & (d > COVER[self.sex]["back"] / 1e3 - 0.001); put(lat & ~self.at(deep) & (self.at(self.dist(deep)) / self.m < thick), "latissimus dorsi")
        # the source man has flat buttocks: his gluteus maximus grows up to the usual cover
        g = near("gluteus maximus"); put((g < 0.012) & (d > COVER[self.sex]["buttock"] / 1e3 - 0.001) & (Z < cz) & (Y < crest - 0.05), "gluteus maximus"); say("back sheet and buttock")
        if self.sex == "female":  # gland and its fat: where the chest wall lies deep under the skin
            nip = J[jid["spine_3"]]; out = near("pectoralis major", "serratus anterior", *ribs) ; put((Z > cz + 0.08) & (X > 0.02) & (Y < arm[1] - 0.06) & (Y > T9) & (d > 0.009) & (out > 0.003) & (self.at(self.dist(self.is_("belly fat", "rectus abdominis", "lung"))) / self.m > 0.004) & (d + out > 0.022), "breast tissue", "fill")
        # ---- everywhere: muscles fill the space between them; what is left inside their common outline is loose tissue, the rest fat under the skin
        self.whole(); self.k = 1.2; thin = ("diaphragm", "pelvic floor", "throat", "iliotibial tract"); flesh = [x for x, l in zip(names, self.layer) if l == "muscle" and x not in thin]
        out = self.close(self.lut([i for i, l in enumerate(self.layer) if i and names[i] != "breast tissue"]), 0.010); self.grow(["skull"], 0.003); L[(L == BG) & ~out] = 0; lab, k = ndi.label(L == 0); L[(L == 0) & (lab != lab[0, 0, 0])] = BG; del lab
        self.grow(flesh, 0.007); L[L == BG] = self.code("loose tissue", "fill"); say("filled")
        # the sheets of the belly wall are thinner than a few voxels in places and leave pits: close them, and let the outer layer be one
        # muscle on each side of a smooth line, rectus in front and outer oblique beside it
        sheets = ("external oblique", "abdominal wall", "rectus abdominis"); X, Y, Z = self.focus(*trunk, over=(*sheets, "loose tissue", names[0])); cz = np.interp(Y, *canal); wall = self.is_(*sheets); shut = self.close(wall, 0.008)
        t = self.at(self.dist(self.is_(names[0]) & ~shut)) / self.m; oval = np.interp(Y, [pubis, pubis + 0.1, T9, T9 + 0.05], [0.035, 0.066, 0.075, 0.07]); outer = self.at(shut) & (self.d_ > 0.004) & (Z > cz) & (Y > pubis - 0.004)
        put(outer & (t < 0.006) & (X >= oval), "external oblique"); put(outer & (t < 0.008) & (X < oval) & (Y < T9 + 0.02), "rectus abdominis"); put(outer & (t < 0.010) & (X <= 0.003) & (Y < T9 + 0.02), "abdominal wall"); say("belly wall closed")

    def report(self):
        q = np.nonzero(self.L); w = H**3 / self.sp.look(np.stack(q, 1))[:, 3] * 1e6; vol = np.bincount(self.L[q], w, 256); q = np.nonzero(self.depth); body = (H**3 / self.sp.look(np.stack(q, 1))[:, 3]).sum() * 1e3
        print("pushed in most (mm; was outside by):", ", ".join(f"{k} {a:.0f} ({b:.0f})" for k, (a, b) in sorted(self.pushed.items(), key=lambda r: -r[1][0])[:40]))
        print("organs, share of the reference before and after:", ", ".join(f"{k} {a:.2f}>{b:.2f}" for k, (a, b) in self.sized.items())); print(f"body {body:.2f} l, under the skin {body - vol.sum() / 1e3:.2f} l")
        for lay in ("bone", "cartilage", "organ", "vessel", "muscle", "fill"):
            r = sorted(((vol[i], x) for i, (x, l) in enumerate(zip(self.names, self.layer)) if l == lay), reverse=True); print(f"  {lay} {sum(a for a, _ in r) / 1e3:.2f} l:", ", ".join(f"{x} {a:.0f}" for a, x in r[: 14 if lay == "bone" else 80]))
        return vol


def main(sex):
    m = Map(sex); m.voxelise(); m.fill(); m.L = np.ascontiguousarray(m.L); soft = np.array([l in ('muscle', 'fill', 'outside') for l in m.layer] + [False] * (256 - len(m.layer)), np.uint8); m.C.tidy(ptr(m.L), *m.n, 4, ptr(soft)); vol = m.report()
    np.savez_compressed(OUT / f"{sex}_solid.npz", L=m.L, body=np.packbits(m.depth > 0), names=np.array(m.names), layer=np.array(m.layer), o=m.sp.o, volume=vol); m.say("saved")


if __name__ == "__main__":
    main(sys.argv[1])
