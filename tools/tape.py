"""A virtual tape measure: ANSUR II and NHANES body measurements on any body of bodies.py, with exact gradients.

Definitions follow Hotzman et al., "Measurer's Handbook: US Army and Marine Corps Anthropometric Surveys" (TR-11/017).
A girth is the length of the convex outline of a cut through the body, because a tape spans hollows. Landmarks (navel,
acromion, ...) are fixed vertices found once on each template; levels defined by "the most protruding point" follow it.

    t = Tape(body); values, jacobian = t.measure(z, keys)      metres; the jacobian is None for non-linear bodies
"""

import numpy as np
from scipy.spatial import ConvexHull

from bodies import R
from raster import normals

# The 12 measurements of the Phase 0 gate and the ANSUR II column of each.
GATE = {
    "stature": "stature", "crotch_height": "crotchheight", "acromial_height": "acromialheight", "sleeve_outseam": "sleeveoutseam",
    "bideltoid_breadth": "bideltoidbreadth", "neck_girth": "neckcircumference", "chest_girth": "chestcircumference",
    "waist_girth": "waistcircumference", "buttock_girth": "buttockcircumference", "thigh_girth": "thighcircumference",
    "calf_girth": "calfcircumference", "wrist_girth": "wristcircumference",
}
# Never shown to the fit: does the model fill in the rest of the person correctly?
HELD_OUT = {
    "chest_depth": "chestdepth", "waist_breadth": "waistbreadth", "waist_depth": "waistdepth", "hip_breadth": "hipbreadth",
    "buttock_depth": "buttockdepth", "lower_thigh_girth": "lowerthighcircumference", "ankle_girth": "anklecircumference",
    "midpatella_height": "kneeheightmidpatella",
}
NHANES = {"stature": "BMXHT", "waist_girth_iliac": "BMXWAIST", "hip_girth": "BMXHIP", "arm_girth": "BMXARMC"}
# Phase 1 adds these when it learns how men and women differ. Lengths that ANSUR II takes between bony points use the joint
# centres here; the constant difference is part of the calibration in learn.py. Left out: ANSUR II's chest breadth, which at
# 289 mm against a 1,059 mm girth cannot be the outer width.
MORE = {
    "shoulder_girth": "shouldercircumference", "biacromial_breadth": "biacromialbreadth",
    "chest_height": "chestheight", "navel_height": "waistheightomphalion", "buttock_height": "buttockheight",
    "sternum_height": "suprasternaleheight", "hip_joint_height": "trochanterionheight", "malleolus_height": "lateralmalleolusheight",
    "upper_arm_length": "acromionradialelength", "forearm_length": "radialestylionlength", "hand_length": "handlength",
    "hand_breadth": "handbreadth", "foot_length": "footlength", "foot_breadth": "footbreadthhorizontal",
    "head_breadth": "headbreadth", "head_length": "headlength", "biceps_girth": "bicepscircumferenceflexed",
    "forearm_girth": "forearmcircumferenceflexed",
}
NHANES_MORE = {"upper_leg_length": "BMXLEG", "upper_arm_length": "BMXARML"}
UP = np.array([0.0, 1.0, 0.0])


class Tape:
    def __init__(self, body):
        self.b = body
        self.V, self.J = body.shape(np.zeros(body.K))
        self.N = normals(self.V, body.F)
        self.floor0 = self.V[body.skin, 1].min()
        self.top0 = self.V[body.skin, 1].max() if body.linear else body.last["height"] + self.floor0
        self.H = self.top0 - self.floor0
        F = body.F[body.skin[body.F].all(1)]
        self.F = F
        self.E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
        self._landmarks()
        self._cuts()

    # ------------------------------------------------------------------ landmarks on the template

    def _near(self, p, mask):
        i = np.nonzero(mask & self.b.skin)[0]
        return int(i[np.linalg.norm(self.V[i] - p, axis=1).argmin()])

    def _in(self, *names):
        return np.isin(self.b.region, [R[n] for n in names])

    def _landmarks(self):
        V, J, N, j, h = self.V, self.J, self.N, self.b.joint, self.H / 1.71
        torso = self._in("torso")
        L = self.L = {}
        mid = torso & (np.abs(V[:, 0]) < 0.010 * h) & (V[:, 1] < J[j("neck")][1] - 0.15 * h)
        L["crotch"] = int(np.nonzero(mid)[0][V[mid, 1].argmin()])
        crotch = V[L["crotch"]]
        sh, el, wr = J[j("r_shoulder")], J[j("r_elbow")], J[j("r_wrist")]
        for r in (1.0, 1.6, 2.5, 4.0):  # widen until the coarsest mesh has a vertex there
            top = ((torso | self._in("r_uparm")) & (np.abs(V[:, 0] - sh[0] + 0.018 * h) < 0.012 * h * r)
                   & (np.abs(V[:, 2] - sh[2]) < 0.015 * h * r) & (N[:, 1] > 0.2) & (V[:, 1] > sh[1] - 0.02 * h))
            if top.any():
                break
        L["acromion"] = int(np.nonzero(top)[0][V[top, 1].argmax()])
        up = self._in("r_uparm") & (V[:, 1] > sh[1] - 0.12 * h)
        L["deltoid"] = int(np.nonzero(up)[0][V[up, 0].argmin()])
        L["stylion"] = self._near(wr + [0, 0, 0.03 * h], self._in("r_forearm", "r_hand"))
        kn, hip = J[j("r_knee")], J[j("r_hip")]
        L["fold"] = self._near([hip[0] * 0.9, crotch[1] - 0.02 * h, -1.0 + V[torso, 2].min()], self._in("r_thigh") & (N[:, 2] < -0.3)
                               & (np.abs(V[:, 1] - crotch[1] + 0.02 * h) < 0.012 * h))
        front = self._in("r_thigh", "r_shank") & (N[:, 2] > 0.5)
        L["midpatella"] = self._near(kn + [0, 0.015 * h, 0.06 * h], front)
        L["suprapatella"] = self._near(kn + [0, 0.05 * h, 0.06 * h], front)
        a, b = J[j("neck")], J[j("head")]
        nk = (torso | self._in("head")) & (np.abs(V[:, 0]) < 0.012 * h) & (N[:, 2] > 0.2) & (V[:, 1] > a[1])
        rim = V[self.b.skin, 1].max() if not self.b.linear else np.inf
        L["thyroid"] = self._near([0, min(a[1] + 0.45 * (b[1] - a[1]), rim - 0.03 * h), a[2] + 0.06 * h], nk)
        # Navel: GNM has one. The others do not, so theirs sits at the ANSUR II mean of 60.1 % of stature
        # (61.7 % on the current woman, whose base mesh stands on tiptoe).
        f = torso & (np.abs(V[:, 0]) < 0.012 * h) & (N[:, 2] > 0.2)
        L["navel"] = self._near([0, self.floor0 + self.b.navel * self.H, 0.15 * h], f)
        # suprasternale: front midline at the ANSUR II mean of 81.7 % of stature
        L["sternum"] = self._near([0, self.floor0 + 0.817 * self.H, 0.1 * h], f)
        head = self._in("head") & self.b.skin
        ear = J[j("head")][1] + 0.62 * (V[head, 1].max() - J[j("head")][1])  # above the ears: head width without them
        hand = self._in("r_hand")
        tip = np.nonzero(hand)[0][np.linalg.norm(V[hand] - wr, axis=1).argmax()]
        L["fingertip"] = int(tip)
        d = (V[tip] - wr) / np.linalg.norm(V[tip] - wr)
        self.sets = {
            "skull": np.nonzero(head & (V[:, 1] > ear))[0],
            "foot_r": np.nonzero(self._in("r_foot") & (V[:, 1] < self.floor0 + 0.05 * h))[0],
            "bust": self._apex(sh, torso, h),
            "seat": np.nonzero(self._in("torso", "r_thigh") & self.b.skin & (V[:, 0] < -0.02 * h) & (N[:, 2] < -0.2) & (V[:, 1] > crotch[1] - 0.02 * h) & (V[:, 1] < crotch[1] + 0.18 * h))[0],
            "sole": np.nonzero(self._in("r_foot", "l_foot"))[0],
            "crown": np.nonzero(self._in("head") & self.b.skin)[0],
            "delt_r": np.nonzero(self._in("r_uparm") & (V[:, 1] > sh[1] - 0.16 * h))[0],
            "delt_l": np.nonzero(self._in("l_uparm") & (V[:, 1] > sh[1] - 0.16 * h))[0],
        }

    def _apex(self, sh, torso, h):
        """Right breast apex on the template and the skin within 25 mm of it, so that a big belly cannot take over."""
        V = self.V
        m = torso & self.b.skin & (V[:, 0] < -0.04 * h) & (V[:, 0] > -0.15 * h) & (self.N[:, 2] > 0.2)
        i = np.nonzero(m & (V[:, 1] > sh[1] - 0.16 * h) & (V[:, 1] < sh[1] - 0.06 * h))[0]
        a = i[V[i, 2].argmax()]
        self.L["bust"] = int(a)
        return np.nonzero(m & (np.linalg.norm(V - V[a], axis=1) < 0.025 * h))[0]

    def _cuts(self):
        V = self.V
        rx = V[:, 0] < 0.0
        m = {"torso": self._in("torso"), "trunk": self._in("torso", "r_thigh", "l_thigh"),
             "thigh": self._in("r_thigh") | (self._in("torso") & rx), "lower_thigh": self._in("r_thigh", "r_shank"),
             "shank": self._in("r_shank", "r_foot"), "wrist": self._in("r_forearm", "r_hand"), "arm": self._in("r_uparm", "r_forearm"),
             "neck": self._in("torso", "head") & (np.abs(V[:, 0]) < 0.14 * self.H / 1.71)}
        m["shoulder"] = self._in("torso", "r_uparm", "l_uparm")
        self.edges = {k: self.E[(v & self.b.skin)[self.E].all(1)] for k, v in m.items()}

    # ------------------------------------------------------------------ primitives: value and gradient

    def _bv(self, i):
        return self.b.Bv[i]

    def point(self, V, i):
        return V[i], (self._bv(i) if self.jac else None)

    def soft_level(self, V, ids, axis, sign, temp=0.0015):
        """Height of the most protruding point, smoothed over 1.5 mm so that it does not jump between vertices."""
        p = sign * V[ids, axis]
        w = np.exp((p - p.max()) / temp)
        w /= w.sum()
        return w @ V[ids, 1], (np.tensordot(w, self._bv(ids)[:, 1], 1) if self.jac else None)

    def extreme(self, V, ids, axis, sign):
        i = ids[(sign * V[ids, axis]).argmax()]
        return V[i, axis], (self._bv(i)[axis] if self.jac else 0)

    def cut(self, V, edges, n, h, dh):
        """Intersection points of the plane n.p = h with an edge set, and what is needed to differentiate them."""
        s = V @ n - h
        a, b = edges[:, 0], edges[:, 1]
        x = (s[a] > 0) != (s[b] > 0)
        a, b = a[x], b[x]
        if len(a) < 8:
            raise ValueError("the plane misses the body")
        t = s[a] / (s[a] - s[b])
        return V[a] + t[:, None] * (V[b] - V[a]), (a, b, t, n, dh)

    def grad(self, V, c, g, sel):
        """d(sum g_k . p_k): the plane may move (dh) and the crossing slides along its edge."""
        a, b, t, n, dh = c
        a, b, t = a[sel], b[sel], t[sel, None, None]
        d = (1 - t) * self._bv(a) + t * self._bv(b)
        e = V[b] - V[a]
        slide = (dh - np.einsum("c,vck->vk", n, d)) / (e @ n)[:, None]
        return np.einsum("vc,vck->k", g, d) + np.einsum("v,vk->k", (g * e).sum(1), slide)

    def girth(self, V, edges, n, h, dh, axis=None):
        """`axis`: a point inside a limb. Skin more than 1.4 times as far from it as usual belongs to something else (jaw, shoulder)."""
        p, c = self.cut(V, edges, n, h, dh)
        if axis is not None:
            q = p - axis - np.outer((p - axis) @ n, n)
            d = np.linalg.norm(q, axis=1)
            k = d < 1.4 * np.median(d)
            p, c = p[k], (c[0][k], c[1][k], c[2][k], n, dh)
        u = np.cross(n, [0.0, 0, 1] if abs(n[2]) < 0.9 else [1.0, 0, 0])
        u /= np.linalg.norm(u)
        q = np.stack([p @ u, p @ np.cross(n, u)], 1)
        k = ConvexHull(q).vertices
        r = p[k]
        d = np.roll(r, -1, 0) - r
        l = np.linalg.norm(d, axis=1)
        g = None
        if self.jac:
            e = d / np.maximum(l, 1e-12)[:, None]
            g = self.grad(V, c, np.roll(e, 1, 0) - e, k)
        self._last = p, c
        return l.sum(), g, p

    def span(self, V, p, c, axis, sel=None):
        """Width of a cut along an axis, and its gradient. `sel` limits it to part of the outline."""
        i = np.arange(len(p)) if sel is None else np.nonzero(sel)[0]
        hi, lo = i[p[i, axis].argmax()], i[p[i, axis].argmin()]
        if not self.jac:
            return p[hi, axis] - p[lo, axis], None
        g = np.zeros((2, 3))
        g[0, axis], g[1, axis] = 1, -1
        return p[hi, axis] - p[lo, axis], self.grad(V, c, g, np.array([hi, lo]))

    # ------------------------------------------------------------------ measurements

    def measure(self, z, keys, shaped=None, jac=None):
        b, L = self.b, self.L
        self.jac = b.linear if jac is None else jac
        V, J = b.shape(z) if shaped is None else shaped
        floor, dfl = self.extreme(V, self.sets["sole"], 1, -1)
        memo, out, G = {}, [], []

        def level(name):
            if name not in memo:
                memo[name] = {"bust": lambda: self.soft_level(V, self.sets["bust"], 2, 1), "seat": lambda: self.soft_level(V, self.sets["seat"], 2, -1),
                              "navel": lambda: (V[L["navel"], 1], self._bv(L["navel"])[1] if self.jac else None)}[name]()
            return memo[name]

        def jt(n):
            i = b.joint(n)
            return J[i], (b.Bj[i] if self.jac else None)

        def flat(edges, lv):
            key = (edges, "g", id(lv) if not isinstance(lv, str) else lv)
            if key not in memo:
                h, dh = level(lv)
                memo[key] = *self.girth(V, self.edges[edges], UP, h, dh), self._last[1]
            return memo[key]

        def best(edges, y0, y1, fr, sign):
            c = [self.girth(V, self.edges[edges], UP, y0[0] + f * (y1[0] - y0[0]), (1 - f) * y0[1] + f * y1[1] if self.jac else None) for f in fr]
            return c[int(np.argmax([sign * x[0] for x in c]))]

        def across(edges, i, a, c, shift=0.0):
            """Girth through a point, perpendicular to the line a -> c."""
            n = c[0] - a[0]
            n = n / np.linalg.norm(n)
            return self.girth(V, self.edges[edges], n, i[0] @ n + shift, n @ i[1] if self.jac else None, a[0] if edges == "neck" else None)

        for k in keys:
            g = None
            if k == "stature":
                if b.linear:
                    v, g = self.extreme(V, self.sets["crown"], 1, 1)
                    v, g = v - floor, g - dfl
                else:
                    v = b.last["height"]
            elif k in ("crotch_height", "acromial_height", "midpatella_height"):
                p, d = self.point(V, L[{"crotch_height": "crotch", "acromial_height": "acromion", "midpatella_height": "midpatella"}[k]])
                v, g = p[1] - floor, (d[1] - dfl if self.jac else None)
            elif k == "sleeve_outseam":
                p = [self.point(V, L[n]) for n in ("acromion", "deltoid", "stylion")]
                v, g = 0.0, 0.0
                for (a, da), (c, dc) in zip(p, p[1:]):
                    l = np.linalg.norm(c - a)
                    v += l
                    if self.jac:
                        g = g + (c - a) / l @ (dc - da)
            elif k == "bideltoid_breadth":
                (a, da), (c, dc) = self.extreme(V, self.sets["delt_l"], 0, 1), self.extreme(V, self.sets["delt_r"], 0, -1)
                v, g = a - c, (da - dc if self.jac else None)
            elif k == "neck_girth":
                v, g, _ = across("neck", self.point(V, L["thyroid"]), jt("neck"), jt("head"))
            elif k == "chest_girth":
                v, g, _ = flat("torso", "bust")[:3]
            elif k == "waist_girth":
                v, g, _ = flat("torso", "navel")[:3]
            elif k == "waist_girth_iliac":  # NHANES tape sits on the iliac crest: ILIAC metres above the navel
                h, dh = level("navel")
                v, g, _ = self.girth(V, self.edges["torso"], UP, h + ILIAC, dh)
            elif k in ("buttock_girth", "hip_girth"):
                v, g, _ = flat("trunk", "seat")[:3]
            elif k == "thigh_girth":
                v, g, _ = across("thigh", self.point(V, L["fold"]), jt("r_hip"), jt("r_knee"))
            elif k in ("calf_girth", "ankle_girth"):
                kn, an = jt("r_knee"), jt("r_ankle")
                y = lambda q: (q[0][1], q[1][1] if self.jac else None)
                v, g, _ = best("shank", y(kn), y(an), np.linspace(0.18, 0.45, 8), 1) if k[0] == "c" else best("shank", y(kn), y(an), np.linspace(0.70, 0.95, 8), -1)
            elif k == "wrist_girth":
                v, g, _ = across("wrist", self.point(V, L["stylion"]), jt("r_elbow"), jt("r_wrist"), -0.004)
            elif k == "arm_girth":
                s, e = jt("r_shoulder"), jt("r_elbow")
                a = self.point(V, L["acromion"])
                m = (0.5 * (a[0] + e[0]), 0.5 * (a[1] + e[1]) if self.jac else None)
                v, g, _ = across("arm", m, s, e)
            elif k == "lower_thigh_girth":
                p, d = self.point(V, L["suprapatella"])
                v, g, _ = self.girth(V, self.edges["lower_thigh"], UP, p[1], d[1] if self.jac else None)
            elif k in ("waist_breadth", "waist_depth"):
                p, c = flat("torso", "navel")[2:]
                v, g = self.span(V, p, c, 0) if k[6] == "b" else self.span(V, p, c, 2, np.abs(p[:, 0]) < 0.015)
            elif k == "chest_depth":
                v, g = self.span(V, *flat("torso", "bust")[2:], 2)
            elif k in ("hip_breadth", "buttock_depth"):
                v, g = self.span(V, *flat("trunk", "seat")[2:], 0 if k[0] == "h" else 2)
            elif k == "shoulder_girth":
                p, d = self.point(V, L["deltoid"])
                v, g, _ = self.girth(V, self.edges["shoulder"], UP, p[1], d[1] if self.jac else None)
            elif k == "biacromial_breadth":
                p, d = self.point(V, L["acromion"])
                v, g = -2 * p[0], (-2 * d[0] if self.jac else None)
            elif k in ("chest_height", "navel_height", "buttock_height"):
                h, dh = level({"c": "bust", "n": "navel", "b": "seat"}[k[0]])
                v, g = h - floor, (dh - dfl if self.jac else None)
            elif k == "sternum_height":
                p, d = self.point(V, L["sternum"])
                v, g = p[1] - floor, (d[1] - dfl if self.jac else None)
            elif k in ("hip_joint_height", "malleolus_height"):
                p, d = jt("r_hip" if k[0] == "h" else "r_ankle")
                v, g = p[1] - floor, (d[1] - dfl if self.jac else None)
            elif k in ("upper_arm_length", "forearm_length", "hand_length", "upper_leg_length", "hand_breadth"):
                pt = lambda n: self.point(V, L[n])
                (a, da), (c, dc) = {"upper_a": lambda: (pt("acromion"), jt("r_elbow")), "forearm": lambda: (jt("r_elbow"), pt("stylion")),
                                    "hand_le": lambda: (pt("stylion"), pt("fingertip")), "upper_l": lambda: (jt("r_hip"), pt("suprapatella")),
                                    "hand_br": lambda: (jt("r_index"), jt("r_pinky"))}[k[:7]]()
                v = np.linalg.norm(c - a)
                g = (c - a) / v @ (dc - da) if self.jac else None
            elif k in ("foot_length", "foot_breadth", "head_breadth", "head_length"):
                ids, ax = self.sets["foot_r" if k[0] == "f" else "skull"], 2 if k.endswith("length") else 0
                (a, da), (c, dc) = self.extreme(V, ids, ax, 1), self.extreme(V, ids, ax, -1)
                v, g = a - c, (da - dc if self.jac else None)
            elif k in ("biceps_girth", "forearm_girth"):
                (a, da), (c, dc) = (jt("r_shoulder"), jt("r_elbow")) if k[0] == "b" else (jt("r_elbow"), jt("r_wrist"))
                o = [across("arm", (a + f * (c - a), (1 - f) * da + f * dc if self.jac else None), (a, da), (c, dc))
                     for f in ((0.5, 0.6, 0.7) if k[0] == "b" else (0.12, 0.2, 0.3))]
                v, g, _ = max(o, key=lambda x: x[0])
            elif k == "bulk":  # side of the cube that holds the body: weight at 1.00 kg/l, in metres
                q = self.volume(V) / 1000
                v = np.cbrt(q)
                if self.jac:
                    F = self.F
                    d = np.zeros_like(V)
                    for i in range(3):
                        n = np.cross(V[F[:, (i + 1) % 3]], V[F[:, (i + 2) % 3]]) / 6
                        for x in range(3):
                            d[:, x] += np.bincount(F[:, i], n[:, x], len(V))
                    g = d.astype(np.float32).ravel() @ b.Bv.reshape(-1, b.K) / (3 * v * v)
            else:
                raise KeyError(k)
            out.append(v)
            G.append(g)
        return np.array(out), (np.array(G) if self.jac and all(x is not None for x in G) else None)

    def volume(self, V):
        """Litres. Open edges (the current body's neck) are capped, and its separate head is added by size."""
        F = self.F
        o = V[F].mean((0, 1)) * 0
        if not self.b.linear:
            o = V[self._rim()].mean(0)  # fan every open edge to the rim's centre: the caps have zero volume from there
        a, b, c = V[F[:, 0]] - o, V[F[:, 1]] - o, V[F[:, 2]] - o
        v = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6000 * 1e6
        return v if self.b.linear else v + self._head_volume()

    def _rim(self):
        if not hasattr(self, "_r"):
            e = np.sort(np.concatenate([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]]), 1)
            u, n = np.unique(e, axis=0, return_counts=True)
            i = np.unique(u[n == 1])
            self._r = i[self.V[i, 1] > self.V[:, 1].max() - 0.12]
        return self._r

    def _head_volume(self):
        # Head mesh of the exported sample, scaled by head height: 4.6 l at 0.235 m (checked against the export).
        h = (0.222 if self.b.fem else 0.235) * (self.b.last["height"] / (1.65 if self.b.fem else 1.78)) ** 0.3
        return 4.6 * (h / 0.235) ** 3


ILIAC = 0.010  # ANSUR II: iliocristale height minus navel height, mean of 5 mm (men) and 16 mm (women)
