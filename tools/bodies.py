"""The three bodies of the Phase 0 bake-off behind one interface.

    body.shape(z)            -> vertices, joints          standing in the body's measuring pose, metres, +y up, +z front
    body.basis               -> (Bv, Bj) or None          exact derivative when shape() is linear in z
    body.F, body.region      triangles, region id per vertex (REGIONS)
    body.lo, body.hi         allowed range of each parameter

GNM Body and MHR are linear in their shape parameters for any fixed pose, so both are reduced once to
`template + basis @ z`. z is in standard deviations, except MHR's bone lengths, which use the limits in its rig file.
The forward passes follow gnm/shape/gnm_xnp.py (GNM, Apache 2.0) and mhr/_torch_rig.py (MHR, Apache 2.0).
"""

import base64
import json
from functools import cached_property

import numpy as np
from scipy import sparse

from raster import WORK

REGIONS = ["torso", "head", "r_uparm", "r_forearm", "r_hand", "l_uparm", "l_forearm", "l_hand",
           "r_thigh", "r_shank", "r_foot", "l_thigh", "l_shank", "l_foot"]
R = {n: i for i, n in enumerate(REGIONS)}


def rotvec(r):
    r = np.asarray(r, float)
    a = np.linalg.norm(r, axis=-1)[..., None, None]
    k = r / np.maximum(a[..., 0], 1e-12)
    z = np.zeros_like(k[..., 0])
    K = np.stack([z, -k[..., 2], k[..., 1], k[..., 2], z, -k[..., 0], -k[..., 1], k[..., 0], z], -1).reshape(*r.shape[:-1], 3, 3)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def between(a, b):
    """Rotation vector that turns direction a into direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    c = np.cross(a, b)
    s = np.linalg.norm(c)
    return c / s * np.arctan2(s, a @ b) if s > 1e-9 else np.zeros(3)


class Linear:
    """Shared by GNM and MHR: V = T + B z."""

    linear = True

    def shape(self, z):
        z = np.asarray(z, np.float32)
        return (self.T + (self.Bv.reshape(-1, len(z)) @ z).reshape(-1, 3)).astype(float), \
               (self.Tj + self.Bj @ z).astype(float)


# ---------------------------------------------------------------------------------------------- GNM


class GNM(Linear):
    name = "GNM Body v4"
    navel = 0.589

    def __init__(self, pose=None):
        d = np.load(WORK / "gnm/gnm_body.npz", allow_pickle=False)
        self.jn = [str(x) for x in d["joint_names"]]
        self.jid = {n: i for i, n in enumerate(self.jn)}
        self.parent = d["joint_parent_indices"]
        self.V0 = d["template_vertex_positions"].astype(np.float32)
        self.J0 = d["template_joint_positions"].astype(np.float32)
        self.axes = d["bone_aligned_template_joint_orientations"][:, :, 2].astype(float)
        self.F = d["triangles"].astype(np.int64)
        self.W = d["deformation_rig/skinning_weights"].astype(np.float32)
        self.ctrl = d["deformation_rig/control_joint_indices"]
        self.driver = d["deformation_rig/twist_driver_indices"]
        self.frac = d["deformation_rig/twist_fractions"]
        groups = {str(n): i for i, n in enumerate(d["vertex_group_names"])}
        self.skin = d["vertex_groups"][groups["skin"]] > 0.5
        self.mirror = d["mirror_indices"]
        n_skel = 61
        ident = d["vertex_identity_basis"][: n_skel + 100].astype(np.float32)
        jident = d["joint_identity_basis"][: n_skel + 100].astype(np.float32)
        pca = d["skeletal_pca_mapping"].astype(np.float32)  # rows: components, so bones = z @ pca
        self.Bv0 = np.concatenate([np.tensordot(pca, ident[:n_skel], 1), ident[n_skel:]])
        self.Bj0 = np.concatenate([np.tensordot(pca, jident[:n_skel], 1), jident[n_skel:]])
        self.K = len(self.Bv0)
        self.names = [f"skel{i}" for i in range(n_skel)] + [f"body{i}" for i in range(100)]
        self.lo, self.hi = np.full(self.K, -3.0), np.full(self.K, 3.0)
        self.region = self._regions()
        self.set_pose(self.standing() if pose is None else pose)

    def _regions(self):
        # strongest control joint per vertex, helpers folded into the joint that they follow
        W = np.zeros((len(self.jn), self.W.shape[1]), np.float32)
        np.add.at(W, self.ctrl, self.W)
        j = W.argmax(0)
        lut = np.zeros(len(self.jn), int)
        for i, n in enumerate(self.jn):
            s = "r_" if n.startswith("right") else "l_"
            lut[i] = (R["head"] if n in ("head", "left_eye", "right_eye") else
                      R[s + "hand"] if "hand" in n else R[s + "forearm"] if n.endswith("elbow") else
                      R[s + "uparm"] if n.endswith("_arm") else R[s + "thigh"] if n.endswith("_leg") else
                      R[s + "shank"] if n.endswith("knee") else R[s + "foot"] if n.endswith(("foot", "toe_base")) else R["torso"])
        return lut[j]

    def standing(self, arm=9.0, foot=0.075):
        """Arms by the sides and heels nearly together, soles flat: the ANSUR standing position."""
        J, w = self.J0.astype(float), {}
        a = np.radians(arm)
        for s, sx in (("right", -1), ("left", 1)):
            sh, el, ha = (J[self.jid[f"{s}_{k}"]] for k in ("arm", "elbow", "hand"))
            down = np.array([sx * np.sin(a), -np.cos(a), 0.0])
            r1 = between(el - sh, down)
            w[f"{s}_arm"] = r1
            w[f"{s}_elbow"] = between(ha - el, rotvec(r1).T @ np.array([sx * np.sin(a), -np.cos(a), 0.05]))
            hip, an = J[self.jid[f"{s}_leg"]], J[self.jid[f"{s}_foot"]]
            leg = an - hip
            to = np.array([sx * foot - hip[0], 0, leg[2]])
            to[1] = -np.sqrt(leg @ leg - to[0] ** 2 - to[2] ** 2)
            r2 = between(leg, to)
            w[f"{s}_leg"], w[f"{s}_foot"] = r2, -r2
        return w

    def transforms(self, pose):
        """World rotations of the 88 deformation joints for world-aligned local rotations {joint: rotvec}."""
        rot = np.zeros((len(self.jn), 3))
        for k, v in pose.items():
            rot[self.jid[k]] = v
        L = rotvec(rot)
        G = np.empty_like(L)
        for i, p in enumerate(self.parent):
            G[i] = L[i] if p < 0 else G[p] @ L[i]
        D = G[self.ctrl].copy()
        for d in np.nonzero(self.driver >= 0)[0]:
            c, k = self.ctrl[d], self.driver[d]
            r, ax = rot[k], self.axes[c]
            h = np.linalg.norm(r) / 2
            im = 0.5 * np.sinc(h / np.pi)
            tw = 2 * np.arctan2(im * (r @ ax), np.cos(h))
            D[d] = D[d] @ rotvec(ax * tw * (self.frac[d] - (k == c)))
        return G, D

    def posed(self, V, J, G, D):
        """Skinning, homogeneous-linear in (V, J): works on the template and on every basis vector."""
        P = np.empty_like(J)
        for i, p in enumerate(self.parent):
            P[i] = J[i] if p < 0 else P[p] + G[p] @ (J[i] - J[p])
        # sum_d w_d (D_d (v - J_c) + P_c) = (sum w_d D_d) v + sum w_d (P_c - D_d J_c)
        t = P[self.ctrl] - np.einsum("dij,dj->di", D, J[self.ctrl])
        return np.einsum("vij,vj->vi", self._M, V) + self.W.T @ t.astype(np.float32), P

    def set_pose(self, pose):
        G, D = self.transforms(pose)
        self._M = np.tensordot(self.W.T, D.astype(np.float32), 1)
        self.T, self.Tj = self.posed(self.V0, self.J0, G, D)
        self.Bv = np.empty((len(self.V0), 3, self.K), np.float32)
        self.Bj = np.empty((len(self.J0), 3, self.K), np.float32)
        for k in range(self.K):
            self.Bv[:, :, k], self.Bj[:, :, k] = self.posed(self.Bv0[k], self.Bj0[k], G, D)
        self.T = self.T.astype(np.float32)

    def joint(self, n):
        return self.jid[{"r_shoulder": "right_arm", "r_elbow": "right_elbow", "r_wrist": "right_hand", "r_hip": "right_leg",
                         "r_knee": "right_knee", "r_ankle": "right_foot", "neck": "neck", "head": "head",
                         "l_shoulder": "left_arm", "l_hip": "left_leg", "r_index": "right_hand_index_1", "r_pinky": "right_hand_pinky_1"}[n]]


class SymmetricGNM(GNM):
    """GNM whose every shape is left-right symmetric. The left-right differences stay available in `skew`."""

    def set_pose(self, pose):
        super().set_pose(pose)
        flip = np.array([-1, 1, 1], np.float32)
        swap = [self.jid[n.replace("left", "#").replace("right", "left").replace("#", "right")] for n in self.jn]
        self.T = (self.T + self.T[self.mirror] * flip) / 2
        self.Tj = (self.Tj + self.Tj[swap] * flip) / 2
        self.Bj = (self.Bj + self.Bj[swap] * flip[:, None]) / 2
        for k in range(self.K):  # one mode at a time: a second full basis would not fit in a busy machine's memory
            self.Bv[:, :, k] = (self.Bv[:, :, k] + self.Bv[self.mirror, :, k] * flip) / 2


# ---------------------------------------------------------------------------------------------- MHR


def qmul(a, b):
    x1, y1, z1, w1 = np.moveaxis(a, -1, 0)
    x2, y2, z2, w2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2], -1)


def qrot(q, v):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    c = np.cross(q[..., :3], v)
    return v + 2 * (q[..., 3:] * c + np.cross(q[..., :3], c))


def euler_q(e):
    (r, p, y) = np.moveaxis(np.asarray(e, float) * 0.5, -1, 0)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.stack([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy], -1)


class MHR(Linear):
    name = "MHR (LoD 1)"
    navel = 0.601
    SCALES = ["scale_spine_length", "scale_neck_length", "scale_shoulder_width", "scale_uparms", "scale_lowarms",
              "scale_hip_width", "scale_uplegs", "scale_lowlegs", "scale_foot_length"]

    def __init__(self, pose=None, correctives=True):
        r, l = np.load(WORK / "mhr/rig.npz"), np.load(WORK / "mhr/lod1_small.npz")
        self.r = {k: r[k] for k in r.files if k != "posedirs_sparse_mask"}
        self.jn = [str(x) for x in r["joint_names"]]
        self.jid = {n: i for i, n in enumerate(self.jn)}
        self.pid = {str(n): i for i, n in enumerate(r["parameter_names"])}
        self.V0 = l["base_shape"].astype(np.float64)
        self.S = l["shape_vectors"][:45].astype(np.float64)
        self.F = l["faces"].astype(np.int64)
        self.si, self.sw = l["skin_indices"].astype(int), l["skin_weights"].astype(np.float64)
        self.skin = np.ones(len(self.V0), bool)
        self.names = [f"shape{i}" for i in range(45)] + self.SCALES
        lim = {int(i): (a, b) for i, a, b in zip(r["limit_parameter_index"], r["limit_min"], r["limit_max"])}
        b = np.array([lim[self.pid[s]] for s in self.SCALES], float)
        self.unit = b[:, 1] / 3  # one unit of z = a third of the rig's limit, so +-3 is exactly the limit
        self.K = 45 + len(self.SCALES)
        self.lo, self.hi = np.full(self.K, -3.0), np.full(self.K, 3.0)
        self.C = sparse.load_npz(WORK / "mhr/correctives_sparse.npz") if correctives else None  # 98 % zeros: see prepare.py
        self.region = self._regions()
        self.set_pose(self.standing() if pose is None else pose)

    def _regions(self):
        W = np.zeros((len(self.V0), len(self.jn)))
        np.add.at(W, (np.arange(len(self.V0))[:, None], self.si), self.sw)
        lut = np.zeros(len(self.jn), int)
        for i, n in enumerate(self.jn):
            s = n[:2]
            lut[i] = (R["head"] if n in ("c_head", "c_jaw", "c_teeth", "c_jaw_null", "c_head_null") or "tongue" in n or "eye" in n else
                      R[s + "hand"] if any(k in n for k in ("wrist", "thumb", "index", "middle", "ring", "pinky")) and "twist" not in n else
                      R[s + "forearm"] if "lowarm" in n or "wrist_twist" in n else R[s + "uparm"] if "uparm" in n else
                      R[s + "thigh"] if "upleg" in n else R[s + "shank"] if "lowleg" in n else
                      R[s + "foot"] if any(k in n for k in ("foot", "talo", "subtalar", "transverse", "ball")) else R["torso"])
        G = np.zeros((len(self.V0), len(REGIONS)))
        for j, g in enumerate(lut):
            G[:, g] += W[:, j]
        return G.argmax(1)

    def state(self, params):
        """Global translation, quaternion and scale of each joint. params: {name: value}, in the rig's units."""
        x = np.zeros(self.r["parameter_transform"].shape[1])
        for k, v in params.items():
            x[self.pid[k]] = v
        jp = (self.r["parameter_transform"] @ x).reshape(-1, 7)
        t = jp[:, :3] + self.r["joint_offsets"]
        q = qmul(self.r["joint_prerotations"].astype(float), euler_q(jp[:, 3:6]))
        s = np.exp2(jp[:, 6:])
        T, Q, S = t.astype(float).copy(), q.copy(), s.astype(float).copy()
        for i, p in enumerate(self.r["joint_parents"]):
            if p >= 0:
                T[i] = T[p] + S[p] * qrot(Q[p], t[i])
                Q[i] = qmul(Q[p], q[i])
                S[i] = S[p] * s[i]
        return T, Q, S, jp

    def correct(self, jp):
        """MHR's scan-trained pose correctives (0 at rest), in the unposed frame. They depend on the pose alone."""
        e = jp[2:, 3:6]
        key = np.round(e, 9).tobytes()
        if getattr(self, "_corr", (None,))[0] == key:
            return self._corr[1]
        cx, cy, cz, sx, sy, sz = *np.cos(e).T, *np.sin(e).T
        M6 = np.stack([cy * cz, cy * sz, -sy, -cx * sz + sx * sy * cz, cx * cz + sx * sy * sz, sx * cy], -1)
        M6[:, 0] -= 1
        M6[:, 4] -= 1
        i, w = self.r["0.sparse_indices"], self.r["0.sparse_weight"]
        act = np.maximum(np.bincount(i[0], w * M6.reshape(-1)[i[1]], 3000), 0)
        self._corr = key, (self.C.T @ act).reshape(-1, 3).astype(float)
        return self._corr[1]

    def skinned(self, V, params):
        T, Q, S, jp = self.state(params)
        ib = self.r["inverse_bind_pose"].astype(float)
        t, q, s = T + S * qrot(Q, ib[:, :3]), qmul(Q, ib[:, 3:7]), S * ib[:, 7:]
        if self.C is not None:
            V = V + self.correct(jp)
        out = np.zeros_like(V)
        for k in range(self.si.shape[1]):
            j = self.si[:, k]
            out += self.sw[:, k:k + 1] * (t[j] + qrot(q[j], s[j] * V))
        return out, T

    def full(self, z, pose):
        """Exact forward pass (no linearisation), in metres."""
        z = np.asarray(z, float)
        p = dict(pose)
        for s, u, v in zip(self.SCALES, self.unit, z[45:]):
            p[s] = u * v
        V, J = self.skinned(self.V0 + np.tensordot(z[:45], self.S, 1), p)
        return V / 100, J / 100

    def standing(self, arm=9.0, foot=0.075):
        """Solve the few pose angles that bring the limbs to the same place as in GNM.standing()."""
        from scipy.optimize import least_squares
        a = np.radians(arm)

        def params(x):
            p = {}
            for s in "rl":
                for n, v in zip(("uparm_ry", "uparm_rz", "elbow_bend", "upleg_ry", "upleg_rz", "foot_bend", "foot_lean1"), x):
                    p[f"{s}_{n}"] = v
            return p

        def dirs(p):
            T, Q, _, _ = self.state(p)
            g = lambda n: T[self.jid[n]]
            u = lambda v: v / np.linalg.norm(v)
            foot_dir = u(g("r_ball") - g("r_foot"))
            return (u(g("r_lowarm") - g("r_uparm")), u(g("r_wrist") - g("r_lowarm")), g("r_foot"), foot_dir, Q[self.jid["r_foot"]])

        rest = dirs({})
        want_arm, want_fore = np.array([-np.sin(a), -np.cos(a), 0]), np.array([-np.sin(a), -np.cos(a), 0.05])

        def err(x):
            d = dirs(params(x))
            return np.concatenate([d[0] - want_arm, d[1] - want_fore / np.linalg.norm(want_fore),
                                   [(d[2][0] / 100 + foot) * 4, (d[2][2] - rest[2][2]) / 25], (d[3] - rest[3])[1:] * 1.0,
                                   0.02 * np.asarray(x)])

        best = min((least_squares(err, x0) for x0 in (np.zeros(7), np.array([0, 0.8, 0, 0, 0, 0, 0]), np.array([0, -0.8, 0, 0, 0, 0, 0]),
                                                      np.array([0.8, 0, 0, 0, 0, 0, 0]), np.array([-0.8, 0, 0, 0, 0, 0, 0]))), key=lambda r: r.cost)
        self.pose_residual = float(np.abs(best.fun[:-7]).max())
        return params(best.x)

    def set_pose(self, pose):
        self.pose = pose
        T, Tj = self.full(np.zeros(self.K), pose)
        self.T, self.Tj = T.astype(np.float32), Tj.astype(np.float32)
        self.Bv = np.empty((len(T), 3, self.K), np.float32)
        self.Bj = np.empty((len(Tj), 3, self.K), np.float32)
        for k in range(self.K):
            V, J = self.full(np.eye(self.K)[k], pose)
            self.Bv[:, :, k], self.Bj[:, :, k] = V - T, J - Tj

    def joint(self, n):
        return self.jid[{"r_shoulder": "r_uparm", "r_elbow": "r_lowarm", "r_wrist": "r_wrist", "r_hip": "r_upleg", "r_knee": "r_lowleg",
                         "r_ankle": "r_foot", "neck": "c_neck", "head": "c_head", "l_shoulder": "l_uparm", "l_hip": "l_upleg"}[n]]


# ---------------------------------------------------------------------------------------------- current generator


BIP = {"r_shoulder": 11, "r_elbow": 12, "r_wrist": 13, "r_hip": 18, "r_knee": 19, "r_ankle": 20, "neck": 4, "head": 5,
       "l_shoulder": 7, "l_hip": 14}
BIP_PARENT = [-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20]
BIP_REGION = ["torso"] * 5 + ["head", "torso", "l_uparm", "l_forearm", "l_hand", "torso", "r_uparm", "r_forearm", "r_hand",
              "l_thigh", "l_shank", "l_foot", "l_foot", "r_thigh", "r_shank", "r_foot", "r_foot"]


class Current:
    """experiments/character-generator/body.js as exported by export_current.mjs. Not linear in its parameters."""

    linear = False
    AXES = ["stature", "mass", "strength", "frame", "leg", "reach", "hand", "age", "glutes"]

    def __init__(self, sex, posed=True):
        self.sex, self.fem, self.name = sex, sex == "female", "Current generator"
        self.navel = 0.617 if self.fem else 0.601
        blob = json.loads((WORK / f"current/{sex}.json").read_text())
        m = blob["meta"]
        kinds = {"Float32Array": np.float32, "Uint32Array": np.uint32}
        arr = {k: np.frombuffer(base64.b64decode(b), kinds[t]) for k, (t, b) in blob["arrays"].items()}
        self.meta, self.arr = m, arr
        self.V0 = arr["positions"].reshape(-1, 3).astype(float)
        self.F = arr["indices"].reshape(-1, 3).astype(np.int64)
        self.si, self.sw = arr["skinIndex"].reshape(-1, 4).astype(int), arr["skinWeight"].reshape(-1, 4).astype(float)
        self.M = arr["masks"].reshape(len(m["names"]), -1).astype(float)
        self.J0 = np.array(m["joints"], float)
        self.skin = np.ones(len(self.V0), bool)
        self.K = len(self.AXES)
        self.lo, self.hi = np.full(self.K, -3.0), np.full(self.K, 3.0)
        G = np.zeros((len(self.V0), len(REGIONS)))
        for k in range(4):
            np.add.at(G, (np.arange(len(self.V0)), np.array([R[r] for r in BIP_REGION])[self.si[:, k]]), self.sw[:, k])
        self.region = G.argmax(1)
        self.W = np.zeros((len(self.V0), 22))
        np.add.at(self.W, (np.arange(len(self.V0))[:, None], self.si), self.sw)
        self.frames = self._frames()
        self.pose = self.standing() if posed else None

    def _frames(self):
        J = self.J0
        out = np.empty((22, 3, 3))
        for i in range(22):
            kids = [k for k, p in enumerate(BIP_PARENT) if p == i]
            d = np.array([0, 1.0, 0]) if i == 5 else J[kids[0]] - J[i] if kids else J[i] - J[BIP_PARENT[i]]
            d = d / (np.linalg.norm(d) or 1)
            ref = np.array([0, 1.0, 0]) if abs(d[0]) > 0.8 else np.array([1.0, 0, 0])
            ex = ref - ref @ d * d
            ex /= np.linalg.norm(ex)
            out[i] = np.stack([ex, d, np.cross(d, ex)])
        return out

    def params(self, z):
        """population.js decodeBody() for an adult, outside its Japan branch; age spans 18-90 instead of a percentile."""
        stature, mass, strength, frame, leg, reach, hand, agez, glutes = z
        age = np.clip(45 + 15 * agez, 18, 90)
        senior = age > 60
        h = (1.635 if self.fem else 1.765) + (0.064 if self.fem else 0.071) * stature - max(0, age - 52) * 0.00165
        h = np.clip(h, 1.4 if senior else 1.45 if self.fem else 1.55, 1.95 if senior else 1.9 if self.fem else 2.05)
        mu = np.tanh(0.37 * strength + 0.1 * frame - (0.32 if senior else 0.06 if self.fem else -0.1))
        bmi = np.clip(14 + 12.6 * np.exp(0.37 * mass + 0.05 * frame) + 0.06 * (min(age, 60) - 38) + 1.4 * mu, 16, 49)
        fat = (0.4 if senior else 0.35) * np.tanh((bmi - 25 - 1.4 * mu) / 6) - (0 if senior else 0.05)
        return dict(height=h, muscle=mu, fat=fat, frame=np.tanh(0.5 * frame), leg=np.tanh(0.45 * leg + 0.14 * stature),
                    reach=np.tanh(0.5 * reach + 0.12 * leg), hand=np.tanh(0.48 * hand + 0.19 * frame), age=age,
                    glutes=np.clip(glutes / 3, 0, 1), senior=senior)

    def amounts(self, p):
        fem, f, m, sn = self.fem, p["fat"], p["muscle"], p.get("senior", False)
        fp, fn = max(0, f), min(0, f) * 0.4
        mp, mn = max(0, m) * (0.65 if fem else 1), min(0, m) * 0.5
        fv = lambda a, b: a * fp + b * fn
        a = dict(belly=fv(0.075 if fem else 0.115, 0.03) + 0.018 * sn, waist=fv(0.03 if fem else 0.035, 0.02),
                 hips=fv(0.04 if fem else 0.018, 0.015),
                 butt=fv(0.04 if fem else 0.02, 0.015) - 0.008 * sn + (0.045 if fem else 0.028) * p.get("glutes", 0),
                 thighFat=fv(0.038 if fem else 0.024, 0.02), armFat=fv(0.022 if fem else 0.016, 0.012),
                 breast=fv(0.04 if fem else 0.028, 0.015), backFat=fv(0.014, 0.008), calfFat=fv(0.01, 0.006),
                 pec=0.02 * mp + 0.01 * mn, abs=0.004 * mp, lat=0.016 * mp + 0.006 * mn, trap=0.024 * mp + 0.008 * mn,
                 deltoid=0.016 * mp + 0.008 * mn, bicep=0.016 * mp + 0.006 * mn, tricep=0.012 * mp + 0.005 * mn,
                 forearm=0.008 * mp + 0.003 * mn, quad=0.017 * mp + 0.008 * mn, ham=0.011 * mp + 0.005 * mn, calf=0.012 * mp + 0.005 * mn)
        return np.array([a[n] for n in self.meta["names"]])

    def rest(self, p):
        fem, f, m, sn = self.fem, p["fat"], p["muscle"], p.get("senior", False)
        fg = f if f > 0 else 0.6 * f
        limb, tx, tz = 1 + 0.1 * fg + 0.05 * m, 1 + 0.11 * fg + 0.025 * m, 1 + 0.13 * fg + 0.02 * m
        s = np.ones((22, 3))
        s[0] = tx + (0.03 * fg if fem else 0), 1, tz
        s[1] = s[2] = tx, 1 - 0.03 * sn, tz
        s[3] = tx + 0.04 * m * (0.4 if fem else 1), 1 - 0.02 * sn, tz
        s[4] = 1 + 0.08 * fg + 0.1 * m, 1, 1 + 0.08 * fg + 0.08 * m
        s[[6, 10], 1] = 1 + 0.075 * p["frame"] + 0.07 * m - 0.03 * sn
        s[[7, 8, 11, 12]] = limb, 1 + 0.055 * p["reach"], limb
        hd = 0.055 * p["hand"]
        s[[9, 13]] = 1 + hd + 0.03 * m, 1 + hd, 1 + hd + 0.03 * m
        s[[14, 15, 18, 19]] = limb + (0.02 * fg if fem else 0), 1 + 0.065 * p["leg"], limb
        A = np.einsum("bk,bkr,bkc->brc", s, self.frames, self.frames)
        J, J2 = self.J0, self.J0.copy()
        for i, q in enumerate(BIP_PARENT):
            if q >= 0:
                J2[i] = J2[q] + A[q] @ (J[i] - J[q])
        t = J2 - np.einsum("brc,bc->br", A, J)

        blend = lambda A, t: self.blend(self.V0, A, t)

        V = blend(A, t)
        floor = V[:, 1].min()
        L_top, L_H = self.meta["top"], self.meta["H"]
        Hf = (0.222 if fem else 0.235) * (p["height"] / (1.65 if fem else 1.78)) ** 0.3
        sc = (p["height"] - Hf * (L_top - J[5][1]) / L_H) / (J2[5][1] - floor)
        A[5] = np.eye(3) * Hf / (sc * L_H)
        t[5] = J2[5] - A[5] @ J[5]
        V = blend(A, t)
        from raster import normals
        V = V + normals(V, self.F) * (self.amounts(p) @ self.M)[:, None]
        if sn and fem:
            V[:, 1] -= 0.016 * self.arr["masks"].reshape(len(self.meta["names"]), -1)[self.meta["names"].index("breast")]
        V, J2 = V * sc, J2 * sc
        V[:, 1] -= floor * sc
        J2[:, 1] -= floor * sc
        return V, J2

    def standing(self, arm=9.0):
        a = np.radians(arm)
        J, w = self.J0, {}
        for s, sx in (("l", 1), ("r", -1)):
            sh, el, ha = ((7, 8, 9) if s == "l" else (11, 12, 13))
            r1 = between(J[el] - J[sh], np.array([sx * np.sin(a), -np.cos(a), 0]))
            w[sh] = r1
            w[el] = between(J[ha] - J[el], rotvec(r1).T @ np.array([sx * np.sin(a), -np.cos(a), 0.05]))
            hip, an = (14, 16) if s == "l" else (18, 20)
            leg = J[an] - J[hip]
            to = np.array([sx * 0.075 - J[hip][0], 0, leg[2]])
            to[1] = -np.sqrt(leg @ leg - to[0] ** 2 - to[2] ** 2)
            r2 = between(leg, to)
            w[hip], w[an] = r2, -r2
        return w

    def skinned(self, V, J, pose):
        rot = np.zeros((22, 3))
        for k, v in pose.items():
            rot[k] = v
        L = rotvec(rot)
        G, P = np.empty((22, 3, 3)), np.empty((22, 3))
        for i, q in enumerate(BIP_PARENT):
            G[i] = L[i] if q < 0 else G[q] @ L[i]
            P[i] = J[i] if q < 0 else P[q] + G[q] @ (J[i] - J[q])
        return self.blend(V, G, P - np.einsum("brc,bc->br", G, J)), P

    def blend(self, V, A, t):
        M = (self.W @ A.reshape(22, 9)).reshape(-1, 3, 3)
        return np.stack([(M[:, r] * V).sum(1) for r in range(3)], 1) + self.W @ t

    def shape(self, z):
        p = self.params(z)
        V, J = self.rest(p)
        self.last = p
        return self.skinned(V, J, self.pose) if self.pose else (V, J)

    def joint(self, n):
        return BIP[n]
