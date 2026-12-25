# From solved poses to correctives: python3 learn.py try | fit
#   try: error on people left out.   fit: writes out/correctives.json, .bin from all of them
# For every point of the skin the shift that the solver adds to plain skinning is taken back to the body at rest and explained by
#   (functions of the angles of the joints near it) x (1, sex, build, age). Left and right share one half.
import sys, json, glob, os, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); L = HERE + '/out/learn/'
rig = json.load(open(L + 'rig.json')); names = rig['names']; I = {n: i for i, n in enumerate(names)}; J = {n: i for i, n in enumerate(rig['jointNames'])}
W = np.array(rig['skinWeight'], np.float32).reshape(-1, 4); K = np.array(rig['skinIndex']).reshape(-1, 4); use = np.array(rig['use']); nv = rig['vertices']; nb = len(names)

def load(n):
    j = json.load(open(f'{L}{n}.json')); raw = open(f'{L}{n}.bin', 'rb').read(); a = nv * 12; b = a + 24 * nb * 48
    return j, np.frombuffer(raw[:a], np.float32).reshape(nv, 3), np.frombuffer(raw[a:b], np.float32).reshape(24, nb, 3, 4), np.frombuffer(raw[b:], np.int16).reshape(24, len(use), 3) * np.float32(2e-5)

# ---- what the joints do
hat = lambda x, k: np.stack([np.interp(x, k, np.eye(len(k))[i]) for i in range(len(k))], -1)
def turn_about(R, axis):  # twist of a rotation about an axis, as sine and cosine
    w = 0.5 * np.sqrt(np.maximum(0, 1 + np.trace(R, axis1=-2, axis2=-1))); v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1) / (4 * np.maximum(w, 1e-4))[..., None]
    t = v @ axis; l = np.hypot(w, t) + 1e-9; c, s = w / l, t / l; return 2 * s * c, c * c - s * s
CENTRES = np.array([[np.sin(u) * np.cos(p), -np.cos(u), np.sin(u) * np.sin(p)] for u, p in [(0.35, 0.4), (0.8, -0.5), (0.9, 0.5), (1.0, 1.5), (1.55, -0.3), (1.55, 0.45), (1.6, 1.15), (1.65, 1.8), (2.2, 0.0), (2.2, 0.8), (2.25, 1.6), (2.9, 0.6)]])
def joint_features(M, joints, side):
    """M: poses x bones x 3 x 4. The right side is seen in the mirror. Returns named blocks; all are zero at rest."""
    R = M[..., :3].astype(np.float64); F = np.array([-1.0, 1, 1]); s = 'L' if side == 0 else 'R'; o = 'R' if side == 0 else 'L'; w = ['left', 'right'][side]; q = ['left', 'right'][1 - side]
    if side: R = R * F[:, None] * F[None, :]
    rel = lambda a, b: np.swapaxes(R[:, I[a]], 1, 2) @ R[:, I[b]]
    at = lambda n: np.array(joints[J[n]]) * (F if side else 1); d = lambda a, b: (at(b) - at(a)) / np.linalg.norm(at(b) - at(a)); out = {}
    arm, fore = d(f'{w}_arm', f'{w}_elbow'), d(f'{w}_elbow', f'{w}_hand')
    E = rel(f'Bip01_{s}_UpperArm', f'Bip01_{s}_Forearm'); flex = np.degrees(np.arccos(np.clip((E @ fore) @ arm, -1, 1))); rest = np.degrees(np.arccos(np.clip(fore @ arm, -1, 1)))
    h = hat(flex, [0, 25, 55, 85, 115, 145]) - hat(np.array([rest]), [0, 25, 55, 85, 115, 145]); sn, cs = turn_about(E, fore); out['elbow'] = np.concatenate([h[:, [0, 2, 3, 4, 5]], np.stack([sn, 1 - cs, sn * flex / 90, (1 - cs) * flex / 90], -1)], -1)
    def shoulder(s, w):
        A = rel('Bip01_Spine2', f'Bip01_{s}_UpperArm'); m = F if s != ('L' if side == 0 else 'R') else 1; A = A * np.multiply.outer(m, m) if s == o else A
        a = d(f'{w}_arm', f'{w}_elbow') * m; dirn = A @ a; g = np.exp(-(1 - dirn @ CENTRES.T) / (1 - np.cos(0.62))) - np.exp(-(1 - a @ CENTRES.T) / (1 - np.cos(0.62))); sn, cs = turn_about(A, a)
        C = rel('Bip01_Spine2', f'Bip01_{s}_Clavicle'); C = C * np.multiply.outer(m, m) if s == o else C; c = C @ np.array([1.0, 0, 0]); U = np.swapaxes(C, 1, 2) @ A; nine = lambda R: (R - np.eye(3)).reshape(-1, 9); return np.concatenate([g, np.stack([sn, 1 - cs, sn * dirn[:, 1], c[:, 1], c[:, 2], c[:, 1] ** 2], -1), nine(A), nine(U)], -1)
    out['shoulder'] = shoulder(s, w); far = shoulder(o, q); out['far shoulder'] = np.stack([far[:, 4:8].sum(1), far[:, 8:12].sum(1), far[:, 3] + far[:, 7], far[:, 15], far[:, 16]], -1)
    def hip(s):
        H = rel('Bip01_Pelvis', f'Bip01_{s}_Thigh'); m = F if s == o else np.ones(3); H = H * np.multiply.outer(m, m); t = H @ np.array([0, -1.0, 0]); f = np.degrees(np.arctan2(t[:, 2], -t[:, 1])); f = np.where(f < -90, f + 360, f); ab = np.degrees(np.arcsin(np.clip(t[:, 0], -1, 1))); sn, cs = turn_about(H, np.array([0, 1.0, 0]))
        k = hat(f, [-25, 0, 40, 75, 100, 125]); u = np.maximum(0, ab) / 45; n = np.maximum(0, -ab) / 45; up = np.clip(f, 0, 125) / 90
        return np.concatenate([k[:, [0, 2, 3, 4, 5]], np.stack([u, n, u * u, u * up, n * up, sn, 1 - cs, sn * up], -1), (H - np.eye(3)).reshape(-1, 9)], -1)
    out['hip'] = hip(s); far = hip(o); out['far hip'] = np.concatenate([far[:, :7], far[:, 8:10]], -1)
    C = rel(f'Bip01_{s}_Thigh', f'Bip01_{s}_Calf') @ np.array([0, -1.0, 0]); f = np.degrees(np.arctan2(-C[:, 2], -C[:, 1])); f = np.where(f < -60, f + 360, f); out['knee'] = hat(f, [0, 35, 70, 100, 125, 147])[:, 1:]
    C = rel(f'Bip01_{s}_Calf', f'Bip01_{s}_Foot') @ np.array([0, 0, 1.0]); f = np.arctan2(C[:, 1], C[:, 2]); out['ankle'] = np.stack([np.maximum(0, f), np.maximum(0, -f)], -1)
    def column(a, b):
        X = rel(a, b); v = np.stack([X[:, 2, 1] - X[:, 1, 2], X[:, 0, 2] - X[:, 2, 0], X[:, 1, 0] - X[:, 0, 1]], -1); l = np.linalg.norm(v, axis=1) + 1e-12; v = v * (np.arctan2(l / 2, (np.trace(X, axis1=1, axis2=2) - 1) / 2) / l)[:, None]; f, t, b_ = v.T
        return np.stack([np.maximum(0, f), np.maximum(0, -f), f * f, t, t * t, b_, b_ * b_, f * b_, t * f], -1)
    out['spine'] = column('Bip01_Pelvis', 'Bip01_Spine2'); out['neck'] = column('Bip01_Spine2', 'Bip01_Head')
    return out
def body_features(p, kind=4):
    b = (p['bmi'] - 26) / 7; x = [1, 1 if p['sex'] == 'male' else -1, b, (p['age'] - 45) / 25]; return np.array((x + [b * b, b * x[1]])[:kind])

# ---- the half of the skin that is learned, and its mirror image
def halves(S):
    P = S[use]; q = P * np.array([-1, 1, 1]); cell = {}; k = np.round(P / 0.01).astype(int)
    for i, c in enumerate(map(tuple, k)): cell.setdefault(c, []).append(i)
    twin = np.zeros(len(use), int); off = np.zeros(len(use))
    for i in range(len(use)):
        c = np.round(q[i] / 0.01).astype(int); near = [j for a in (-1, 0, 1) for b in (-1, 0, 1) for e in (-1, 0, 1) for j in cell.get((c[0] + a, c[1] + b, c[2] + e), [])]
        if near: d = np.linalg.norm(P[near] - q[i], axis=1); m = d.argmin(); twin[i] = near[m]; off[i] = d[m]
        else: twin[i] = -1; off[i] = 1
    return twin, off

SETS = {'fore': ['elbow', 'shoulder'], 'upper arm': ['shoulder', 'elbow', 'spine'], 'chest': ['shoulder', 'far shoulder', 'spine', 'neck', 'elbow'], 'waist': ['hip', 'far hip', 'spine', 'shoulder', 'far shoulder'], 'thigh': ['hip', 'far hip', 'knee', 'spine'], 'shin': ['knee', 'ankle', 'hip']}
def classes():
    top = K[np.arange(nv), W.argmax(1)]; c = [names[rig['coarse'][b]] for b in top[use]]
    def of(n): return 'fore' if 'Forearm' in n or 'Hand' in n else 'upper arm' if 'UpperArm' in n else 'thigh' if 'Thigh' in n else 'shin' if 'Calf' in n or 'Foot' in n or 'Toe' in n else 'waist' if n in ('Bip01_Pelvis', 'Bip01_Spine', 'Bip01_Spine1') else 'chest'
    return np.array([of(n) for n in c])

def quats(R):
    """Unit quaternions (w, x, y, z) of rotation matrices."""
    m = R.astype(np.float64); t = np.stack([m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2], m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], m[..., 1, 1] - m[..., 0, 0] - m[..., 2, 2], m[..., 2, 2] - m[..., 0, 0] - m[..., 1, 1]], -1); k = t.argmax(-1); a, b, c = m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]; d, e, f = m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1]
    all_ = np.stack([np.stack([1 + t[..., 0], a, b, c], -1), np.stack([a, 1 + t[..., 1], d, e], -1), np.stack([b, d, 1 + t[..., 2], f], -1), np.stack([c, e, f, 1 + t[..., 3]], -1)], -2); q = np.take_along_axis(all_, k[..., None, None].repeat(4, -1), -2)[..., 0, :]; return q / np.linalg.norm(q, axis=-1, keepdims=True)
def mul(p, q): a, b, c, d = np.moveaxis(p, -1, 0); e, f, g, h = np.moveaxis(q, -1, 0); return np.stack([a * e - b * f - c * g - d * h, a * f + b * e + c * h - d * g, a * g - b * h + c * e + d * f, a * h + b * g - c * f + d * e], -1)
def spin(q, v): w, u = q[..., :1], q[..., 1:]; t = 2 * np.cross(u, v); return v + w * t + np.cross(u, t)
def base(M, S, pick):
    """Skinning that blends turns instead of matrices (dual quaternions): the points, the turn of each, and plain skinning."""
    q = quats(M[..., :3]); t = M[..., 3].astype(np.float64); dual = 0.5 * mul(np.concatenate([np.zeros(t.shape[:-1] + (1,)), t], -1), q); w, k = W[use[pick]], K[use[pick]]; lead = q[:, k[np.arange(len(pick)), w.argmax(1)]]; r = np.zeros((len(M), len(pick), 4)); d = np.zeros_like(r); P = np.zeros((len(M), len(pick), 3)); s = S[use[pick]].astype(np.float64)
    for j in range(4): a = q[:, k[:, j]]; f = w[None, :, j, None] * np.where((a * lead).sum(-1, keepdims=True) < 0, -1, 1); r += f * a; d += f * dual[:, k[:, j]]; m = M[:, k[:, j]].astype(np.float64); P += w[None, :, j, None] * ((m[..., :3] @ s[None, :, :, None])[..., 0] + m[..., 3])
    l = np.linalg.norm(r, axis=-1, keepdims=True); r /= l; d /= l; c = r * np.array([1, -1, -1, -1]); return spin(r, s) + 2 * mul(d, c)[..., 1:], r, P
BASE = 'dual'
def easy_twist(up, plane): return (plane - 45) * np.maximum(0, 0.7071 - np.cos(np.radians(up))) / 0.8535
def reachable(j, side):
    """1 where the upper arm is turned no further than a shoulder allows; beyond that the flesh may wind either way."""
    a = [p.get(['left', 'right'][side], {}).get('arm') for p in j['poses']]; d = np.array([0 if not x else (x.get('twist', 0) - easy_twist(x['up'], x.get('plane', 0)) + 180) % 360 - 180 for x in a]); return np.clip((78 - np.abs(d)) / 12, 0, 1)
def gather(people, half, twin):
    """Samples: every pose of every person, once for each side. What is to be learned is seen from the turned flesh itself."""
    Y, E, feats, bodies, weight, who, arms = [], [], [], [], [], [], []; f = np.array([-1, 1, 1])
    for n in people:
        j, S, M, e = load(n); moved = np.array([x['moved'] for x in j['notes']]); rounds = np.array([x['rounds'] for x in j['notes']]); w = 1 / (1 + (moved / 5) ** 2 + (rounds / 25.0) ** 2)
        for side in (0, 1):
            pick = half if side == 0 else twin[half]; D, r, P = base(M, S, pick); e_ = e[:, pick] + (P - D if BASE == 'dual' else 0); Y.append((spin(r * np.array([1, -1, -1, -1]), e_) * (f if side else 1)).astype(np.float32)); feats.append(joint_features(M, j['joints'], side)); bodies.append(np.repeat([[j['person']['bmi'], j['person']['age'], 1 if j['person']['sex'] == 'male' else -1]], 24, 0)); weight.append(w); arms.append(reachable(j, side)); who.append(np.full(24, n)); E.append(np.linalg.norm(e[:, pick], axis=2))
    return np.concatenate(Y), np.concatenate(E), {k: np.concatenate([f[k] for f in feats]) for k in feats[0]}, np.concatenate(bodies), np.concatenate(weight), np.concatenate(who), np.concatenate(arms)
def design(F, body, sets, kind):
    b = (body[:, 0] - 26) / 7; a = (body[:, 1] - 45) / 25; s = body[:, 2]; Bf = np.stack([np.ones(len(b)), b, s, a, b * b, b * s][:kind], 1); P = np.concatenate([F[k] for k in sets], 1); return (P[:, :, None] * Bf[:, None, :]).reshape(len(P), -1), Bf.shape[1]
def solve(X, Y, w, lam, kind):
    s = np.sqrt((w[:, None] * X * X).sum(0) / w.sum()) + 1e-6; Z = X / s; A = (Z * w[:, None]).T @ Z; pen = np.tile([0.3] + [1.0] * (kind - 1), X.shape[1] // kind); A[np.diag_indices_from(A)] += lam * w.sum() * pen
    return np.linalg.solve(A, (Z * w[:, None]).T @ Y.reshape(len(Y), -1)) / s[:, None]


# ---- soft borders between the parts, and the two halves
EDGES = None
def spread(X, rounds):
    """Average over neighbours in the skin, again and again. X: points of the skin x anything."""
    global EDGES
    if EDGES is None: f = np.array(rig['faces']).reshape(-1, 3); e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); EDGES = (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))
    a, b = EDGES; n = np.maximum(1, np.bincount(a, minlength=nv))[:, None]
    for _ in range(rounds): Y = np.zeros_like(X); np.add.at(Y, a, X[b]); X = 0.5 * X + 0.5 * Y / n
    return X
def shares():
    """How much every point belongs to each part (columns as SETS), falling to nothing where head, hands and feet begin."""
    X = np.zeros((nv, len(SETS))); X[use, [list(SETS).index(c) for c in classes()]] = 1; X = spread(X, 14); X = np.maximum(0, X - 0.03); X /= X.sum(1, keepdims=True) + 1e-9
    free = np.zeros((nv, 1)); free[use] = 1; free = np.clip(spread(free, 8) * 2 - 1, 0, 1); return X[use], free[use, 0]
def nearest(P, Q, k=3):
    """For each point of P the k nearest of Q, and their shares."""
    I_ = np.zeros((len(P), k), int); W_ = np.zeros((len(P), k)); o = np.argsort(P[:, 1]); qo = np.argsort(Q[:, 1]); qy = Q[qo, 1]
    for a in range(0, len(P), 100): # by height, among what lies within 25 mm of it
        i = o[a:a + 100]; lo, hi = np.searchsorted(qy, [P[i[0], 1] - 0.025, P[i[-1], 1] + 0.025]); near = qo[lo:hi]; d = np.linalg.norm(P[i, None] - Q[near][None], axis=2); m = np.argpartition(d, k, axis=1)[:, :k]; w = 1 / (np.take_along_axis(d, m, 1) + 1e-4) ** 2; I_[i] = near[m]; W_[i] = w / w.sum(1, keepdims=True)
    return I_, W_
MIRROR = np.array([-1.0, 1, 1]); BODY = 3; RIDGE = 3e-2
def body_terms(p): return np.array([1, np.clip((p['bmi'] - 26) / 7, -1.35, 2.7), 1 if p['sex'] == 'male' else -1])
def seen(M, S, e, left, other, ti, tw, size):
    out = []
    for side, pick in ((0, left), (1, other)): D, r, P = base(M, S, pick); y = spin(r * np.array([1, -1, -1, -1]), e[:, pick] + P - D) / size; out.append(np.einsum('pvkd,vk->pvd', y[:, ti], tw) * MIRROR if side else y)
    return out
def fit(people, rank_error=0.4e-3, log=lambda *a: print(*a, flush=True)):
    t0 = time.time(); S = load(0)[1]; Q = S[use].astype(float); left = np.where(Q[:, 0] >= -1e-4)[0]; other = np.where(Q[:, 0] <= 1e-4)[0]; share, free = shares(); share = share[left]; ti, tw = nearest(Q[left] * MIRROR, Q[other]); Y = []; feats = []; body = []; W0 = []; arms = []; who = []
    for n in people:
        j = json.load(open(f'{L}{n}.json')); moved = np.array([x['moved'] for x in j['notes']]); rounds = np.array([x['rounds'] for x in j['notes']]); w = 1 / (1 + (moved / 5) ** 2 + (rounds / 25.0) ** 2); keep = f'{L}half-{n}.npy' # kept from run to run
        M = np.frombuffer(open(f'{L}{n}.bin', 'rb').read(nv * 12 + 24 * nb * 48)[nv * 12:], np.float32).reshape(24, nb, 3, 4)
        if not os.path.exists(keep): _, S, _, e = load(n); np.save(keep, np.stack(seen(M, S, e, left, other, ti, tw, j['person']['tape']['stature'] / 1.7)).astype(np.float32))
        y = np.load(keep)
        for side in (0, 1): Y.append(y[side]); feats.append(joint_features(M, j['joints'], side)); body.append(np.repeat([body_terms(j['person'])], 24, 0)); W0.append(w); arms.append(reachable(j, side)); who.append(np.full(24, n))
    Y = np.concatenate(Y); F = {k: np.concatenate([f[k] for f in feats]) for k in feats[0]}; body = np.concatenate(body); W0 = np.concatenate(W0); arms = np.concatenate(arms); who = np.concatenate(who); log(f'{len(people)} people, {len(Y)} samples of {len(left)} points, {time.time() - t0:.0f} s'); parts = []
    for c, (name, sets) in enumerate(SETS.items()):
        v = np.where(share[:, c] > 0)[0]; w = W0 * (arms if name not in ('thigh', 'shin') else 1); P1 = np.concatenate([F[k] for k in sets], 1); X = (P1[:, :, None] * body[:, None]).reshape(len(P1), -1); y = Y[:, v].reshape(len(Y), -1); C = solve(X, y, w, RIDGE, BODY)
        # fewer patterns: the main directions of what it says for the samples
        pred = (X * np.sqrt(w)[:, None]) @ C; q, r = np.linalg.qr(X * np.sqrt(w)[:, None]); u, s, vt = np.linalg.svd(r @ C, full_matrices=False); left_over = np.sqrt(np.maximum(0, (s ** 2).sum() - np.cumsum(s ** 2)) / w.sum() / len(v)); k = int(np.argmax(left_over < rank_error)) + 1
        parts.append(dict(name=name, sets=sets, points=v, share=share[v, c], patterns=vt[:k].reshape(k, -1, 3), coef=(C @ vt[:k].T))); log(f'  {name:10s} {len(v):5d} points, {X.shape[1]:3d} terms, {k:3d} patterns, {left_over[k - 1] * 1000:.2f} mm lost, {time.time() - t0:.0f} s')
    return dict(parts=parts, left=left, Q=Q, free=free)
def predict(model, M, joints, person):
    """Shift of every used point, seen from its turned flesh: poses x used x 3."""
    size = person['tape']['stature'] / 1.7; b = body_terms(person); half = []
    for side in (0, 1):
        F = joint_features(M, joints, side); D = np.zeros((len(M), len(model['left']), 3))
        for p in model['parts']: X = (np.concatenate([F[k] for k in p['sets']], 1)[:, :, None] * b).reshape(len(M), -1); D[:, p['points']] += np.einsum('pk,kvd->pvd', X @ p['coef'], p['patterns']) * p['share'][:, None]
        half.append(D * size)
    (ai, aw), (bi, bw), g = ways(model); return (np.einsum('pvkd,vk->pvd', half[0][:, ai], aw) * g[:, None] + np.einsum('pvkd,vk->pvd', half[1][:, bi], bw) * MIRROR * (1 - g)[:, None]) * model['free'][:, None]
def ways(model):
    Q, left = model['Q'], model['left']
    if 'ways' not in model: # where each point takes its shift from: its own half and, near the middle, both
        a = nearest(Q, Q[left]); b_ = nearest(Q * MIRROR, Q[left]); x = np.clip(np.abs(Q[:, 0]) / 0.04, 0, 1); own = 0.5 + 0.5 * x * x * (3 - 2 * x); model['ways'] = (a, b_, np.where(Q[:, 0] >= 0, own, 1 - own))
    return model['ways']
def everyone(): return sorted(n for n in (int(os.path.basename(f)[:-5]) for f in glob.glob(L + '[0-9]*.json')) if n < 100)

if __name__ == '__main__' and sys.argv[1:2] == ['try']:
    have = everyone(); fold = int(sys.argv[2]) if len(sys.argv) > 2 else 0; test = have[fold::6][:6]; model = fit([n for n in have if n not in test]); cl = classes(); F = np.array(rig['faces']).reshape(-1, 3); E0 = []; E1 = []; W_ = []; sides = []
    for n in test:
        j, S, M, e = load(n); D, r, P = base(M, S, np.arange(len(use))); d = predict(model, M, j['joints'], j['person']); X = P + (D - P) * model['free'][:, None] + spin(r, d); N = np.zeros((24, len(use), 3))
        for p in range(24): A = S.astype(float).copy(); A[use] = P[p] + e[p]; m = np.zeros((nv, 3)); f = np.cross(A[F[:, 1]] - A[F[:, 0]], A[F[:, 2]] - A[F[:, 0]]); [np.add.at(m, F[:, i], f) for i in range(3)]; m = m[use]; N[p] = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)
        real = P + e; E0.append(np.abs(((P - real) * N).sum(-1))); E1.append(np.abs(((X - real) * N).sum(-1))); ok = np.minimum(reachable(j, 0), reachable(j, 1)) > 0; W_.append(ok)
    E0, E1, ok = np.concatenate(E0), np.concatenate(E1), np.concatenate(W_); print('people not learned from:', test, '; shape error (along the normal), mm, plain -> corrected; poses with reachable arms:', ok.sum(), 'of', len(ok))
    for c in SETS: m = cl == c; q = lambda E: f'rms {np.sqrt((E[ok][:, m] ** 2).mean()) * 1000:.1f}, half below {np.median(E[ok][:, m]) * 1000:.1f}, 95% below {np.percentile(E[ok][:, m], 95) * 1000:.1f}'; print(f'  {c:10s} {q(E0)}  ->  {q(E1)}')

if __name__ == '__main__' and sys.argv[1:2] == ['fit']:
    have = everyone(); model = fit(have); raw = bytearray(); table = {}
    def put(name, a): a = np.ascontiguousarray(a); raw.extend(b'\0' * (-len(raw) % 4)); table[name] = [str(a.dtype), len(raw), list(a.shape)]; raw.extend(a.tobytes())
    (ai, aw), (bi, bw), g = ways(model); put('used', use.astype(np.int32)); put('own', ai.astype(np.int32)); put('ownShare', aw.astype(np.float32)); put('twin', bi.astype(np.int32)); put('twinShare', bw.astype(np.float32)); put('ownPart', g.astype(np.float32)); put('free', model['free'].astype(np.float32)); info = []
    for i, p in enumerate(model['parts']):
        k = np.abs(p['patterns']).max((1, 2)); put(f'points{i}', p['points'].astype(np.int32)); put(f'share{i}', p['share'].astype(np.float32)); put(f'patterns{i}', np.round(np.moveaxis(p['patterns'] / k[:, None, None], 0, 2) * 32767).astype(np.int16)); put(f'coef{i}', (p['coef'] * k).astype(np.float32)); info.append(dict(name=p['name'], sets=p['sets'], patterns=len(k)))
    out = HERE + '/../model/correctives'; json.dump(dict(version=1, people=len(have), half=len(model['left']), vertices=nv, bodyTerms=BODY, parts=info, arrays=table, centres=CENTRES.tolist()), open(out + '.json', 'w')); open(out + '.bin', 'wb').write(raw); print('wrote', out, f'{len(raw) / 1e6:.1f} MB')
    # something for the JavaScript side to be compared with
    j, S, M, e = load(have[1]); D, r, P = base(M, S, np.arange(len(use))); d = predict(model, M, j['joints'], j['person']); X = P + (D - P) * model['free'][:, None] + spin(r, d); json.dump(dict(person=have[1], poses=[5, 9], points=[X[p].round(6).tolist() for p in (5, 9)]), open(HERE + '/out/learn/expect.json', 'w'))
