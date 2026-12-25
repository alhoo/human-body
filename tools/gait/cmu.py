"""Read ordinary level walking out of the CMU motion capture set (free for research and commercial use) as joint angles.

  python3 -I cmu.py <cmu-mocap folder> <strides.npz>

One row per stride, heel strike to heel strike of the same foot, resampled to 64 phases; strides that start on the left are mirrored, so
the leading leg is always the right one. Angles are rotation vectors of a segment against the one it hangs from, both measured from the
T-pose that opens every file (arms from hanging down): x = bending, y = turning, z = to the side. Units: metres, seconds, radians.
"""
import re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as R

N, INCH = 64, 2.54 / 100 / 0.45  # one unit of the files is 1/0.45 inch
# ordinary walking on flat ground, by subject; styles, slopes, loads, pregnancy and people walking together are left out
WALKS = {2: [1, 2], 5: [1], 6: [1], 7: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 8: [1, 2, 3, 4, 6, 8, 9, 10], 9: [12], 10: [4], 12: [1, 2, 3],
  15: [1, 3, 9, 14], 16: [15, 16, 21, 22, 31, 32, 33, 34, 47, 58], 26: [1], 27: [1], 29: [1], 32: [1, 2], 35: list(range(1, 17)) + list(range(28, 35)), 36: [2, 3, 9], 37: [1], 38: [1, 2],
  39: list(range(1, 15)), 40: [2, 3, 4, 5], 41: [2, 3, 4, 5, 6], 43: [1], 45: [1], 46: [1], 47: [1], 49: [1], 55: [4], 56: [1], 69: [1, 2, 3, 4, 5], 81: [2, 3, 4, 17], 82: [8, 11, 13, 14],
  91: [2, 4, 10, 27, 36], 93: [7], 103: [7], 104: [2, 19, 22], 105: [2, 10, 27, 36], 113: [25], 120: [19, 20], 132: [17, 18, 19, 20, 21, 22], 133: [21, 22, 23],
  136: [20, 21, 22, 23, 24], 137: [29], 139: [28, 30], 141: [19, 25], 143: [32], 144: [33, 34]}
JOINTS = ['pelvis', 'spine', 'head', 'hipR', 'kneeR', 'ankleR', 'toeR', 'hipL', 'kneeL', 'ankleL', 'toeL', 'girdleR', 'armR', 'elbowR', 'girdleL', 'armL', 'elbowL', 'footR', 'footL']


def read(path):
    """-> names, parents, offsets, rotation matrices per joint and root path, at 120 per second."""
    text = path.read_text()
    head, motion = text.split('MOTION')
    names, parents, offsets, order, stack, end = [], [], [], [], [], False
    for line in head.splitlines():
        w = line.split()
        if not w: continue
        if w[0] in ('ROOT', 'JOINT'): parents.append(stack[-1] if stack else -1); names.append(w[1]); offsets.append([0, 0, 0]); order.append([])
        elif w[0] == 'End': end = True
        elif w[0] == '{': stack.append(None if end else len(names) - 1)
        elif w[0] == '}': stack.pop(); end = False
        elif w[0] == 'OFFSET' and not end: offsets[-1] = [float(x) for x in w[1:4]]
        elif w[0] == 'CHANNELS': order[-1] = w[2:]
    lines = motion.strip().splitlines()
    dt = float(lines[1].split()[-1])
    X = np.array([l.split() for l in lines[2:]], dtype=float)
    at, local, root = 0, [], None
    for o in order:
        c = {k: X[:, at + i] for i, k in enumerate(o)}; at += len(o)
        if 'Xposition' in c: root = np.stack([c['Xposition'], c['Yposition'], c['Zposition']], 1) * INCH
        turn = [k for k in o if k.endswith('rotation')]
        local.append(R.from_euler(''.join(k[0] for k in turn), np.stack([c[k] for k in turn], 1), degrees=True))
    return names, parents, np.array(offsets) * INCH, local, root, dt


def poses(path):
    names, parents, off, local, root, dt = read(path)
    world, pos = [], []
    for j, p in enumerate(parents):
        world.append(local[j] if p < 0 else world[p] * local[j])
        pos.append(root + off[j] if p < 0 else pos[p] + world[p].apply(off[j]))
    turned = {n: world[j] * world[j][0].inv() for j, n in enumerate(names)}  # since the T-pose
    place = {n: pos[j][1:] for j, n in enumerate(names)}
    return {n: r[1:] for n, r in turned.items()}, place, dt


def strides(job):
    subject, trial, folder = job
    path = Path(folder) / 'data' / f'{subject:03d}' / f'{subject:02d}_{trial:02d}.bvh'
    if not path.exists(): return []
    T, P, dt = poses(path)
    step = max(1, round(1 / 120 / dt)); fps = 1 / dt / step
    T = {n: r[::step] for n, r in T.items()}; P = {n: p[::step] for n, p in P.items()}
    if len(P['Hips']) < 60: return []
    b, a = butter(2, 8 / (fps / 2)); P = {n: filtfilt(b, a, p, axis=0) for n, p in P.items()}
    hip = (P['LeftUpLeg'] + P['RightUpLeg']) / 2
    leg = np.median(np.linalg.norm(P['RightUpLeg'] - P['RightLeg'], axis=1) + np.linalg.norm(P['RightLeg'] - P['RightFoot'], axis=1))
    smooth = filtfilt(*butter(2, 0.6 / (fps / 2)), hip, axis=0) if len(hip) > 200 else hip + 0 * hip
    v = np.gradient(smooth, 1 / fps, axis=0)[:, [0, 2]]
    if len(hip) <= 200: v = np.repeat(((hip[-1] - hip[0]) / (len(hip) - 1) * fps)[None, [0, 2]], len(hip), 0)
    way = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
    ahead = lambda n: ((P[n] - hip)[:, [0, 2]] * way).sum(1)
    out, strikes, offs = [], {}, {}
    for s in ('Left', 'Right'):
        f, t = ahead(s + 'Foot'), ahead(s + 'ToeBase')
        w = int(0.3 * fps)
        strikes[s] = [i for i in range(w, len(f) - w) if f[i] == f[i - w:i + w + 1].max() and f[i] > 0.12]
        offs[s] = [i for i in range(w, len(t) - w) if t[i] == t[i - w:i + w + 1].min()]
    for s, o in (('Right', 'Left'), ('Left', 'Right')):
        for h0, h1 in zip(strikes[s], strikes[s][1:]):
            time = (h1 - h0) / fps
            travel = (hip[h1] - hip[h0])[[0, 2]]; speed = np.linalg.norm(travel) / time
            mid = [i for i in strikes[o] if h0 < i < h1]; toe = [i for i in offs[s] if h0 < i < h1]; other = [i for i in offs[o] if h0 < i < h1]
            if not 0.75 < time < 2.2 or speed < 0.35 or speed > 2.4 or len(mid) != 1 or len(toe) != 1 or len(other) != 1: continue
            d = travel / np.linalg.norm(travel)
            turn = np.degrees(np.arccos(np.clip((way[h0:h1] @ d), -1, 1))).max()
            if len(hip) > 200 and turn > 12: continue
            yaw = np.arctan2(d[0], d[1]); H = R.from_euler('y', yaw).inv()
            when = np.linspace(h0, h1, N, endpoint=False)
            lo = when.astype(int); u = when - lo
            def at(r):  # rotation at a fractional frame, in walking direction
                a, b = r[lo], r[np.minimum(lo + 1, len(r) - 1)]
                return H * (a * R.from_rotvec((a.inv() * b).as_rotvec() * u[:, None]))
            pick = lambda p: H.apply(p[lo] * (1 - u)[:, None] + p[np.minimum(lo + 1, len(p) - 1)] * u[:, None])
            G = {n: at(T[n]) for n in ('Hips', 'Spine1', 'Head', 'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase', 'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase', 'RightShoulder', 'RightArm', 'RightForeArm', 'LeftShoulder', 'LeftArm', 'LeftForeArm')}
            for side, sign in (('Left', 1), ('Right', -1)):
                hang = R.from_euler('z', sign * 90, degrees=True)
                for n in ('Arm', 'ForeArm'): G[side + n] = G[side + n] * hang
            rel = lambda p, c: (G[p].inv() * G[c]).as_rotvec()
            A = [G['Hips'].as_rotvec(), rel('Hips', 'Spine1'), rel('Spine1', 'Head')]
            sides = [('Right', 'Left'), ('Left', 'Right')][0]
            for q in sides: A += [rel('Hips', q + 'UpLeg'), rel(q + 'UpLeg', q + 'Leg'), rel(q + 'Leg', q + 'Foot'), rel(q + 'Foot', q + 'ToeBase')]
            for q in sides: A += [rel('Spine1', q + 'Shoulder'), rel('Spine1', q + 'Arm'), rel(q + 'Arm', q + 'ForeArm')]
            for q in sides: A += [G[q + 'Foot'].as_rotvec()]
            A = np.stack(A, 1)  # phase, joint, xyz
            c, ankle, other_ankle = pick(hip), pick(P[s + 'Foot']), pick(P[o + 'Foot'])
            line = np.linspace(0, 1, N, endpoint=False)[:, None] * H.apply(np.array([travel[0], 0, travel[1]]))
            bob = c - line; bob = bob - np.array([bob[:, 0].mean(), 0, bob[:, 2].mean()])
            fix = lambda p: H.apply(p)
            wide = fix(P[s + 'Foot'][h0 + int(0.15 * fps)])[0] - fix(P[o + 'Foot'][mid[0] + int(0.15 * fps)])[0]
            if s == 'Left':  # mirror: swap the sides, keep bending, turn round the other two
                swap = [0, 1, 2, 7, 8, 9, 10, 3, 4, 5, 6, 14, 15, 16, 11, 12, 13, 18, 17]
                A = A[:, swap] * np.array([1, -1, -1]); bob = bob * np.array([-1, 1, 1])
            else: wide = -wide
            out.append(dict(subject=subject, trial=trial, start=h0, left=s == 'Left', speed=speed, period=time, leg=leg, turn=turn,
              stance=(toe[0] - h0) / (h1 - h0), other=(mid[0] - h0) / (h1 - h0), otherOff=(other[0] - h0) / (h1 - h0), width=wide, angles=A.astype('f4'), hip=bob.astype('f4')))
    return out


if __name__ == '__main__':
    folder, target = sys.argv[1:3]
    with Pool(6) as pool: rows = [r for rs in pool.imap_unordered(strides, [(s, t, folder) for s, ts in WALKS.items() for t in ts]) for r in rs]
    rows.sort(key=lambda r: (r['subject'], r['trial'], r['start']))
    np.savez_compressed(target, joints=JOINTS, **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    s = np.array([r['subject'] for r in rows]); print(len(rows), 'strides of', len(set(s)), 'people')
