"""How each walker of cmu.py stands still: the zero of their joint angles, as a gait lab takes it from a static trial.

  python3 -I standing.py <cmu-mocap folder> <standing.npz>

The skeletons of the set put the hip joint too far forward, so a straight leg reads as a bent knee. In every recording of a person we
look for moments of standing upright, feet flat, nothing moving, and take the median pose of the straightest ones.
"""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from cmu import WALKS, poses


def quiet(job):
    subject, path = job
    try: T, P, dt = poses(Path(path))
    except Exception: return subject, []
    k = max(1, round(1 / 30 / dt)); fps = 1 / dt / k
    T = {n: r[::k] for n, r in T.items()}; P = {n: p[::k] for n, p in P.items()}
    if len(P['Hips']) < 20: return subject, []
    speed = np.max([np.linalg.norm(np.gradient(P[n], 1 / fps, axis=0), axis=1) for n in ('Hips', 'LeftFoot', 'RightFoot', 'LeftLeg', 'RightLeg', 'Head')], 0)
    rel = lambda p, c: (T[p].inv() * T[c]).as_rotvec()
    leg = np.linalg.norm(P['RightUpLeg'][0] - P['RightLeg'][0]) + np.linalg.norm(P['RightLeg'][0] - P['RightFoot'][0])
    hip = (P['LeftUpLeg'] + P['RightUpLeg']) / 2
    high = (hip[:, 1] - (P['LeftFoot'][:, 1] + P['RightFoot'][:, 1]) / 2) / leg
    level = np.abs(P['LeftFoot'][:, 1] - P['RightFoot'][:, 1]) < 0.02
    apart = np.linalg.norm((P['LeftFoot'] - P['RightFoot'])[:, [0, 2]], axis=1) < 0.35
    ok = (speed < 0.08) & level & apart & (high > 0.93)
    body = np.stack([T['Hips'].as_rotvec(), rel('Hips', 'Spine1'), rel('Hips', 'RightUpLeg'), rel('RightUpLeg', 'RightLeg'), rel('RightLeg', 'RightFoot'), rel('Hips', 'LeftUpLeg'), rel('LeftUpLeg', 'LeftLeg'), rel('LeftLeg', 'LeftFoot')], 1)
    return subject, [(high[i], body[i], Path(path).stem) for i in np.flatnonzero(ok)]


if __name__ == '__main__':
    folder, target = sys.argv[1:3]
    jobs = [(s, str(p)) for s in WALKS for p in sorted((Path(folder) / 'data' / f'{s:03d}').glob('*.bvh')) if p.stat().st_size < 12e6]
    found = {}
    with Pool(6) as pool:
        for s, rows in pool.imap_unordered(quiet, jobs): found.setdefault(s, []).extend(rows)
    who, pose, n = [], [], []
    for s, rows in sorted(found.items()):
        if len(rows) < 8: print(s, 'never stands still'); continue
        h = np.array([r[0] for r in rows]); B = np.array([r[1] for r in rows]); top = h >= np.quantile(h, 0.6)
        m = np.median(B[top], 0); who.append(s); pose.append(m); n.append(len(rows))
        a = np.degrees(m); print(s, len(rows), len({r[2] for r in rows}), 'files; hip', a[[2, 5], 0].round(), 'knee', a[[3, 6], 0].round(), 'ankle', a[[4, 7], 0].round(), 'pelvis', a[0, 0].round(), 'spine', a[1, 0].round())
    np.savez(target, subject=who, pose=np.array(pose), frames=n)
