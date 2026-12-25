"""Learn running and turning from the CMU motion capture set and add them to gait.json.

  python3 -I run_turn.py <cmu-mocap folder> <gait.json>

Running is read as in cmu.py and learn.py: one row per stride from foot strike to foot strike of the same side, resampled to 64 phases,
mirrored when starting on the left, zeroed on how each runner stands still, and folded into five symmetric Fourier harmonics around
relative speed s0 = 1.05. Turning is read across 15 subjects walking and running curves, figure-eights and corners, regressing inward
bank on v * omega / g and axial steering lead of trunk and head on yaw rate omega. Existing walking keys in gait.json are untouched.
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).parent))
from cmu import poses


def quiet_full(job):
    subject, path = job
    try:
        T, P, dt = poses(Path(path))
    except Exception:
        return subject, []
    k = max(1, round(1 / 30 / dt))
    fps = 1 / dt / k
    T = {n: r[::k] for n, r in T.items()}
    P = {n: p[::k] for n, p in P.items()}
    if len(P['Hips']) < 20:
        return subject, []
    speed = np.max([np.linalg.norm(np.gradient(P[n], 1 / fps, axis=0), axis=1) for n in ('Hips', 'LeftFoot', 'RightFoot', 'LeftLeg', 'RightLeg', 'Head')], 0)
    rel = lambda p, c: (T[p].inv() * T[c]).as_rotvec()
    leg = np.linalg.norm(P['RightUpLeg'][0] - P['RightLeg'][0]) + np.linalg.norm(P['RightLeg'][0] - P['RightFoot'][0])
    hip = (P['LeftUpLeg'] + P['RightUpLeg']) / 2
    high = (hip[:, 1] - (P['LeftFoot'][:, 1] + P['RightFoot'][:, 1]) / 2) / leg
    level = np.abs(P['LeftFoot'][:, 1] - P['RightFoot'][:, 1]) < 0.02
    apart = np.linalg.norm((P['LeftFoot'] - P['RightFoot'])[:, [0, 2]], axis=1) < 0.35
    ok = (speed < 0.08) & level & apart & (high > 0.93)
    body = np.stack([T['Hips'].as_rotvec(), rel('Hips', 'Spine1'), rel('Spine1', 'Head')], 1)
    return subject, [(high[i], body[i]) for i in np.flatnonzero(ok)]

N, H, S0 = 64, 5, 1.05
# Duplicates left out: 102 repeats 78, 103 repeats 93, 105 repeats 91, 139_10 repeats 77_10.
RUNS = {
    2: [3],
    9: list(range(1, 12)),
    16: [35, 36, 45, 46, 55, 56],
    35: list(range(17, 27)),
    38: [3],
    77: [10, 11, 12, 13],
    78: [6, 7, 8, 9, 10, 12],
    104: [1, 4, 37, 48],
    113: [7],
    127: [3, 6, 7, 8, 9, 10, 11, 12],
    128: [2, 3],
    141: [1, 2, 3, 34],
    143: [1, 4, 42],
}
TURNS = {
    16: [11, 12, 13, 14, 17, 18, 19, 20, 23, 24, 25, 26, 27, 28, 29, 30, 37, 38, 39, 40, 48, 49, 50],
    36: [2, 3, 9],
    38: [3, 4],
    69: list(range(6, 13)) + list(range(20, 34)),
    77: [12, 13],
    78: [1, 2, 3, 4, 5, 7, 8, 9, 10, 35],
    83: [36, 37, 38, 39],
    91: [1, 3, 62],
    104: [22, 27],
    113: [5, 6],
    127: [9, 10, 11, 12, 15, 16],
    128: [2, 3],
    133: list(range(14, 21)),
    139: [12, 13],
    143: [4, 38],
}
JOINTS = [
    'pelvis', 'spine', 'head',
    'hipR', 'kneeR', 'ankleR', 'toeR',
    'hipL', 'kneeL', 'ankleL', 'toeL',
    'girdleR', 'armR', 'elbowR',
    'girdleL', 'armL', 'elbowL',
    'footR', 'footL',
]


def run_strides(job):
    subject, trial, folder = job
    path = Path(folder) / 'data' / f'{subject:03d}' / f'{subject:02d}_{trial:02d}.bvh'
    if not path.exists():
        return []
    T, P, dt = poses(path)
    step = max(1, round(1 / 120 / dt))
    fps = 1 / dt / step
    T = {n: r[::step] for n, r in T.items()}
    P = {n: p[::step] for n, p in P.items()}
    if len(P['Hips']) < 45:
        return []
    b, a = butter(2, 10 / (fps / 2))
    P = {n: filtfilt(b, a, p, axis=0) for n, p in P.items()}
    hip = (P['LeftUpLeg'] + P['RightUpLeg']) / 2
    leg = float(np.median(
        np.linalg.norm(P['RightUpLeg'] - P['RightLeg'], axis=1)
        + np.linalg.norm(P['RightLeg'] - P['RightFoot'], axis=1)
    ))
    v = np.gradient(hip[:, [0, 2]], 1 / fps, axis=0)
    spd = np.linalg.norm(v, axis=1)
    way = v / np.maximum(spd[:, None], 1e-6)
    floor = min(np.percentile(P['LeftToeBase'][:, 1], 2), np.percentile(P['RightToeBase'][:, 1], 2))

    contacts = {}
    for s in ('Left', 'Right'):
        ft, tb = P[s + 'Foot'], P[s + 'ToeBase']
        heel = ft - 0.45 * (tb - ft)
        low_y = np.minimum(np.minimum(ft[:, 1], tb[:, 1]), heel[:, 1]) - floor
        vel_h = np.minimum(
            np.linalg.norm(np.gradient(ft[:, [0, 2]], 1 / fps, axis=0), axis=1),
            np.linalg.norm(np.gradient(tb[:, [0, 2]], 1 / fps, axis=0), axis=1),
        )
        down = (low_y < 0.055) & (vel_h < np.maximum(0.9, 0.45 * spd))
        d = down.astype(int)
        # Bridge tiny 1-2 frame marker dropouts inside stance.
        for k in range(1, len(d) - 2):
            if d[k - 1] and not d[k] and (d[k + 1] or d[k + 2]):
                d[k] = 1
        runs, i = [], 0
        while i < len(d):
            if d[i]:
                j = i
                while j < len(d) and d[j]:
                    j += 1
                if j - i >= int(0.09 * fps):
                    runs.append((i, j))
                i = j
            else:
                i += 1
        contacts[s] = runs

    out = []
    for s, o in (('Right', 'Left'), ('Left', 'Right')):
        cs, co = contacts[s], contacts[o]
        for (h0, t0), (h1, t1) in zip(cs, cs[1:]):
            period = (h1 - h0) / fps
            travel = (hip[h1] - hip[h0])[[0, 2]]
            speed = float(np.linalg.norm(travel) / period)
            mids = [(a0, b0) for (a0, b0) in co if h0 < a0 < h1]
            if not (0.48 < period < 0.98 and 1.75 < speed < 6.2 and len(mids) == 1):
                continue
            duty = (t0 - h0) / (h1 - h0)
            other = (mids[0][0] - h0) / (h1 - h0)
            if not (0.20 < duty < 0.49 and 0.36 < other < 0.64):
                continue
            d = travel / np.linalg.norm(travel)
            turn = float(np.degrees(np.arccos(np.clip(way[h0:h1] @ d, -1, 1))).max())
            if turn > 16:
                continue
            yaw = np.arctan2(d[0], d[1])
            H_rot = R.from_euler('y', yaw).inv()
            when = np.linspace(h0, h1, N, endpoint=False)
            lo = when.astype(int)
            u = when - lo

            def at(r):
                ra, rb = r[lo], r[np.minimum(lo + 1, len(r) - 1)]
                return H_rot * (ra * R.from_rotvec((ra.inv() * rb).as_rotvec() * u[:, None]))

            pick = lambda p: H_rot.apply(p[lo] * (1 - u)[:, None] + p[np.minimum(lo + 1, len(p) - 1)] * u[:, None])
            names = (
                'Hips', 'Spine1', 'Head',
                'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase',
                'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase',
                'RightShoulder', 'RightArm', 'RightForeArm',
                'LeftShoulder', 'LeftArm', 'LeftForeArm',
            )
            G = {n: at(T[n]) for n in names}
            for side, sign in (('Left', 1), ('Right', -1)):
                hang = R.from_euler('z', sign * 90, degrees=True)
                for n in ('Arm', 'ForeArm'):
                    G[side + n] = G[side + n] * hang
            rel = lambda p, c: (G[p].inv() * G[c]).as_rotvec()
            A = [G['Hips'].as_rotvec(), rel('Hips', 'Spine1'), rel('Spine1', 'Head')]
            for q in ('Right', 'Left'):
                A += [rel('Hips', q + 'UpLeg'), rel(q + 'UpLeg', q + 'Leg'), rel(q + 'Leg', q + 'Foot'), rel(q + 'Foot', q + 'ToeBase')]
            for q in ('Right', 'Left'):
                A += [rel('Spine1', q + 'Shoulder'), rel('Spine1', q + 'Arm'), rel(q + 'Arm', q + 'ForeArm')]
            for q in ('Right', 'Left'):
                A += [G[q + 'Foot'].as_rotvec()]
            A = np.stack(A, 1)
            c = pick(hip)
            line = np.linspace(0, 1, N, endpoint=False)[:, None] * H_rot.apply(np.array([travel[0], 0, travel[1]]))
            bob = c - line
            bob = bob - np.array([bob[:, 0].mean(), 0, bob[:, 2].mean()])
            mid_st = h0 + (t0 - h0) // 2
            omid = min(len(hip) - 1, mids[0][0] + (mids[0][1] - mids[0][0]) // 2)
            wide = float(H_rot.apply(P[s + 'Foot'][mid_st])[0] - H_rot.apply(P[o + 'Foot'][omid])[0])
            if s == 'Left':
                swap = [0, 1, 2, 7, 8, 9, 10, 3, 4, 5, 6, 14, 15, 16, 11, 12, 13, 18, 17]
                A = A[:, swap] * np.array([1, -1, -1])
                bob = bob * np.array([-1, 1, 1])
            else:
                wide = -wide
            out.append(dict(
                subject=subject, trial=trial, start=h0, left=s == 'Left',
                speed=speed, period=period, leg=leg, stance=duty, width=wide,
                angles=A.astype('f4'), hip=bob.astype('f4'),
            ))
    return out


def turn_samples(job):
    subject, trial, folder = job
    path = Path(folder) / 'data' / f'{subject:03d}' / f'{subject:02d}_{trial:02d}.bvh'
    if not path.exists():
        return []
    T, P, dt = poses(path)
    step = max(1, round(1 / 60 / dt))
    fps = 1 / dt / step
    T = {n: r[::step] for n, r in T.items()}
    P = {n: p[::step] for n, p in P.items()}
    if len(P['Hips']) < 60:
        return []
    b, a = butter(2, 3.0 / (fps / 2))
    hip_s = filtfilt(b, a, (P['LeftUpLeg'] + P['RightUpLeg']) / 2, axis=0)
    v = np.gradient(hip_s[:, [0, 2]], 1 / fps, axis=0)
    spd = np.linalg.norm(v, axis=1)
    yaw = np.unwrap(np.arctan2(v[:, 0], v[:, 1]))
    omega = filtfilt(b, a, np.gradient(yaw, 1 / fps))
    out = []
    for i in range(15, len(hip_s) - 15, 6):
        if spd[i] < 0.7 or abs(omega[i]) < 0.15 or abs(omega[i]) > 2.5:
            continue
        H_rot = R.from_euler('y', yaw[i]).inv()
        sp = (T['Hips'][i].inv() * T['Spine1'][i]).as_rotvec()
        hd = (T['Spine1'][i].inv() * T['Head'][i]).as_rotvec()
        up_pel = H_rot.apply(T['Hips'][i].apply([0, 1, 0]))
        up_sp = H_rot.apply(T['Spine1'][i].apply([0, 1, 0]))
        out.append((
            subject, float(spd[i]), float(omega[i]), float(spd[i] * omega[i] / 9.81),
            float(up_pel[0]), float(up_sp[0]), float(sp[1]), float(hd[1]),
        ))
    return out


def learn_running(rows, stood, usual):
    who = np.array([r['subject'] for r in rows])
    A = np.array([r['angles'] for r in rows], dtype=float)
    speed = np.array([r['speed'] for r in rows])
    period = np.array([r['period'] for r in rows])
    leg = np.array([r['leg'] for r in rows])
    width = np.array([r['width'] for r in rows])
    stance = np.array([r['stance'] for r in rows])
    trial = np.array([r['trial'] for r in rows])
    left = np.array([r['left'] for r in rows])
    hip_bob = np.array([r['hip'] for r in rows], dtype=float)

    heading = np.degrees(A[:, :, 0, 1].mean(1))
    keep = (np.abs(heading) < 15) & (np.ptp(np.degrees(A[:, :, 0, 1]), axis=1) < 65)
    who, A, speed, period, leg, width, stance, trial, left, hip_bob = (
        x[keep] for x in (who, A, speed, period, leg, width, stance, trial, left, hip_bob)
    )
    s = speed / np.sqrt(9.81 * leg / 0.9)
    for i in range(len(who)):
        y = A[i, :, 0, 1].mean()
        A[i, :, 0, 1] -= y
        A[i][:, [JOINTS.index('footR'), JOINTS.index('footL')], 1] -= y
    for i, k in enumerate(who):
        p = stood.get(int(k), usual)
        A[i, :, 0, 0] -= p[0, 0]
        A[i, :, 1, 0] -= p[1, 0]
        A[i, :, 2, 0] -= p[2, 0]

    phase = np.arange(N) / N
    F = np.stack([np.ones(N)] + [f(2 * np.pi * h * phase) for h in range(1, H + 1) for f in (np.cos, np.sin)], 1)
    fit = lambda y: np.linalg.lstsq(F, y, rcond=None)[0]
    half = np.array([1] + [(-1) ** h for h in range(1, H + 1) for _ in (0, 1)])

    parts = {'pelvis': 'pelvis', 'spine': 'spine', 'head': 'head', 'hip': 'hipR', 'arm': 'armR', 'elbow': 'elbowR', 'foot': 'footR'}
    other = {'hip': 'hipL', 'arm': 'armL', 'elbow': 'elbowL', 'foot': 'footL'}

    def series(i, name):
        a = fit(A[i][:, JOINTS.index(parts[name])])
        m = np.array([1, -1, -1])
        b = fit(A[i][:, JOINTS.index(other.get(name, parts[name]))]) * half[:, None] * m
        return (a + b) / 2

    C = {n: np.array([series(i, n) for i in range(len(who))]) for n in parts}
    people = np.unique(who)
    w = np.array([1 / np.sum(who == k) for k in who])
    bob = np.array([fit(h) for h in hip_bob]) / leg[:, None, None]
    bob = (bob + bob * half[None, :, None] * np.array([-1, 1, 1])) / 2

    def line(y):
        X = np.stack([np.ones(len(s)), s - S0], 1)
        return np.linalg.lstsq(X * np.sqrt(w)[:, None], y.reshape(len(y), -1) * np.sqrt(w)[:, None], rcond=None)[0].reshape(2, *y.shape[1:])

    out = {'joints': {}, 'speed0': S0, 'harmonics': H, 'people': int(len(people)), 'strides': int(len(who))}
    res = {}
    for n, c in C.items():
        k = line(c)
        res[n] = c - k[0] - k[1] * (s - S0)[:, None, None]
        curve = np.einsum('ph,ihx->ipx', F, res[n])
        mean = np.array([curve[who == p].mean(0) for p in people])
        within_list = [curve[who == p].var(0) for p in people if np.sum(who == p) > 2]
        within = np.sqrt(np.mean(within_list, 0)) if within_list else np.zeros_like(mean[0])
        sd = np.sqrt(mean.var(0, ddof=1) + within ** 2)
        out['joints'][n] = {
            'mean': k[0].T.round(5).tolist(),
            'speed': k[1].T.round(5).tolist(),
            'sd': sd[::4].T.round(4).tolist(),
            'within': within.mean(0).round(4).tolist(),
        }
        print(
            'run', n, 'sd deg', np.degrees(sd.mean(0)).round(1),
            'range at s0', np.degrees(np.ptp(F[:, 1:] @ k[0][1:], axis=0)).round(1),
            'mean', np.degrees(k[0][0]).round(1),
        )

    use = ['pelvis', 'spine', 'head', 'arm', 'elbow']
    V = np.concatenate([res[n].reshape(len(who), -1) for n in use], 1)
    M = np.array([V[who == p].mean(0) for p in people])
    M -= M.mean(0)
    _, D, W = np.linalg.svd(M, full_matrices=False)
    share = D ** 2 / np.sum(D ** 2)
    k = min(6, len(D))
    modes = (W[:k] * (D[:k] / np.sqrt(max(1, len(people) - 1)))[:, None]).reshape(k, len(use), 2 * H + 1, 3)
    out['modes'] = {'joints': use, 'share': share[:k].round(3).tolist(), 'shapes': np.moveaxis(modes, 3, 2).round(5).tolist()}
    out['bob'] = {'mean': line(bob)[0].T.round(6).tolist(), 'speed': line(bob)[1].T.round(6).tolist()}

    diff_rows = []
    for p in people:
        for t in np.unique(trial[who == p]):
            for l in (0, 1):
                m = (who == p) & (trial == t) & (left == l)
                if m.sum() < 3:
                    continue
                v = speed[m]
                diff_rows.append([
                    *(1.4826 * np.median(np.abs(x - np.median(x))) / 2 ** 0.5
                      for x in (np.diff(np.log(period[m])), np.diff(np.log(v * period[m])), np.diff(width[m])))
                ])
    if diff_rows:
        med = np.median(np.array(diff_rows), 0).round(4).tolist()
    else:
        med = [0.028, 0.034, 0.018]
    out['stride'] = dict(zip(('time', 'length', 'width'), med))
    out['stepWidth'] = round(float(np.median(width)), 4)
    out['duty0'] = round(float(np.median(stance)), 4)
    print('run strides:', len(who), 'of', len(people), 'people; step width', out['stepWidth'], 'duty', out['duty0'], 'stride var', out['stride'])
    return out


def learn_turning(samples):
    T_arr = np.array(samples)
    subjects = sorted(set(T_arr[:, 0].astype(int)))
    cent = T_arr[:, 3]
    om = T_arr[:, 2]
    walk_m = T_arr[:, 1] < 2.1
    run_m = T_arr[:, 1] >= 2.1

    def slope(x, y):
        return float(np.dot(x, y) / max(1e-9, np.dot(x, x)))

    pelvis_bank = slope(cent, T_arr[:, 4])
    chest_bank_walk = slope(cent[walk_m], T_arr[walk_m, 5]) if walk_m.sum() > 20 else slope(cent, T_arr[:, 5])
    chest_bank_run = slope(cent[run_m], T_arr[run_m, 5]) if run_m.sum() > 20 else slope(cent, T_arr[:, 5])
    spine_lead = slope(om, T_arr[:, 6])
    head_lead = slope(om, T_arr[:, 7])
    out = {
        'people': len(subjects),
        'samples': int(len(T_arr)),
        'pelvisBank': round(pelvis_bank, 4),
        'chestBankWalk': round(chest_bank_walk, 4),
        'chestBankRun': round(chest_bank_run, 4),
        'spineLead': round(spine_lead, 4),
        'headLead': round(head_lead, 4),
    }
    print('turn:', out)
    return out


if __name__ == '__main__':
    folder, target = sys.argv[1:3]
    stand_subjects = sorted(set(RUNS))
    stand_jobs = [
        (s, str(p))
        for s in stand_subjects
        for p in sorted((Path(folder) / 'data' / f'{s:03d}').glob('*.bvh'))[:24]
        if p.stat().st_size < 8e6
    ]
    run_jobs = [(s, t, folder) for s, ts in RUNS.items() for t in ts]
    turn_jobs = [(s, t, folder) for s, ts in TURNS.items() for t in ts]

    with Pool(6) as pool:
        found = {}
        for s, rows in pool.imap_unordered(quiet_full, stand_jobs):
            found.setdefault(s, []).extend(rows)
        r_rows = [r for rs in pool.imap_unordered(run_strides, run_jobs) for r in rs]
        t_rows = [r for rs in pool.imap_unordered(turn_samples, turn_jobs) for r in rs]

    stood = {}
    for s, rows in sorted(found.items()):
        if len(rows) < 6:
            continue
        h = np.array([r[0] for r in rows])
        B = np.array([r[1] for r in rows])
        stood[s] = np.median(B[h >= np.quantile(h, 0.6)], 0)
    usual = np.median(list(stood.values()), 0) if stood else np.zeros((3, 3))

    r_rows.sort(key=lambda r: (r['subject'], r['trial'], r['start']))
    gait = json.loads(Path(target).read_text())
    gait['run'] = learn_running(r_rows, stood, usual)
    gait['turn'] = learn_turning(t_rows)
    Path(target).write_text(json.dumps(gait, separators=(',', ':')))
    print('wrote', target, Path(target).stat().st_size // 1024, 'kB')
