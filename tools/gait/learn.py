"""strides.npz + standing.npz -> experiments/human-body/model/gait.json: how pelvis, trunk, head and arms move in walking, how people differ,
how one person's strides differ, and the angle bands the generated gait is tested against.

  python3 -I learn.py <strides.npz> <standing.npz> <gait.json>

The legs' bending comes from published equations instead (experiments/human-body/gait.js), because the CMU skeletons read it 10-20 degrees off.
Everything is made left-right symmetric. Curves are Fourier series of 5 harmonics: [mean, cos1, sin1, cos2, sin2, ...].
"""
import json, sys
import numpy as np

H, S0 = 5, 0.4
src, stand, target = sys.argv[1:4]
d = np.load(src); q = np.load(stand)
keep = ~np.isin(d['subject'], [103, 105])  # the same recordings as 93 and 91
heading = np.degrees(d['angles'][:, :, 0, 1].mean(1)); keep &= (np.abs(heading) < 12) & (np.ptp(np.degrees(d['angles'][:, :, 0, 1]), axis=1) < 60)  # some recordings go backwards or sideways for a while
d = {k: (d[k][keep] if len(d[k]) == len(keep) else d[k]) for k in d.files}
J = list(d['joints']); who = d['subject']; A = d['angles'].astype(float); N = A.shape[1]
s = d['speed'] / np.sqrt(9.81 * d['leg'] / 0.9)  # by the leg length of the clinic (pelvis bone to ankle)
stood = {k: p for k, p in zip(q['subject'], q['pose'])}
usual = np.median(q['pose'], 0)
for i in range(len(who)):  # which way a stride leads is only known to a few degrees: let the pelvis face it on average
    y = A[i, :, 0, 1].mean(); A[i, :, 0, 1] -= y; A[i][:, [J.index('footR'), J.index('footL')], 1] -= y
for i, k in enumerate(who):  # pelvis tilt and trunk lean count from how the person stands
    p = stood.get(k, usual)
    A[i, :, 0, 0] -= p[0, 0]; A[i, :, 1, 0] -= p[1, 0]
phase = np.arange(N) / N
F = np.stack([np.ones(N)] + [f(2 * np.pi * h * phase) for h in range(1, H + 1) for f in (np.cos, np.sin)], 1)
fit = lambda y: np.linalg.lstsq(F, y, rcond=None)[0]
half = np.array([1] + [(-1) ** h for h in range(1, H + 1) for _ in (0, 1)])  # shift by half a cycle

parts = {'pelvis': 'pelvis', 'spine': 'spine', 'head': 'head', 'hip': 'hipR', 'arm': 'armR', 'elbow': 'elbowR', 'foot': 'footR'}
other = {'hip': 'hipL', 'arm': 'armL', 'elbow': 'elbowL', 'foot': 'footL'}
def series(i, name):
    """Fourier rows x xyz of one stride, both sides folded together."""
    a = fit(A[i][:, J.index(parts[name])]); m = np.array([1, -1, -1])
    b = fit(A[i][:, J.index(other.get(name, parts[name]))]) * half[:, None] * m
    return (a + b) / 2
C = {n: np.array([series(i, n) for i in range(len(who))]) for n in parts}
people = np.unique(who); w = np.array([1 / np.sum(who == k) for k in who])
hipbob = np.array([fit(h) for h in d['hip']]) / d['leg'][:, None, None]
hipbob = (hipbob + hipbob * half[None, :, None] * np.array([-1, 1, 1])) / 2

def line(y):
    X = np.stack([np.ones(len(s)), s - S0], 1); return np.linalg.lstsq(X * np.sqrt(w)[:, None], y.reshape(len(y), -1) * np.sqrt(w)[:, None], rcond=None)[0].reshape(2, *y.shape[1:])
out = {'joints': {}, 'speed0': S0, 'harmonics': H, 'people': int(len(people)), 'strides': int(len(who))}
R = {}
for n, c in C.items():
    k = line(c); R[n] = c - k[0] - k[1] * (s - S0)[:, None, None]
    curve = np.einsum('ph,ihx->ipx', F, R[n])
    mean = np.array([curve[who == p].mean(0) for p in people]); within = np.sqrt(np.mean([curve[who == p].var(0) for p in people if np.sum(who == p) > 3], 0))
    sd = np.sqrt(mean.var(0, ddof=1) + within ** 2)
    out['joints'][n] = {'mean': k[0].T.round(5).tolist(), 'speed': k[1].T.round(5).tolist(), 'sd': sd[::4].T.round(4).tolist(), 'within': within.mean(0).round(4).tolist()}
    print(n, 'sd deg', np.degrees(sd.mean(0)).round(1), 'within', np.degrees(within.mean(0)).round(1), 'range at s0', np.degrees(np.ptp(F[:, 1:] @ k[0][1:], axis=0)).round(1), 'speed adds', np.degrees(np.ptp(F[:, 1:] @ k[1][1:], axis=0) * 0.1).round(1), 'mean', np.degrees(k[0][0]).round(1))

# how people differ: main directions of the person means of trunk, head and arms (offset and swing), as unit-variance genes
use = ['pelvis', 'spine', 'head', 'arm', 'elbow']
V = np.concatenate([R[n].reshape(len(who), -1) for n in use], 1)
M = np.array([V[who == p].mean(0) for p in people]); M -= M.mean(0)
U, D, W = np.linalg.svd(M, full_matrices=False); share = D ** 2 / np.sum(D ** 2); k = 8
print('people differ along', k, 'directions:', share[:k].cumsum().round(2))
modes = (W[:k] * (D[:k] / np.sqrt(len(people) - 1))[:, None]).reshape(k, len(use), 2 * H + 1, 3)
out['modes'] = {'joints': use, 'share': share[:k].round(3).tolist(), 'shapes': np.moveaxis(modes, 3, 2).round(5).tolist()}
out['bob'] = {'mean': line(hipbob)[0].T.round(6).tolist(), 'speed': line(hipbob)[1].T.round(6).tolist()}

# one person's strides: spread inside a recording after its own trend in speed
rows = []
for p in people:
    for t in np.unique(d['trial'][who == p]):
        for l in (0, 1):
            m = (who == p) & (d['trial'] == t) & (d['left'] == l)
            if m.sum() < 4: continue
            v = d['speed'][m]; rows.append([*(1.4826 * np.median(np.abs(x - np.median(x))) / 2 ** .5 for x in (np.diff(np.log(d['period'][m])), np.diff(np.log(v * d['period'][m])), np.diff(d['width'][m])))])
rows = np.array(rows); print('stride to stride: time, length (share), width (m):', np.median(rows, 0).round(4), 'of', len(rows), 'recordings')
out['stride'] = dict(zip(('time', 'length', 'width'), np.median(rows, 0).round(4).tolist()))
pw = np.array([[np.median(d['width'][who == p]), np.median(s[who == p]), np.median(120 / d['period'][who == p] * np.sqrt(d['leg'][who == p] / 0.9)), np.median(d['stance'][who == p])] for p in people if np.median(d['width'][who == p]) > 0])
print('step width', pw[:, 0].mean().round(3), 'sd', pw[:, 0].std().round(3)); b = np.polyfit(np.log(pw[:, 1]), np.log(pw[:, 2]), 1); print('steps/min of a 1 m leg =', np.exp(b[1]).round(1), '* s ^', b[0].round(3), 'sd', np.std(np.log(pw[:, 2]) - np.polyval(b, np.log(pw[:, 1]))).round(3))
print('stance', np.polyfit(pw[:, 1], pw[:, 3], 1).round(3))
json.dump(out, open(target, 'w'), separators=(',', ':'))
import os; print(os.path.getsize(target) // 1024, 'kB')
