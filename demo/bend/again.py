# python3 again.py a.bin b.bin ...: how far the solved skins differ from the first one, by part of the body, mm (along the normal / all)
import sys; from learn import *
c = classes(); X = []
for f in sys.argv[1:]: a = np.fromfile(f, np.float32); k = nv * 3; P = (len(a) // k - 1) // 2; X.append((a[:P * k].reshape(P, nv, 3), a[P * k:2 * P * k].reshape(P, nv, 3), a[-k:].reshape(nv, 3)))
F = np.array(rig['faces']).reshape(-1, 3)
def normals(S): N = np.zeros((nv, 3)); n = np.cross(S[F[:, 1]] - S[F[:, 0]], S[F[:, 2]] - S[F[:, 0]]); [np.add.at(N, F[:, i], n) for i in range(3)]; return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
S = X[0][2][use]; twin, off = halves(X[0][2]); L_ = (S[:, 0] > 0.01) & (twin >= 0) & (off < 0.004); rms = lambda a: np.sqrt((a ** 2).mean()) * 1000
for p in range(len(X[0][0])):
    N = normals(X[0][0][p])[use]
    for q in ['fore', 'upper arm', 'chest', 'waist', 'thigh', 'shin']:
        m = c == q; d = [x[0][p][use][m] - X[0][0][p][use][m] for x in X[1:]]; e = X[0][0][p][use][m] - X[0][1][p][use][m]
        if rms(np.linalg.norm(e, axis=1)) < 3: continue
        A = X[0][0][p][use]; h = m & L_; lr = A[h] - A[twin[h]] * [-1, 1, 1]
        print(p, f'{q:10s} correction {rms((e * N[m]).sum(1)):.1f} / {rms(np.linalg.norm(e, axis=1)):.1f} | left-right {rms((lr * N[h]).sum(1)):.1f} / {rms(np.linalg.norm(lr, axis=1)):.1f} | others:', '  '.join(f'{rms((x * N[m]).sum(1)):.1f} / {rms(np.linalg.norm(x, axis=1)):.1f}' for x in d))
