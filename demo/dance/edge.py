"""How far the skin pulls the top edge and the straps of the dress apart in the dance, before anything is simulated.  python3 -I edge.py"""
import os, struct, numpy as np
b = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out/scene.bin'), 'rb'); D = {}
while len(h := b.read(36)) == 36:
    t, n = struct.unpack('<iq', h[24:36]); D[h[:24].split(b'\0')[0].decode()] = b.read(n * 4)
f = lambda k, *s: np.frombuffer(D[k], '<f4').reshape(*s); i = lambda k, *s: np.frombuffer(D[k], '<i4').reshape(*s)
S, held, corner, place, E, R = f('skinRest', -1, 3), i('held', -1), i('heldCorner', -1, 3), f('heldPlace', -1, 6), i('clothEdges', -1, 2), f('clothRest', -1, 3)
nb = int(f('bones', -1)[0]) if f('bones', -1)[0] >= 1 else int(i('bones', -1)[0]); K = f('keys', -1, nb, 3, 4); rate, start = f('keyRate', -1)[0], f('keyStart', -1)[0]
v = np.unique(corner); at = np.searchsorted(v, corner); bone, w = i('skinBone', -1, 4)[v], f('skinWeight', -1, 4)[v]; P = np.c_[S[v], np.ones(len(v))]
where = -np.ones(len(R), int); where[held] = np.arange(len(held)); e = E[(where[E] >= 0).all(1)]; L0 = np.linalg.norm(R[e[:, 0]] - R[e[:, 1]], axis=1); unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True); worst = []
for k in range(0, len(K), 6):
    x = np.einsum('vb,vbij,vj->vi', w, K[k][bone], P); p, q, r = x[at[:, 0]], x[at[:, 1]], x[at[:, 2]]; X = unit(q - p); Z = unit(np.cross(q - p, r - p)); Y = np.cross(Z, X)
    y = sum(place[:, j:j + 1] * a for j, a in enumerate((p, q, r, X, Y, Z))); s = np.linalg.norm(y[where[e[:, 0]]] - y[where[e[:, 1]]], axis=1) / L0; j = s.argmax(); worst.append((s[j], start + k / rate, tuple(e[j]), (s > 1.4).sum()))
m = max(worst); print('most stretched piece of the edge: x%.2f at %.2f s, points %s; at most %d of %d pieces above x1.4' % (m[0], m[1], m[2], max(a[3] for a in worst), len(e)))
