"""Phase 3: the labelled voxels -> one surface network. Two tissues that touch share the triangles between them, so there is neither
overlap nor gap, and every tissue is closed.   python3 -I tools/human-body/anatomy_map.py male|female -> work/anatomy/<sex>_map.npz
"""
import ctypes, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from anatomy_fit import OUT
from anatomy_solid import H, Space, kept, lib, ptr
from bodies import SymmetricGNM


class Mesh(ctypes.Structure):
    _fields_ = [("V", ctypes.POINTER(ctypes.c_float)), ("T", ctypes.POINTER(ctypes.c_int)), ("AB", ctypes.POINTER(ctypes.c_ubyte)), ("nv", ctypes.c_int), ("nt", ctypes.c_int)]


def volumes(V, T, AB, n):
    """Litres of each label: every triangle counts for both sides."""
    a, b, c = (V[T[:, i]] for i in range(3)); q = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6 * 1e3
    return np.bincount(AB[:, 0], q, n) - np.bincount(AB[:, 1], q, n)


FUSED = {"teeth": "skull", "mandible": "skull"}  # bones that never move against each other here


def part_joints(L, names, layer):
    """Where two bones touch, a layer of joint tissue as thin as one voxel on each side, so that they can move apart later."""
    k = np.zeros(256, np.uint8)
    for i, (n, l) in enumerate(zip(names, layer)):
        if l == "bone": k[i] = names.index(FUSED.get(n, n))
    B = k[L]; hit = np.zeros(L.shape, bool)
    for ax in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3; a[ax], b[ax] = slice(1, None), slice(None, -1); a, b = tuple(a), tuple(b); m = (B[a] != B[b]) & (B[a] > 0) & (B[b] > 0); hit[a] |= m; hit[b] |= m
    L[hit] = names.index("joint"); return int(hit.sum())


def main(sex, tol=0.0006, size=0.02):
    t0 = time.time(); say = lambda *a: print(f"{time.time() - t0:4.0f} s", sex, *a, flush=True); C = lib(); C.nets.restype = ctypes.POINTER(Mesh)
    d = np.load(OUT / f"{sex}_solid.npz"); L = d["L"]; names, layer = [str(x) for x in d["names"]], [str(x) for x in d["layer"]]; t = np.load(OUT / f"{sex}.npz"); b = SymmetricGNM(); keep, *_ = kept(b); sp = Space(t["J"], b.jid, t["V"][keep].astype(float)); assert sp.n == L.shape
    names.append("joint"); layer.append("cartilage"); say(part_joints(L, names, layer), "voxels of joint tissue between bones")
    m = C.nets(ptr(L), *L.shape, 24); q = m.contents; V = np.ctypeslib.as_array(q.V, (q.nv, 3)).astype(float); T = np.ctypeslib.as_array(q.T, (q.nt, 3)).copy(); AB = np.ctypeslib.as_array(q.AB, (q.nt, 2)).copy(); C.drop(m)
    V = sp.back(V); say(len(V), "vertices", len(T), "triangles"); v0 = volumes(V, T, AB, 256); raw = np.bincount(L[L > 0], H**3 / sp.look(np.stack(np.nonzero(L), 1))[:, 3] * 1e3, 256)
    # small parts keep more detail: hands, feet, face
    f = np.min([k + (1 - k) * np.clip((np.linalg.norm(V - c, axis=1) - r) / 0.04, 0, 1) for (c, r, _), k in zip(sp.lens, (0.3, 0.5, 0.3, 0.5, 0.7))], axis=0); to = (tol * f).astype(np.float32); si = (size * (0.3 + 0.7 * f)).astype(np.float32); st = np.zeros(4, np.int32)
    n = C.simplify(ptr(V), len(V), ptr(T), ptr(AB), len(T), ptr(to), ptr(si), ptr(st)); T, AB = T[:n], AB[:n]; u, i = np.unique(T, return_inverse=True); V, T = V[u], i.reshape(-1, 3).astype(np.int32); say(len(V), "vertices", len(T), "triangles; collapses, refused for lines, links, flips:", st)
    v1 = volumes(V, T, AB, 256); k = [i for i, x in enumerate(names) if i and raw[i] > 0]; e0, e1 = v0[k] / raw[k] - 1, v1[k] / v0[k] - 1
    say("volume of the surfaces against the voxels: all tissues %+.2f%%, middle half %.1f%%..%.1f%%; after simplifying: middle half %.2f%%..%.2f%%, worst" % (100 * (v0[k].sum() / raw[k].sum() - 1), *np.percentile(100 * e0, [25, 75]), *np.percentile(100 * e1, [25, 75])), [(names[k[i]], round(100 * e1[i], 1)) for i in np.argsort(-np.abs(e1))[:6]])
    np.savez_compressed(OUT / f"{sex}_map.npz", V=V.astype(np.float32), T=T, AB=AB, names=np.array(names), layer=np.array(layer), volume=v1); say("saved")


if __name__ == "__main__":
    main(sys.argv[1])
