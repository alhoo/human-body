"""Review stills without a browser: shaded orthographic renders written as PNG."""

import ctypes
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"


def _lib():
    so, src = WORK / "raster.dylib", HERE / "raster.c"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["cc", "-O3", "-shared", "-o", str(so), str(src), "-lm"], check=True)
    return ctypes.CDLL(str(so))


_draw = None


def normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    out = np.zeros_like(V)
    for k in range(3):
        for c in range(3):
            out[:, c] += np.bincount(F[:, k], n[:, c], len(V))
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def view(V, F, yaw=0.0, size=(300, 700), centre=(0, 0.88, 0), span=1.9, colour=(0.62, 0.60, 0.58), marks=(), mark_r=0.008):
    """Render metres, y up, +z front. `span` is the height of the frame in metres. `marks`: (point, rgb)."""
    global _draw
    if _draw is None:
        _draw = _lib().draw
    w, h = size
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    img = np.full((h, w, 3), 246, np.uint8)
    zb = np.full((h, w), -1e9, np.float32)

    def put(V, F, col):
        P = (V - np.asarray(centre)) @ R.T
        N = (normals(V, F) @ R.T).astype(np.float32)
        S = np.stack([w / 2 + P[:, 0] * h / span, h / 2 - P[:, 1] * h / span, P[:, 2]], 1).astype(np.float32)
        C = np.broadcast_to(np.asarray(col, np.float32), V.shape).astype(np.float32).copy()
        F = np.ascontiguousarray(F, np.int32)
        ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        S, N, C = map(np.ascontiguousarray, (S, N, C))
        _draw(ptr(S), ptr(N), ptr(C), ptr(F), len(F), w, h, ptr(zb), ptr(img))

    put(np.asarray(V, float), np.asarray(F), colour)
    for p, col in marks:  # small octahedra pushed towards the viewer so that they are never hidden
        o = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float) * mark_r
        f = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
        put(np.asarray(p, float) + R.T @ np.array([0, 0, 0.5]) + o, f, col)
    return img


def sheet(rows, gap=6):
    """rows: list of lists of images. Returns one image."""
    out = []
    for r in rows:
        h = max(i.shape[0] for i in r)
        cells = []
        for i in r:
            c = np.full((h, i.shape[1] + gap, 3), 255, np.uint8)
            c[: i.shape[0], : i.shape[1]] = i
            cells.append(c)
        out.append(np.concatenate(cells, 1))
    w = max(r.shape[1] for r in out)
    full = []
    for r in out:
        c = np.full((r.shape[0] + gap, w, 3), 255, np.uint8)
        c[: r.shape[0], : r.shape[1]] = r
        full.append(c)
    return np.concatenate(full, 0)


def save(path, img):
    h, w = img.shape[:2]
    raw = np.concatenate([np.zeros((h, 1), np.uint8), img.reshape(h, -1)], 1).tobytes()
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
