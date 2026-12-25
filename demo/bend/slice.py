"""Cuts through a bent joint: plain skinning (grey) and solved (red). python3 slice.py out/e.bin joint out.png"""
import json, sys
import numpy as np
import struct, zlib
from pathlib import Path
path, joint, out = sys.argv[1:4]; model = Path(__file__).parent.parent / "model"
F = np.fromfile(model / "faces.bin", np.uint16 if json.load(open(model / "model.json"))["indexBytes"] == 2 else np.uint32).reshape(-1, 3).astype(int)
names = json.load(open(path + ".json"))["names"]; A = np.fromfile(path, np.float32).reshape(len(names), -1, 3); B = np.fromfile(path + ".lbs", np.float32).reshape(A.shape); rig = json.load(open(model / "rig.json"))
info = json.load(open(path + ".json"))
def cut(P, o, n):
    d = (P - o) @ n; s = d[F]; keep = (s.min(1) < 0) & (s.max(1) > 0); f, s = F[keep], s[keep]; seg = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        c = s[:, i] * s[:, j] < 0; t = np.where(c, s[:, i] / np.where(c, s[:, i] - s[:, j], 1), np.nan)[:, None]; seg.append(P[f[:, i]] * (1 - t) + P[f[:, j]] * t)
    seg = np.stack(seg, 1); return np.array([q[~np.isnan(q[:, 0])][:2] for q in seg])
Z = 2.6; W = 640; k = len(names) - 1; img = np.full((W, W * k, 3), 255, np.uint8)
def line(p, q, col, w=1):
    n = int(max(abs(q[0] - p[0]), abs(q[1] - p[1]))) + 2; t = np.linspace(0, 1, n)[:, None]; x = np.round(np.array(p) * (1 - t) + np.array(q) * t).astype(int)
    for dx in range(w):
        for dy in range(w):
            a, b = x[:, 1] + dy, x[:, 0] + dx; ok = (a >= 0) & (a < W) & (b >= 0) & (b < W * k); img[a[ok], b[ok]] = col
for i in range(k):
    a, c, b = np.array(info["joints"][i + 1][joint]); e1 = (a - c) / np.linalg.norm(a - c); n = np.cross(e1, b - c); n = n / np.linalg.norm(n) if np.linalg.norm(n) > 1e-3 else np.array([1., 0, 0]); e2 = np.cross(n, e1)
    px = lambda q: (W * i + W * 0.45 + (q - c) @ e1 * 1000 * Z, W * 0.55 - (q - c) @ e2 * 1000 * Z)
    for P, col, w in ((B[i + 1], (170, 170, 170), 2), (A[i + 1], (200, 20, 40), 2)):
        for q in cut(P, c, n):
            s, t = px(q[0]), px(q[1])
            if all(W * i < x[0] < W * (i + 1) for x in (s, t)): line(s, t, col, w)
    line(px(a), px(c), (90, 90, 200)); line(px(c), px(b), (90, 90, 200))
raw = b"".join(b"\0" + img[y].tobytes() for y in range(W)); chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
open(out, "wb").write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W * k, W, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
