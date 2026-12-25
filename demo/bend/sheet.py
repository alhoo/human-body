"""Pictures of saved poses, plain skinning above, solved below: python3 sheet.py out/b.bin out/b.png yaw centre_y span [poses...]"""
import json, sys
from pathlib import Path
import numpy as np
here = Path(__file__).resolve().parent; sys.path.insert(0, str(here.parents[2] / "tools/human-body"))
from raster import save, sheet, view
path, out, yaw, cy, span = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]); model = here.parent / "model"
F = np.fromfile(model / "faces.bin", np.uint16 if json.load(open(model / "model.json"))["indexBytes"] == 2 else np.uint32).reshape(-1, 3).astype(np.int64)
names = json.load(open(path + ".json"))["names"]; A = np.fromfile(path, np.float32).reshape(len(names), -1, 3).astype(float); B = np.fromfile(path + ".lbs", np.float32).reshape(A.shape).astype(float)
pick = [i for i, n in enumerate(names) if i and (len(sys.argv) < 7 or any(q in n for q in sys.argv[6:]))]; cx = float(__import__("os").environ.get("CX", 0)); size = (330, 460)
save(out, sheet([[view(P[i], F, yaw=yaw, size=size, centre=(cx, cy, 0), span=span) for i in pick] for P in (B, A)])); print([names[i] for i in pick])
