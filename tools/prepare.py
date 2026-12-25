"""Checks the downloaded model files and unpacks MHR (see README.md for what to download).  python3 -I tools/human-body/prepare.py

MHR's pose correctives are 660 MB of floats, 98 % of them zero, so they are stored as a 22 MB sparse matrix instead.
"""

import hashlib
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy import sparse

from raster import WORK

SHA256 = {
    "gnm/gnm_body.npz": "262c7a3ff1a3b28926b3b251324a58c465eace7a8d1950c9da28f41db3556353",
    "mhr_lod1/mhr-assets-v1-lod1.zip": "2ce8cb91de90873ec80813a0c587344738496819ba3f09fefbc5393c40dc6e2e",
    "mhr_common/mhr-assets-v1-common.zip": "e8fa874ccdaa12a87ee830d5aac84581c68bde6dceb919836d75c39671c05724",
}
for name, want in SHA256.items():
    if hashlib.sha256((WORK / name).read_bytes()).hexdigest() != want:
        sys.exit(f"{name}: wrong checksum")
out = WORK / "mhr"
out.mkdir(exist_ok=True)
(out / "rig.npz").write_bytes(zipfile.ZipFile(WORK / "mhr_common/mhr-assets-v1-common.zip").read("rig.npz"))
with zipfile.ZipFile(WORK / "mhr_lod1/mhr-assets-v1-lod1.zip").open("lod1.npz") as f:
    z = zipfile.ZipFile(f)
    small = {n[:-4]: np.load(io.BytesIO(z.read(n))) for n in z.namelist() if not n.startswith("corrective")}
    np.savez(out / "lod1_small.npz", **small)
    with z.open("corrective_blendshapes.npy") as c:
        np.lib.format.read_magic(c)
        shape, _, dtype = np.lib.format.read_array_header_1_0(c)
        rows = []
        for i in range(0, shape[0], 150):
            n = min(150, shape[0] - i)
            b = np.frombuffer(c.read(n * shape[1] * 3 * dtype.itemsize), dtype).reshape(n, -1)
            rows.append(sparse.csr_matrix(np.where(np.abs(b) > 1e-5, b, 0)))  # 1e-5 cm
sparse.save_npz(out / "correctives_sparse.npz", sparse.vstack(rows).tocsr(), compressed=False)
print("ready:", *sorted(p.name for p in out.iterdir()))
