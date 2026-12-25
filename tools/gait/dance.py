"""How fast real dancers turn each part of the body, from the salsa recordings of the CMU set (subjects 60 and 61).

  python3 -I dance.py <cmu-mocap folder> [out.json]

Turning speed of each part against the one it hangs from (dancers spin, so speeds in the room say little), degrees per second, after a 12 Hz low-pass (the files jitter): median, 99th
percentile, and the peak a dancer reaches in a take (median over takes of each take's highest value).
"""
import json, sys, importlib.util
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt

spec = importlib.util.spec_from_file_location('cmu', Path(__file__).with_name('cmu.py')); cmu = importlib.util.module_from_spec(spec); spec.loader.exec_module(cmu)
PARTS = {'chest': [('Spine1', 'Hips')], 'head': [('Head', 'Spine1')], 'upper arm': [('LeftArm', 'Spine1'), ('RightArm', 'Spine1')], 'forearm': [('LeftForeArm', 'LeftArm'), ('RightForeArm', 'RightArm')],
  'thigh': [('LeftUpLeg', 'Hips'), ('RightUpLeg', 'Hips')], 'calf': [('LeftLeg', 'LeftUpLeg'), ('RightLeg', 'RightUpLeg')], 'foot': [('LeftFoot', 'LeftLeg'), ('RightFoot', 'RightLeg')]}  # each against the part it hangs from


def take(path):
    turned, place, dt = cmu.poses(path); b, a = butter(2, 12 * 2 * dt); out = {}
    for part, names in PARTS.items():
        v = []
        for n, base in names:
            q = (turned[base].inv() * turned[n]).as_quat(); q *= np.where(np.cumprod(np.sign(np.concatenate([[1], (q[1:] * q[:-1]).sum(1)])) + 0.0) < 0, -1, 1)[:, None]
            q = filtfilt(b, a, q, axis=0); r = cmu.R.from_quat(q); v.append(np.degrees((r[2:] * r[:-2].inv()).magnitude()) / (2 * dt))
        out[part] = np.concatenate(v)
    h = place['Hips']; return path.name, len(h) * dt, out


if __name__ == '__main__':
    files = sorted(p for p in Path(sys.argv[1]).rglob('*.bvh') if p.name[:3] in ('60_', '61_'))
    with Pool(4) as pool: takes = pool.map(take, files)
    print(len(takes), 'takes,', round(sum(t[1] for t in takes)), 's'); res = {}
    for part in PARTS:
        v = np.concatenate([t[2][part] for t in takes]); res[part] = {'median': round(float(np.median(v))), 'p99': round(float(np.percentile(v, 99))), 'peak': round(float(np.median([t[2][part].max() for t in takes])))}
        print(f"{part:10s} median {res[part]['median']:5d}  p99 {res[part]['p99']:5d}  peak {res[part]['peak']:5d} deg/s")
    if len(sys.argv) > 2: Path(sys.argv[2]).write_text(json.dumps(res))
