"""Phase 3: write the anatomy for the browser.   python3 -I tools/human-body/anatomy_export.py male|female
-> experiments/human-body/model/anatomy-<sex>.json, .bin

What the browser needs to put this anatomy into any person (experiments/human-body/anatomy.js):
  the surface network, its tissues, and how each vertex follows the skeleton;
  points of the skin from which the lean frame is spread inwards;
  a lattice that hands the thickness of the fat under the skin on to the muscles and the belly, soft tissue giving way before organs.
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.spatial import cKDTree
from anatomy_fit import OUT
from anatomy_solid import H, Space
from anatomy_warp import LEAN, bone_joint, spread
from bodies import R, SymmetricGNM
from export import OUT as MODEL, kept
from raster import normals

STEP = 0.012
# where the scanner's regions end: arms medial of the joint centre, legs on a line from the crotch across the femoral necks. Set so that
# arms and legs weigh about what the scans say for people of the same size.
SOCKET, NECK = 0.07, (0.02, 0.01)
SPINE = [f"{r}{i}" for r, k in (("C", 7), ("T", 12), ("L", 5)) for i in range(1, k + 1)]
RIBS = {f"{x} rib": f"T{i + 1}" for i, x in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split())}
# how firmly a tissue resists being stretched, relative to muscle
FIRM = {"organ": 50, "vessel": 5, "muscle": 1, "loose tissue": 0.4, "belly fat": 0.08, "lung": 3}
# tissues whose size is set by the person's build, not by the room that the fat leaves
SIZED = ["liver", "heart", "spleen", "kidney", "pancreas", "small bowel", "large bowel", "stomach", "bladder", "uterus", "rectus abdominis", "abdominal wall"]
step = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def main(sex):
    t0 = time.time(); say = lambda *a: print(f"{time.time() - t0:4.0f} s", sex, *a, flush=True)
    b = SymmetricGNM(); keep, F, *_ = kept(b); F = np.searchsorted(keep, F); t = np.load(OUT / f"{sex}.npz"); S, J = t["V"][keep].astype(float), t["J"].astype(float); jid = b.jid; reg = b.region[keep]
    m = np.load(OUT / f"{sex}_map.npz"); V, T, AB = m["V"].astype(float), m["T"], m["AB"]; names, layer = [str(x) for x in m["names"]], [str(x) for x in m["layer"]]; bony = [i for i, l in enumerate(layer) if l == "bone"]
    real = b.skin[keep]; tree = cKDTree(S[real]); real = np.nonzero(real)[0]
    # ---- order: tissues in blocks of triangles that separate the same pair
    o = np.lexsort((AB[:, 1], AB[:, 0])); T, AB = T[o], AB[o]; key = AB[:, 0].astype(int) * 256 + AB[:, 1]; cut = np.r_[0, np.nonzero(np.diff(key))[0] + 1, len(key)]; pairs = [[int(AB[a, 0]), int(AB[a, 1]), int(a), int(c - a)] for a, c in zip(cut[:-1], cut[1:])]
    seen = np.full(len(V), -1); q = np.unique(T.ravel(), return_index=True); order = q[0][np.argsort(q[1])]; seen[order] = np.arange(len(order)); V, T = V[order], seen[T]; n = len(V)
    on = np.zeros((n, len(names)), bool)
    for k in range(3): on[T[:, k], AB[:, 0]] = True; on[T[:, k], AB[:, 1]] = True
    say(n, "vertices", len(T), "triangles", len(pairs), "pairs")
    # ---- what each vertex follows
    ctrl = [f"#{i}" for i in range(b.W.shape[0])]; extra = [f"{s}_{x}" for s in ("left", "right") for x in ("humerus", "femur", "tibia", "ulna", "hand", "radius", "scapula", "clavicle", "patella")] + SPINE + ["sternum", "head", "hips"]
    bones = ctrl + extra; at = {x: i for i, x in enumerate(bones)}
    def own(l, s):
        """The bone that carries a rigid part."""
        x = names[l]; p = "left_" if s > 0 else "right_"
        if x in SPINE: return at[x]
        if x == "sternum": return at["sternum"]
        if x in ("skull", "teeth", "mandible", "hyoid"): return at["head"]
        if x in ("hip bone", "sacrum"): return at["hips"]
        for y in ("humerus", "femur", "ulna", "radius", "scapula", "clavicle", "patella"):
            if x == y: return at[p + y]
        if x in ("tibia", "fibula"): return at[p + "tibia"]
        j = bone_joint(x, s); return at[p + "hand"] if j.endswith("_hand") else jid[j]
    rigid = np.full(n, -1); second = np.full(n, -1); mix = np.zeros(n); sd = np.where(V[:, 0] >= 0, 1, -1)
    for l in bony:
        i = np.nonzero(on[:, l])[0]
        if not len(i): continue
        if names[l] in RIBS:  # hinged at the spine, carried by the breastbone in front
            z = V[i, 2]; k = int(names[l] in list(RIBS)[:10]); rigid[i] = at[RIBS[names[l]]]; second[i] = at["sternum"]; mix[i] = step(z, z.min() + 0.015, z.max()) * (1 if k else 0); continue
        for s in (1, -1):
            j = i[sd[i] == s]
            if len(j): rigid[j] = own(l, s)
    # bones in contact share no vertex any more; a joint's own vertices belong to the bone they touch
    W = np.zeros((n, len(bones)), np.float32); hard = np.nonzero(rigid >= 0)[0]; W[hard, rigid[hard]] = 1 - mix[hard]; two = hard[mix[hard] > 0]; W[two, second[two]] += mix[two]
    d, i = tree.query(V, k=14, workers=-1); w = 1 / (d + 0.004) ** 2; w /= w.sum(1, keepdims=True); WS = b.W[:, keep].T.astype(np.float32); soft = np.nonzero(rigid < 0)[0]
    sk = np.zeros((len(soft), WS.shape[1]), np.float32)
    for k in range(14): sk += w[soft, k:k + 1] * WS[real[i[soft, k]]]
    bt = cKDTree(V[hard]); db, ib = bt.query(V[soft], k=8, workers=-1); wb = 1 / (db + 0.001) ** 2; wb /= wb.sum(1, keepdims=True); BW = np.zeros((len(soft), len(bones)), np.float32)
    for k in range(8): BW += wb[:, k:k + 1] * W[hard[ib[:, k]]]
    f = db[:, 0] / (db[:, 0] + d[soft, 0]); f = step(f, 0.0, 0.9)[:, None]; BW *= 1 - f; BW[:, : WS.shape[1]] += f * sk; W[soft] = BW
    top = np.argsort(-W, 1)[:, :4]; tw = np.take_along_axis(W, top, 1); tw /= tw.sum(1, keepdims=True); lost = 1 - np.take_along_axis(W, top, 1).sum(1) / W.sum(1); q8 = np.floor(tw * 255 + 0.5).astype(int); q8[:, 0] += 255 - q8.sum(1); say("skin weights; dropped beyond four bones: mean %.3f, 99%% %.2f" % (lost.mean(), np.percentile(lost, 99)))
    # ---- lattice: region where fat thickness is solved (not hands, feet, head)
    dbone = np.zeros(n); dbone[soft] = db[:, 0]; give = step(dbone, 0.0005, 0.009)
    g = lambda x: J[jid[x]]; hip, arm, neck, head = g("left_leg"), g("left_arm"), g("neck"), g("head"); crotch = S[(np.abs(S[:, 0]) < 0.012) & (reg == R["torso"])][:, 1].min()
    def along(x, a, c):
        u = c - a; return (x - a) @ u / (u @ u)
    armj = np.isin(np.arange(b.W.shape[0]), [i for i, k in enumerate(b.ctrl) if any(q in b.jn[k] for q in ("_arm", "_elbow", "_hand"))]); aw = b.W[armj][:, keep].sum(0)
    def armness(x):
        """1 on the arm side of the scanner's cut through the shoulder joint, 0 on the trunk below the armpit."""
        d, i = tree.query(x, k=6, workers=-1); w = 1 / (d + 0.004) ** 2; a = (w * aw[real[i]]).sum(1) / w.sum(1); q = np.c_[np.abs(x[:, 0]), x[:, 1:]]; u = (g("left_elbow") - arm) / np.linalg.norm(g("left_elbow") - arm) + [1, 0, 0]; u /= np.linalg.norm(u)
        return (q - arm) @ u + SOCKET, np.maximum(a, 1 - step(np.linalg.norm(q - arm, axis=1), 0.05, 0.10))
    def regions(x):
        """Share of arm, leg, trunk, belly in the thickness of the fat at x; the rest keeps the thickness that the lean frame leaves."""
        y = x * [1, 1, 1]; y[:, 0] = np.abs(y[:, 0]); fa = along(y, g("left_elbow"), g("left_hand")); side, own_ = armness(x); isarm = step(side, -0.03, 0.03) * step(own_, 0.1, 0.5); armw = isarm * (1 - step(fa, 0.80, 0.98))
        slope = (hip[1] - NECK[1] - crotch) / (hip[0] + NECK[0]); h = (y[:, 1] - crotch - slope * y[:, 0]) / np.sqrt(1 + slope**2); leg = step(-h, -0.03, 0.03) * (1 - isarm); shin = along(y, g("left_knee"), g("left_foot")); legw = leg * (1 - step(shin, 0.82, 0.98))
        body = (1 - isarm) * (1 - leg); up = step(y[:, 1], neck[1] + 0.01, head[1] + 0.01); body = body * (1 - up); mid = g("spine_1")[2]
        crest = g("spine_1")[1]; belly = body * step(y[:, 2], mid - 0.05, mid + 0.005) * step(y[:, 1], crotch + 0.03, crotch + 0.08) * (1 - step(y[:, 1], arm[1] - 0.27, arm[1] - 0.17))
        w = np.stack([armw, legw, body - belly, belly], 1)
        if sex == "female":  # over the breast everything outside the chest muscle is breast and its fat
            c = S[reg == R["torso"]]; c = c[(c[:, 1] < arm[1] - 0.08) & (c[:, 1] > arm[1] - 0.26) & (c[:, 0] > 0.04)]; tip = c[c[:, 2].argmax()]; r = np.linalg.norm((y - tip) * [1, 1, 0.6], axis=1); w *= (1 - 0.95 * (1 - step(r, 0.055, 0.10)) * (y[:, 2] > mid))[:, None]
        return w
    lab = np.load(OUT / f"{sex}_solid.npz"); L = lab["L"]; sp = Space(J, jid, S); fat = np.nonzero(on[:, 0])[0]; TF = T[AB.min(1) == 0]; zone = regions(V).sum(1) > 1e-3
    lo = V[zone].min(0) - 2.5 * STEP; dim = np.ceil((V[zone].max(0) + 2.5 * STEP - lo) / STEP).astype(int) + 1; idx = lambda c: (c[:, 0] * dim[1] + c[:, 1]) * dim[2] + c[:, 2]; cell = lambda x: np.floor((x - lo) / STEP).astype(int)
    X = V[TF]; dense = np.concatenate([V[fat], X.mean(1), (X[:, 0] + X[:, 1]) / 2, (X[:, 1] + X[:, 2]) / 2, (X[:, 0] + X[:, 2]) / 2]); okd = regions(dense).sum(1) > 1e-3
    corner = np.array([[a, b_, c] for a in (0, 1) for b_ in (0, 1) for c in (0, 1)]); used = np.unique(idx((cell(V[zone])[:, None] + corner).reshape(-1, 3))); D = np.unique(idx((cell(dense[okd])[:, None] + corner).reshape(-1, 3)))
    pos = lambda k: np.stack(np.unravel_index(k, dim), 1) * STEP + lo
    # classes of tissue around each node
    k_ = np.array([FIRM.get(x, FIRM.get(l, 1)) for x, l in zip(names, layer)] + [1.0] * (256 - len(names))); isb = np.array([l in ("bone", "cartilage") for l in layer] + [False] * (256 - len(names)))
    lin = (np.arange(4) + 0.5) / 4 - 0.5; sub = np.array([[a, b_, c] for a in lin for b_ in lin for c in lin]) * STEP
    sized = [names.index(x) for x in SIZED if x in names]; ranks = np.full(256, -1); ranks[sized] = np.arange(len(sized))
    def look(k):
        x = pos(k); firm = np.zeros(len(x)); bone = np.zeros(len(x)); ins = np.zeros(len(x)); has = np.zeros((len(x), len(sized)), np.float32)
        for s in sub:
            q = np.clip(sp.to(x + s).astype(int), 0, np.array(L.shape) - 1); l = L[tuple(q.T)]; firm += np.log(k_[l]); bone += isb[l]; ins += l > 0; has[ranks[l] >= 0, ranks[l][ranks[l] >= 0]] += 1
        return np.exp(firm / len(sub)), bone / len(sub), ins / len(sub), has / len(sub)
    allk = np.unique(np.concatenate([used, D])); firm, bone, ins, _ = look(allk); outside = allk[ins < 0.5]; D = np.union1d(D, outside)
    # flood: interior nodes are the used ones that are not on the border; give them all their neighbours
    I = np.setdiff1d(allk, D); miss = []
    for ax in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        for s in (1, -1): miss.append(idx(np.stack(np.unravel_index(I, dim), 1) + s * np.array(ax)))
    more = np.setdiff1d(np.unique(np.concatenate(miss)), allk); D = np.union1d(D, more[look(more)[2] < 0.5]); I = np.union1d(I, np.setdiff1d(more, D)); nodes = np.concatenate([I, D]); firm, bone, ins, has = look(nodes); where = np.full(np.prod(dim), -1); where[nodes] = np.arange(len(nodes))
    nb = np.stack([where[idx(np.stack(np.unravel_index(I, dim), 1) + s * np.array(ax))] for ax in ((1, 0, 0), (0, 1, 0), (0, 0, 1)) for s in (1, -1)], 1); nb[nb < 0] = 65535; say("lattice", dim, len(I), "inner nodes", len(D), "border nodes; without a neighbour:", int((nb == 65535).sum()))
    assert len(nodes) < 65535
    # border nodes: the point of the muscle surface they stand for, the skin above it, and the region
    P = pos(D); dt = cKDTree(dense[okd]); y = dense[okd][dt.query(P, workers=-1)[1]]; ds, js = tree.query(y, k=3, workers=-1); ws = 1 / (ds + 0.0015) ** 2; ws /= ws.sum(1, keepdims=True); rw = regions(y); room = np.clip(0.7 * bt.query(y, workers=-1)[0], 0, 0.035)  # how far the muscle surface may sink before it meets bone
    # each vertex: its cell in the lattice
    c = cell(V); inz = np.zeros(n, bool); inz[zone] = True; c0 = np.full(n, 0xFFFF); fr = np.zeros((n, 3)); cells = np.unique(idx(c[zone])); cw = where[idx((np.stack(np.unravel_index(cells, dim), 1)[:, None] + corner).reshape(-1, 3))].reshape(-1, 8); assert (cw >= 0).all(); lut = np.full(np.prod(dim), -1); lut[cells] = np.arange(len(cells)); c0[zone] = lut[idx(c[zone])]; fr[zone] = (V[zone] - lo) / STEP - c[zone]; assert len(cells) < 65535
    # ---- points of the skin that carry the lean frame inwards
    weight = np.where(np.isin(reg[real], [R["l_hand"], R["r_hand"]]), 2.2, np.where(np.isin(reg[real], [R["l_foot"], R["r_foot"], R["head"]]), 1.6, 1.0)); cen = real[spread(S[real], 1000, weight)]
    # ---- parts of the body as a scanner divides them, for skin and muscle surface
    def part(x, fixed=True):
        """0 arm, 1 leg, 2 trunk, 3 head. With `fixed` false only what does not depend on the person: 0 may be arm, 2 may be leg or trunk, 3 head."""
        y = np.abs(x[:, 0]); d, i = tree.query(x, k=6, workers=-1); w = 1 / (d + 0.004) ** 2; own_ = (w * aw[real[i]]).sum(1) / w.sum(1); q = np.c_[y, x[:, 1:]]; may = (own_ > 0.3) | ((np.linalg.norm(q - arm, axis=1) < 0.17) & (x[:, 1] > arm[1] - 0.06))
        out = np.where(may, 0, 2); out[(out == 2) & (x[:, 1] > head[1] - 0.012)] = 3
        if fixed: slope = (hip[1] - NECK[1] - crotch) / (hip[0] + NECK[0]); out[(out == 0) & (armness(x)[0] < 0)] = 2; out[(out == 2) & (x[:, 1] < crotch + slope * y)] = 1
        return out
    skinT = F[b.skin[keep][F].all(1)]; ps, pf = part(S[skinT].mean(1), False), part(V[TF].mean(1), False)
    q = np.nonzero(L); vol = H**3 / sp.look(np.stack(q, 1))[:, 3] * 1e3; share = {}
    for x in ("loose tissue",):
        k = names.index(x); s = L[q] == k; p = part(sp.look(np.stack([a[s] for a in q], 1))[:, :3].astype(float)); share[x] = (np.bincount(p, vol[s], 4) / vol[s].sum()).round(4).tolist()
    # ---- write
    box = [V.min(0) - 0.001, V.max(0) + 0.001]; u16 = lambda x: np.round((x - box[0]) / (box[1] - box[0]) * 65535).clip(0, 65535).astype(np.uint16); a8 = lambda x: np.round(np.clip(x, 0, 1) * 255).astype(np.uint8); blocks, blob = {}, b""
    def add(name, a):
        nonlocal blob
        a = np.ascontiguousarray(a); blob += b"\0" * (-len(blob) % 4); blocks[name] = [len(blob), int(a.size), str(a.dtype)]; blob += a.tobytes()
    add("position", u16(V)); add("index", np.stack([T & 255, T >> 8 & 255, T >> 16], 2).astype(np.uint8)); add("boneIndex", top.astype(np.uint8)); add("boneShare", q8.astype(np.uint8)); add("give", a8(give)); add("cell", c0.astype(np.uint16)); add("frac", a8(fr)); add("cells", cw.astype(np.uint16))
    add("firm", np.round((np.log2(firm) + 4) * 25).clip(0, 255).astype(np.uint8)); add("bone", a8(bone)); add("near", nb.astype(np.uint16)); add("stuff", has.argmax(1).astype(np.uint8)); add("stuffShare", a8(has.max(1))); add("borderPoint", u16(y)); add("borderSkin", real[js].astype(np.uint16)); add("borderShare", a8(ws)); add("borderRegion", a8(rw)); add("borderRoom", np.round(room * 5000).astype(np.uint8))
    add("centre", cen.astype(np.uint16)); add("centreAt", S[cen].astype(np.float32)); add("skinPart", ps.astype(np.uint8)); add("skinFace", np.nonzero(b.skin[keep][F].all(1))[0].astype(np.uint32)); add("musclePart", pf.astype(np.uint8))
    dermis = {"head": 1.5, "torso": 2.1, "r_uparm": 1.4, "r_forearm": 1.3, "r_hand": 1.7, "r_thigh": 1.6, "r_shank": 1.5, "r_foot": 2.0}
    j = dict(socket=SOCKET, neck=NECK, sex=sex, lean=dict(zip(("height", "bmi", "age"), LEAN[sex])), box=[x.tolist() for x in box], tissues=[dict(name=x, layer=l, litres=round(float(v), 5)) for x, l, v in zip(names, layer, m["volume"])], pairs=pairs, bones=extra, controls=len(ctrl), joints=b.jn, jointsAt=J.round(5).tolist(),
             inner=len(I), regions=["arm", "leg", "trunk", "belly"], share=share, sized=sized, step=STEP, blocks=blocks)
    j["dermis"] = [dermis[x.replace("l_", "r_")] for x in R]; add("skinRegion", reg.astype(np.uint8))
    fatmodel = json.load(open(OUT / "fat.json")); j["fat"] = dict(columns=fatmodel["columns"], stature=fatmodel["stature"][int(sex == "female")], **fatmodel["sexes"][sex])
    (MODEL / f"anatomy-{sex}.json").write_text(json.dumps(j, separators=(",", ":"))); (MODEL / f"anatomy-{sex}.bin").write_bytes(blob); say("%.1f MB + %.0f kB" % (len(blob) / 1e6, (MODEL / f"anatomy-{sex}.json").stat().st_size / 1e3), {k: round(v[1] * np.dtype(v[2]).itemsize / 1e6, 2) for k, v in blocks.items() if v[1] > 2e5})


if __name__ == "__main__":
    main(sys.argv[1])
