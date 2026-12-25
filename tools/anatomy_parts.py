"""Phase 3: pick the parts of BodyParts3D that the body needs.   python3 -I tools/human-body/anatomy_parts.py -> work/anatomy/parts.npz

BodyParts3D, (c) The Database Center for Life Science, CC BY 4.0: 2,234 surface parts of one man, millimetres, z up, facing -y.
Each kept part gets a layer and a plain name; left and right parts share the name. Vessels, nerves, airways inside the lungs and
the like are left out. Output: metres, +y up, +z front, as everything else here.
"""
import re, sys, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from raster import WORK

OUT = WORK / "anatomy"
VERTEBRAE = {n: f"{r}{i + 1}" for r, names in (("C", "atlas axis third fourth fifth sixth seventh"), ("T", "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth"),
             ("L", "first second third fourth fifth")) for i, n in enumerate([w if w in ("atlas", "axis") else f"{w} {dict(C='cervical', T='thoracic', L='lumbar')[r]} vertebra" for w in names.split()])}
SKULL = "frontal bone|occipital bone|parietal bone|temporal bone|sphenoid bone|ethmoid|maxilla|zygomatic bone|nasal bone|lacrimal bone|palatine bone|vomer|inferior nasal concha"
BONE = [("skull", SKULL), ("mandible", "mandible"), ("teeth", ".*tooth"), ("hyoid", "hyoid bone"), ("sternum", "manubrium|body of sternum|xiphoid process"), ("sacrum", "sacrum|coccyx"),
        (r"\g<0>", "clavicle|scapula|humerus|radius|ulna|hip bone|femur|patella|tibia|fibula|talus|calcaneus|(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth) rib"),
        ("carpals", "scaphoid|lunate|triquetral|pisiform|trapezium|trapezoid|capitate|hamate"), ("tarsals", "navicular bone.*|cuboid bone|.*cuneiform bone"),
        (r"\g<0>", ".*metacarpal bone|.*metatarsal bone|.*phalanx of.*"), ("sesamoids", "sesamoid bone.*")]
CARTILAGE = [("rib cartilage", ".*costal cartilage"), ("disc", "intervertebral disk.*"), ("larynx", "thyroid cartilage|cricoid cartilage|arytenoid cartilage"), ("nose cartilage", "major alar cartilage|septal nasal cartilage|lateral nasal cartilage")]
ORGAN = [("brain", ".*(gyrus|occipital lobe|parietal lobule|insula|precuneus|cuneus|white matter of .*|cerebellum|pons|midbrain|medulla oblongata|thalamus|putamen|caudate nucleus|globus pallidus|corpus callosum|hippocampus|amygdala|internal capsule|lateral ventricle|third ventricle|fourth ventricle|peduncle of midbrain|hypothalamus)"),
         ("heart", "wall of (atrium|ventricle)|cavity of (atrium|ventricle)"), ("liver", "hepatovenous segment.*|caudate lobe of liver"), ("stomach", "stomach"), ("spleen", "spleen"), ("pancreas", "parenchyma of pancreas|pancreas"),
         ("kidney", "kidney"), ("adrenal", "adrenal gland"), ("small bowel", "duodenum|.*part of (jejunum|ileum)|ileocecal junction"), ("large bowel", "ascending colon|transverse colon|descending colon|rectum|appendix|.*cecum"),
         ("bladder", "urinary bladder"), ("prostate", "prostate|seminal vesicle"), ("gullet", "esophagus"), ("windpipe", "trachea"), ("gallbladder", "gallbladder"),
         ("thymus", "lobe of thymus"), ("eye", "sclera|vitreous body|cornea|anterior chamber.*|lens"), ("tongue", "tongue")]
MUSCLE = {  # plain names; heads of one muscle are kept apart only where they are far apart
    "pectoralis major": ".*pectoralis major", "pectoralis minor": "pectoralis minor", "deltoid": ".*deltoid", "trapezius": ".*trapezius", "rhomboids": "rhomboid (major|minor)", "biceps brachii": ".*biceps brachii",
    "triceps brachii": ".*triceps brachii|anconeus", "biceps femoris long": "long head of biceps femoris", "biceps femoris short": "short head of biceps femoris", "gastrocnemius medial": "medial head of gastrocnemius",
    "gastrocnemius lateral": "lateral head of gastrocnemius", "flexor carpi ulnaris": ".*flexor carpi ulnaris", "pronator teres": ".*pronator teres", "calf tendon": "calcaneal tendon", "adductor magnus": "adductor (magnus|minimus)",
    "extensor carpi radialis": "extensor carpi radialis (longus|brevis)", "fibularis": "fibularis (longus|brevis|tertius)", "erector spinae": "(iliocostalis|longissimus|spinalis|semispinalis) .*|spinalis|.*rotator.*|.*interspinal.*|.*intertransvers.*",
    "splenius": "splenius .*", "scalenes": "scalenus .*", "neck deep": "longus (capitis|colli)|.*longus colli|rectus capitis .*|obliquus capitis .*", "neck front": "sternohyoid|sternothyroid|thyrohyoid|omohyoid|digastric|mylohyoid|geniohyoid|stylohyoid|genioglossus|hyoglossus",
    "throat": ".*pharyngeal constrictor|stylopharyngeus|palatopharyngeus", "intercostals": ".*intercostal muscle|.*levatores costarum.*|transversus thoracis", "serratus posterior": "serratus posterior .*",
    "hip rotators": "piriformis|obturator (internus|externus)|gemellus .*|quadratus femoris", "pelvic floor": "coccygeus|iliococcygeus|pubococcygeus|puborectalis|external anal sphincter",
    "hand": ".*(of hand|pollicis brevis|adductor pollicis|opponens pollicis|lumbricals? of .*hand|interossei of .*hand)|(abductor|flexor|opponens) digiti minimi.*hand",
    "foot": "abductor hallucis|.*flexor hallucis brevis|.*adductor hallucis|flexor digitorum brevis|flexor accessorius|extensor hallucis brevis|extensor digitorum brevis|.*lumbrical of .*foot|.*interosse.*foot|(abductor|flexor|opponens) digiti minimi.*foot",
    "calf deep": "flexor digitorum longus|flexor hallucis longus|popliteus|plantaris", "toe extensors": "extensor digitorum longus|extensor hallucis longus", "wrist extensors": "extensor (carpi ulnaris|digitorum|digiti minimi|indicis)",
    "thumb long": "abductor pollicis longus|extensor pollicis (longus|brevis)|flexor pollicis longus"}
for n in ("latissimus dorsi|subscapularis|supraspinatus|teres major|teres minor|coracobrachialis|brachialis|brachioradialis|supinator|pronator quadratus|palmaris longus|flexor carpi radialis|flexor digitorum profundus|flexor digitorum superficialis|"
          "serratus anterior|subclavius|levator scapulae|sternocleidomastoid|platysma|external oblique|diaphragm|psoas major|iliacus|gluteus maximus|gluteus medius|gluteus minimus|tensor fasciae latae|iliotibial tract|sartorius|"
          "rectus femoris|vastus lateralis|vastus medialis|vastus intermedius|gracilis|pectineus|adductor longus|adductor brevis|semimembranosus|semitendinosus|soleus|tibialis anterior|tibialis posterior").split("|"):
    MUSCLE[n] = n
MUSCLE["infraspinatus"] = "infraspinatus muscle"; MUSCLE["linea alba"] = "linea alba"
TREE = [("bronchial tree", ".*(bronch|basal segmental|apical segmental|superior segmental|pulmonary).*")]
VESSEL = [("great vessels", "ascending aorta|arch of aorta|descending( thoracic)? aorta|thoracic aorta|abdominal aorta|femoral (artery|vein)|popliteal (artery|vein)|external iliac (artery|vein)|brachiocephalic vein|inferior vena cava|superior vena cava|pulmonary trunk|.*common iliac (artery|vein)")]


def classify(name):
    n = name.lower().strip()
    side = 1 if re.search(r"\bleft\b", n) else -1 if re.search(r"\bright\b", n) else 0
    n = re.sub(r"\s+", " ", re.sub(r"\b(left|right)\b", "", n)).strip()
    if re.search(r"(?<!hepato)venous|artery|vein", n) and not any(re.fullmatch(pat, n) for _, pat in VESSEL):
        return None
    if n in VERTEBRAE:
        return "bone", VERTEBRAE[n], 0
    for layer, table in (("bone", BONE), ("cartilage", CARTILAGE), ("organ", ORGAN), ("muscle", [(k, v) for k, v in MUSCLE.items()]), ("vessel", VESSEL), ("tree", TREE)):
        for label, pat in table:
            if re.fullmatch(pat, n):
                return layer, (n if label == r"\g<0>" else label), side
    return ("skin", "skin", 0) if n == "skin" else None


def obj(text):
    v, f = [], []
    for l in text.splitlines():
        if l.startswith("v "):
            v.append(l.split()[1:4])
        elif l.startswith("f "):
            i = [int(x.split("/")[0]) - 1 for x in l.split()[1:]]
            f += [(i[0], i[k], i[k + 1]) for k in range(1, len(i) - 1)]
    V = np.array(v, np.float32) / 1000
    return np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1), np.array(f, np.int32)


def main():
    OUT.mkdir(exist_ok=True)
    z = zipfile.ZipFile(WORK / "bp3d/isa_BP3D_4.0_obj_99.zip")
    out, table, dropped = {}, [], []
    for i in z.infolist():
        if not i.filename.endswith(".obj"):
            continue
        head = z.open(i).read(1400).decode("utf8", "replace")
        name = (re.search(r"English name *: *(.*)", head) or ["", ""])[1].strip()
        e = Path(i.filename).stem
        name = {"FJ1451": "External intercostal muscle", "FJ1454": "Innermost intercostal muscle", "FJ1455": "Internal intercostal muscle", "FJ1525": "Thoracic rotator", "FJ1543": "Spinalis"}.get(e, name)
        c = classify(name)
        if not c:
            dropped.append((name, float((re.search(r"Volume[^:]*: *([\d.]+)", head) or [0, 0])[1])))
            continue
        V, F = obj(z.read(i).decode("utf8", "replace"))
        if c[2]:  # the archive swaps left and right in one part, so position decides
            c = (*c[:2], 1 if V[:, 0].mean() > 0 else -1)
        k = len(table); out[f"v{k}"], out[f"f{k}"] = V, F
        table.append((e, *c, name))
    np.savez_compressed(OUT / "parts.npz", table=np.array([list(map(str, t)) for t in table]), **out)
    nv = sum(len(out[f"v{k}"]) for k in range(len(table)))
    print(f"kept {len(table)} parts, {nv} vertices, {(OUT / 'parts.npz').stat().st_size / 1e6:.0f} MB")
    for layer in ("bone", "cartilage", "muscle", "organ", "vessel", "tree", "skin"):
        print(layer, len({t[2] for t in table if t[1] == layer}), "names:", ", ".join(sorted({t[2] for t in table if t[1] == layer})))
    print("largest dropped:", sorted(dropped, key=lambda x: -x[1])[:60])


if __name__ == "__main__":
    main()
