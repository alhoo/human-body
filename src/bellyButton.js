// ============================================================================
// Procedural Human Belly Button (Umbilicus) Generator for GNM Adult Bodies
// ============================================================================
//
// End-to-end architecture & pipeline integration:
//   1. DNA & Physiological Morphotype Decoder (`decodeBellyButton`, called from `dna.js`):
//      Maps deterministic person DNA + physiological traits — subcutaneous adiposity
//      (BMI, visceral fat, belly fat pad), age & dermal laxity, athletic tone
//      (strength + muscle definition), height, sex, and bilateral asymmetry — onto five
//      anatomical morphotypes (`vertical`, `hooded`, `round`, `horizontal`, `outie`)
//      and continuous metric shape parameters (all spatial dimensions in metres).
//
//   2. Bit-Exact Idempotent 3D Mesh Sculpting (`bellyButtonFrame`, `sculptBellyButton`,
//      called from `shape.js` during `buildBody` and `character.js` for fat-pad/navel overrides):
//      Reconstructs GNM's 25-vertex concentric umbilical rosette (`INNER_VERTS`, centered at
//      omphalion vertex 3964) purely from its 14 untouched outer boundary vertices (`RING4_VERTS`)
//      via precomputed 2D Thin-Plate Spline (TPS) weights and a 6-term quadratic abdominal dome fit.
//      Clamps excavation depth against real anteroposterior torso thickness (`maxSafeDepth`) so
//      lean cross-sections never fold skin or collide with internal fascia/muscle layers.
//
//   3. Crevice Occlusion, Skin Attributes & Sub-Pixel GLSL Micro-Anatomy
//      (`bellyButtonOcclusion` & `buildBellyButtonSkinData` in `character.js`;
//      `BELLY_BUTTON_SKIN_GLSL` injected into body `MeshPhysicalMaterial` in `faceLook.js`):
//      Bakes broad vertex-level cavity AO, attaches skin-anchored `navelCoord` & `navelMorph`
//      `vec4` attributes, shifts the cicatricial scar zone toward velvety matte / low-oil /
//      pore-free dermis, and evaluates C-infinity sub-millimetre hood creases, spiral mamelon
//      puckering striae, and age micro-creases in the fragment shader.
//
// Downstream topological couplings (do not break vertex semantics):
//   - `adornments.js` anchors navel piercings to topological umbilicus ring vertex `3965`
//     and superior hood vertex `3961`, adapting barbell geometry when `type === 'outie'`.
//   - `skinMarks.js` excludes the umbilical pit center (`OMPHALION_VERTEX`) so procedural
//     moles/nevi never spawn inside the navel cavity.
//   - `anatomy.js` / `section.js` (Phase 3 internal anatomy) slices axial rays directly
//     through `OMPHALION_VERTEX`; `maxSafeDepth` guarantees intact `air -> skin -> fat/muscle`
//     layering even at BMI 18.
//
// Critical maintainer invariants (enforced by `belly-button.test.mjs`):
//   - STRICT IDEMPOTENCE & LIVE RE-SCULPTING: `sculptBellyButton` must NEVER mutate any vertex
//     in `RING4_VERTS`, `DOME_ANCHORS`, `LUMBAR_OPP_VERTEX`, or the lateral left/right columns
//     of `LINEA_ALBA_ROWS`. Because every call rebuilds `INNER_VERTS` from those untouched
//     anchors, repeated calls or chained morphotype switches (`hooded -> outie -> vertical`)
//     produce bit-for-bit identical Float32 positions (`maxDiff === 0`).
//   - 47-GENE DNA CONTRACT & CHILD EXCLUSION: `decodeBellyButton` consumes zero extra DNA slots
//     (hashes existing `dna` / `person.shape` + `sex`) and MUST return `null` whenever
//     `person.shape` is falsy (under-18 child models do not use the adult umbilical pipeline).
//   - GLSL DELIMITER & DERIVATIVE RULES: `belly-button.test.mjs` runs a raw character scanner
//     over the compiled shader (counting `{`, `}`, `(`, `)` even inside GLSL comments!) and
//     verifies `fwidth( navC.xy )` appears before the early `nMask` return. See warning on
//     `BELLY_BUTTON_SKIN_GLSL` before editing shader comments or control flow.

// Total vertex count of the canonical adult GNM body mesh (positions buffer length = 32520 * 3).
const GNM_VERTICES = 32520;

// Topological center of the umbilicus (Ring 0 apex/floor on the anterior midline).
export const OMPHALION_VERTEX = 3964;

// Posterior midline spinous/lumbar vertex directly opposite `OMPHALION_VERTEX` at waist level;
// used by `bellyButtonFrame` to measure true anteroposterior torso thickness (`torsoDepth`).
const LUMBAR_OPP_VERTEX = 3364;

// Supported morphological classes: four recessed ("innie") aperture shapes plus protruding `'outie'`.
export const BELLY_BUTTON_TYPES = ['vertical', 'hooded', 'round', 'horizontal', 'outie'];

// 25-vertex concentric umbilical rosette sculpted in place by `sculptBellyButton`.
// GNM bilateral numbering convention: indices < 10000 lie on the midline or anatomical left (+east),
// while indices >= 13000 are their symmetric anatomical right (-east) counterparts.
// Each 8-vertex ring is ordered clockwise around the navel when viewed from the front
// (12 o'clock superior -> left/east -> 6 o'clock inferior -> right/west):
//   - Index 0     (Ring 0, 1 vert ): 3964 — omphalion center (fossa floor or outie button apex)
//   - Indices 1..8  (Ring 1, 8 verts): inner fossa wall / annular outie moat
//       3965 (12h, piercing lower anchor), 3962, 3963 (3h left), 3966,
//       3967 (6h), 13575, 13574 (9h right), 13573
//   - Indices 9..16 (Ring 2, 8 verts): aperture rim & overhanging superior hood lip
//       3973 (12h hood lip), 3971, 3970 (3h left rim), 3974,
//       3975 (6h inferior rim), 13580, 13577 (9h right rim), 13578
//   - Indices 17..24 (Ring 3, 8 verts): outer periumbilical cushion / hood transition
//       3961 (12h upper hood, piercing upper anchor), 3960, 3972, 3968,
//       3969 (6h), 13576, 13579, 13572
// NOTE: `INNER_VERTS` order is 1:1 coupled with `INNER_UV` and `TPS_WEIGHTS` rows.
const INNER_VERTS = [
  3964,
  3965, 3962, 3963, 3966, 3967, 13575, 13574, 13573,
  3973, 3971, 3970, 3974, 3975, 13580, 13577, 13578,
  3961, 3960, 3972, 3968, 3969, 13576, 13579, 13572,
];

// 14 untouched Ring 4 boundary vertices framing the umbilical rosette (~17–37 mm from center).
// These vertices form the immutable Dirichlet boundary for TPS interpolation and tangent-frame
// construction. NEVER modify their positions in `sculptBellyButton`, and NEVER reorder this array
// without updating both `RING4_UV` and the hardcoded slot lookups in `bellyButtonFrame`
// (`[0]=3402` inf-mid, `[2]=3404` sup-mid, `[5]=3577` left-lat, `[11]=13192` right-lat).
const RING4_VERTS = [
  3402, 3403, 3404, 3407, 3575, 3577, 3579, 3581,
  13041, 13043, 13190, 13192, 13194, 13196,
];

// 16 untouched convex abdominal wall anchors used to fit the smooth 6-term quadratic reference
// dome `h_quad(u, v)`. Intentionally omits superior midline vertex `3404` (which sits inside the
// base mesh's slight linea alba dip) and pairs it instead with flanking rectus vertices `3406` /
// `13042` so the fitted dome represents the true convex abdominal envelope over the navel.
const DOME_ANCHORS = [
  3400, 3402, 3403, 13041, 3575, 3577, 3579, 3581,
  13190, 13192, 13194, 13196, 3407, 13043, 3406, 13042,
];

// Supra-umbilical linea alba midline rows extending superiorly from just above Ring 4 toward
// the epigastrium. Each entry is `[midlineVert, leftRectusVert, rightRectusVert, rowWeight]`:
//   - `midlineVert` is recessed inward along `-out` on lean, athletic builds (`navel.lineaAlba`).
//   - `leftRectusVert` & `rightRectusVert` sit on the untouched medial rectus abdominis ridges
//     and provide an invariant chord reference so linea alba sculpting is also idempotent.
//   - `rowWeight` tapers the groove smoothly near Ring 4 (`0.82`) and upper abdomen (`0.34`).
const LINEA_ALBA_ROWS = [
  [3405, 3406, 13042, 0.82],
  [3408, 3409, 13044, 1.00],
  [3410, 3411, 13045, 0.90],
  [3412, 3413, 13046, 0.65],
  [3414, 3415, 13047, 0.34],
];

// Canonical bilaterally-symmetrized normalized 2D tangent coordinates `(u / sx, v / sy)` of
// `RING4_VERTS` (14 entries) and `INNER_VERTS` (25 entries) measured on the neutral GNM template,
// where `+u` points anatomically left (`+east`) and `+v` points superiorly (`+north`).
// Pre-computing TPS weights in this dimensionless template domain makes the interpolation scale-
// and stretch-invariant across arbitrary adult heights, waist girths, and belly fat-pad volumes.
const RING4_UV = [
  [0, -0.95025], [0.50027, -0.9044], [0, 1.04975], [0.46117, 1.10425],
  [1.01655, -0.81807], [1, -0.30638], [0.99215, 0.18621], [0.96188, 0.68864],
  [-0.50027, -0.9044], [-0.46117, 1.10425], [-1.01655, -0.81807], [-1, -0.30638],
  [-0.99215, 0.18621], [-0.96188, 0.68864],
];

const INNER_UV = [
  [0, -0.08039],
  [0, 0.05229], [0.11061, 0.04325], [0.12742, -0.0631], [0.1155, -0.18894],
  [0, -0.24401], [-0.1155, -0.18894], [-0.12742, -0.0631], [-0.11061, 0.04325],
  [0, 0.21034], [0.19567, 0.15316], [0.27022, -0.02694], [0.21087, -0.24549],
  [0, -0.41818], [-0.21087, -0.24549], [-0.27022, -0.02694], [-0.19567, 0.15316],
  [0, 0.52331], [0.42639, 0.47745], [0.54495, 0.05437], [0.46005, -0.40382],
  [0, -0.59398], [-0.46005, -0.40382], [-0.54495, 0.05437], [-0.42639, 0.47745],
];

const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const gauss = (x, s) => Math.exp(-0.5 * (x / s) ** 2);

/** Cubic Hermite C1 smoothstep mapping `[a, b] -> [0, 1]` with zero 1st derivative at endpoints. */
function smoothstep(a, b, x) {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Perlin quintic C2 smoothstep (`10 t^3 - 15 t^4 + 6 t^5`) mapping `[0, 1] -> [0, 1]`.
 * Zero 1st AND 2nd derivatives at both endpoints prevent specular curvature seams where the
 * sculpted umbilical rosette blends back into the untouched Ring 4 abdominal wall.
 */
function quintic01(x) {
  const t = clamp(x, 0, 1);
  return t * t * t * (10 + t * (-15 + 6 * t));
}

// Precompute the 25 x 14 2D Thin-Plate Spline (TPS) weight matrix mapping untouched `RING4_VERTS`
// boundary values directly to unsculpted rest positions/residuals of `INNER_VERTS`.
//
// Mathematical formulation:
//   Solves the (nb + 3) x (nb + 3) = 17 x 17 biharmonic TPS system:
//     [ K    P ] [ w ]   [ f_ring4 ]
//     [ P^T  0 ] [ a ] = [    0    ]
//   where `K_ij = phi(||x_i - x_j||^2)` with radial basis kernel `phi(r^2) = 0.5 * r^2 * ln(r^2)`
//   and `P_i = [1, x_i, y_i]` enforces exact affine (constant + linear) reproduction (`sum(w) === 1`).
//   Inverting `[K P; P^T 0]` once at module load via Gauss-Jordan elimination with partial pivoting
//   yields a fixed 14-element weight vector `w` per inner vertex, reducing runtime rosette base
//   reconstruction to 25 x 14 multiply-adds with zero allocations.
const TPS_WEIGHTS = (() => {
  const nb = RING4_UV.length, m = nb + 3;
  const phi = (r2) => (r2 > 1e-16 ? 0.5 * r2 * Math.log(r2) : 0);
  // Build augmented matrix [A | I] of size 17 x 34 for in-place Gauss-Jordan inversion.
  const aug = Array.from({ length: m }, (_, i) => {
    const row = new Float64Array(2 * m);
    if (i < nb) {
      const [xi, yi] = RING4_UV[i];
      for (let j = 0; j < nb; j++) {
        const [xj, yj] = RING4_UV[j];
        row[j] = phi((xi - xj) ** 2 + (yi - yj) ** 2);
      }
      row[nb] = 1;
      row[nb + 1] = xi;
      row[nb + 2] = yi;
    } else if (i === nb) {
      for (let j = 0; j < nb; j++) row[j] = 1;
    } else if (i === nb + 1) {
      for (let j = 0; j < nb; j++) row[j] = RING4_UV[j][0];
    } else {
      for (let j = 0; j < nb; j++) row[j] = RING4_UV[j][1];
    }
    row[m + i] = 1;
    return row;
  });

  // Gauss-Jordan elimination with column partial pivoting -> right half `aug[:, m..2m-1]` becomes A^-1.
  for (let c = 0; c < m; c++) {
    let piv = c;
    for (let r = c + 1; r < m; r++) {
      if (Math.abs(aug[r][c]) > Math.abs(aug[piv][c])) piv = r;
    }
    [aug[c], aug[piv]] = [aug[piv], aug[c]];
    const div = aug[c][c];
    for (let k = c; k < 2 * m; k++) aug[c][k] /= div;
    for (let r = 0; r < m; r++) {
      if (r === c) continue;
      const f = aug[r][c];
      for (let k = c; k < 2 * m; k++) aug[r][k] -= f * aug[c][k];
    }
  }

  // Evaluate `[phi(||x - x_j||^2), 1, x, y] * A^-1[:, 0..nb-1]` for each of the 25 inner vertices.
  // (Columns `nb..nb+2` of `A^-1` multiply the homogeneous zero constraints `[0, 0, 0]^T` and drop out.)
  return INNER_UV.map(([ix, iy]) => {
    const rhs = new Float64Array(m);
    for (let j = 0; j < nb; j++) {
      const [xj, yj] = RING4_UV[j];
      rhs[j] = phi((ix - xj) ** 2 + (iy - yj) ** 2);
    }
    rhs[nb] = 1;
    rhs[nb + 1] = ix;
    rhs[nb + 2] = iy;
    const w = new Float64Array(nb);
    for (let j = 0; j < nb; j++) {
      let s = 0;
      for (let k = 0; k < m; k++) s += rhs[k] * aug[k][m + j];
      w[j] = s;
    }
    return w;
  });
})();

/**
 * Derive a deterministic 32-bit unsigned seed from `dna` (or `person.shape` fallback) and `person.sex`.
 * Quantizing coefficients to 1/65536 fixed-point avoids cross-platform float drift while keeping the
 * 47-gene DNA vector schema completely unchanged.
 */
function hashSeed(person, dna) {
  let h = 0x6a09e667 >>> 0; // SHA-256 H0 fractional square-root initial state
  const src = Array.isArray(dna) || ArrayBuffer.isView(dna) ? dna : person?.shape;
  if (src) {
    for (let i = 0; i < src.length; i++) {
      // FNV-1a prime (16777619) mixed with 32-bit golden-ratio index stride (2654435761)
      h = Math.imul(h ^ (Math.round(src[i] * 65536) + i * 2654435761), 16777619) >>> 0;
    }
  }
  const tag = person?.sex === 'male' ? 0x517cc1b7 : 0x27d4eb2f;
  return (h ^ tag) >>> 0;
}

/** Fast, stateless Mulberry32 PRNG returning uniform floats in `[0, 1)`. */
function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Decode deterministic, physiologically calibrated belly button parameters for an adult `person`.
 * Returns `null` for under-18s / non-adult models (`person.shape === null`).
 *
 * All six PRNG draws (`u0..u5`) are consumed upfront in fixed order so overriding individual fields
 * (e.g. `{ type: 'hooded' }` or `{ tilt: 0 }`) never shifts downstream random draws for width,
 * height, depth, hood overhang, papilla prominence, or spiral chirality.
 *
 * Returned descriptor fields:
 *   - `type`      : `'vertical' | 'hooded' | 'round' | 'horizontal' | 'outie'`
 *   - `width`     : transverse aperture span in metres `[0.0072, 0.0230]`
 *   - `height`    : craniocaudal aperture span in metres `[0.0072, 0.0240]`
 *   - `depth`     : target fossa excavation (or outie moat) depth in metres `[0.0018, 0.0115]`
 *                   (subsequently clamped against `maxSafeDepth` during 3D sculpting)
 *   - `hood`      : superior cutaneous hood fold overhang & lip elevation `[0, 1.25]`
 *   - `papilla`   : central cicatricial mamelon / umbilical knot prominence `[0, 1.85]` (>1 on outies)
 *   - `rim`       : periumbilical soft-tissue cushion fullness `[0.10, 0.95]`
 *   - `lineaAlba` : supra-umbilical midline sulcus strength `[0, 1]` on lean muscular builds
 *   - `tilt`      : clockwise coronal aperture tilt in radians `[-0.18, 0.18]`
 *   - `spiral`    : signed chirality & twist intensity of cicatricial scar striae `[-1, 1]`
 */
export function decodeBellyButton(person, dna = null, overrides = null) {
  if (!person || !person.shape) return null;
  const opt = overrides ?? person.navel ?? null;
  const rand = makeRng(opt?.seed != null ? (opt.seed * 2654435761) >>> 0 : hashSeed(person, dna));
  const u0 = rand(), u1 = rand(), u2 = rand(), u3 = rand(), u4 = rand(), u5 = rand();

  const sex = person.sex ?? 'female';
  const age = person.age ?? 35;
  const height = person.height ?? (sex === 'female' ? 1.63 : 1.76);
  const bmi = person.bmi ?? 25;
  const bellyPadCc = person.fatPads?.bellyCc ?? 0;
  const visceral = person.axes?.visceral ?? 0;
  const strength = person.axes?.strength ?? 0;
  const asymmetry = person.axes?.asymmetry ?? 0;
  const definition = person.pending?.definition ?? 0;
  const laxity = person.pending?.laxity ?? 0;

  // Normalized physiological drivers:
  //   - `hScale`: isometric stature scaling anchored to 1.68 m reference adult height
  //   - `fatT`  : [0, 1] periumbilical subcutaneous + visceral adiposity index (deepens & widens pit)
  //   - `laxT`  : [0, 1] age + genetic dermal laxity index (increases hood drape & transverse flattening)
  //   - `toneT` : [0, 1] lean rectus abdominis definition (drives supra-umbilical linea alba sulcus)
  const hScale = clamp(height / 1.68, 0.80, 1.25);
  const fatT = smoothstep(18.5, 36.5, bmi + 1.6 * visceral + 0.018 * bellyPadCc);
  const laxT = clamp(0.65 * smoothstep(28, 78, age) + 0.35 * smoothstep(-1.6, 2.2, laxity), 0, 1);
  const toneT = (1 - smoothstep(19.5, 28.0, bmi + 0.012 * bellyPadCc))
    * smoothstep(-0.9, 1.8, 0.65 * strength + 0.55 * definition);

  // Sample morphotype from anthropometric prevalence weights modulated by adiposity, laxity, and sex:
  //   - `vertical`  : narrow oval slit; commonest on young, lean builds (slightly higher female share)
  //   - `hooded`    : superior T-/crescent cutaneous hood; most prevalent overall adult morphotype
  //   - `round`     : symmetric circular/oval bowl; increases with subcutaneous fat thickness
  //   - `horizontal`: transverse crease; prevalence rises sharply with abdominal fat & skin laxity
  //   - `outie`     : proud cicatricial button (~4–8% of adults); rarer on thick adipose walls
  let type = opt?.type;
  if (!BELLY_BUTTON_TYPES.includes(type)) {
    const weights = [
      (sex === 'female' ? 0.30 : 0.22) * (1.16 - 0.72 * fatT) * (1.06 - 0.42 * laxT), // vertical
      0.38 * (0.90 + 0.24 * laxT), // hooded
      0.22 + 0.25 * fatT, // round
      0.08 + 0.28 * fatT + 0.22 * laxT, // horizontal
      0.08 * (1 - 0.55 * fatT), // outie
    ];
    const sum = weights.reduce((a, b) => a + b, 0);
    let pick = u0 * sum, idx = 1;
    for (let i = 0; i < weights.length; i++) {
      pick -= weights[i];
      if (pick <= 0) { idx = i; break; }
    }
    type = BELLY_BUTTON_TYPES[idx];
  }

  // Base unscaled aperture width/height (metres), pit depth multiplier, superior hood strength,
  // and central mamelon/papilla prominence per morphotype.
  let baseW, baseH, depthMul, baseHood, basePapilla;
  if (type === 'vertical') {
    baseW = 0.0088 + 0.0020 * u1 + 0.0018 * fatT;
    baseH = 0.0148 + 0.0028 * u2 + 0.0012 * fatT;
    depthMul = 0.90;
    baseHood = 0.30 + 0.22 * laxT + 0.12 * u4;
    basePapilla = 0.18 + 0.16 * u5;
  } else if (type === 'hooded') {
    baseW = 0.0108 + 0.0022 * u1 + 0.0026 * fatT;
    baseH = 0.0138 + 0.0024 * u2 + 0.0012 * fatT - 0.0012 * laxT;
    depthMul = 1.04;
    baseHood = 0.80 + 0.26 * laxT + 0.14 * u4;
    basePapilla = 0.20 + 0.18 * u5;
  } else if (type === 'round') {
    baseW = 0.0124 + 0.0024 * u1 + 0.0028 * fatT;
    baseH = 0.0126 + 0.0024 * u2 + 0.0024 * fatT;
    depthMul = 1.10;
    baseHood = 0.36 + 0.20 * laxT + 0.12 * u4;
    basePapilla = 0.22 + 0.20 * u5;
  } else if (type === 'horizontal') {
    baseW = 0.0150 + 0.0026 * u1 + 0.0032 * fatT;
    baseH = 0.0092 + 0.0018 * u2 - 0.0010 * laxT + 0.0008 * fatT;
    depthMul = 0.96;
    baseHood = 0.68 + 0.28 * laxT + 0.12 * u4;
    basePapilla = 0.16 + 0.16 * u5;
  } else {
    // outie: protruding cicatricial mamelon button encircled by annular moat sulcus
    baseW = 0.0114 + 0.0022 * u1 + 0.0018 * fatT;
    baseH = 0.0118 + 0.0022 * u2 + 0.0014 * fatT;
    depthMul = 0.56;
    baseHood = 0.24 + 0.18 * laxT + 0.10 * u4;
    basePapilla = 1.35 + 0.35 * u5;
  }

  // Subcutaneous fat thickens the abdominal panniculus around the fibrous umbilical tether to the
  // linea alba fascia, making innie fossae substantially deeper on heavier builds (~3.8 -> 10+ mm).
  // On outies, `depth` parameterizes the surrounding annular moat sulcus while `papilla` drives protrusion.
  const rawDepth = type === 'outie'
    ? (0.0023 + 0.0020 * fatT + 0.0005 * (u3 - 0.5)) * hScale
    : (0.0038 + 0.0056 * fatT + 0.0009 * (u3 - 0.5)) * depthMul * hScale;

  const width = clamp(opt?.width ?? baseW * hScale, 0.0072, 0.0230);
  const heightM = clamp(opt?.height ?? baseH * hScale, 0.0072, 0.0240);
  const depth = clamp(opt?.depth ?? rawDepth, 0.0018, 0.0115);
  const hood = clamp(opt?.hood ?? baseHood, 0, 1.25);
  const papilla = clamp(opt?.papilla ?? basePapilla, 0, 1.85);
  const rim = clamp(opt?.rim ?? (0.34 + 0.36 * fatT + 0.14 * u4), 0.10, 0.95);
  const lineaAlba = clamp(
    opt?.lineaAlba ?? (toneT * (sex === 'male' ? 0.92 : 0.78) + 0.10 * (1 - fatT)),
    0,
    1,
  );
  const tilt = clamp(opt?.tilt ?? (0.032 * asymmetry + 0.055 * (u1 - 0.5)), -0.18, 0.18);
  const spiral = clamp(
    opt?.spiral ?? ((u2 >= 0.5 ? 1 : -1) * (0.48 + 0.48 * u3)),
    -1,
    1,
  );

  return {
    type,
    width,
    height: heightM,
    depth,
    hood,
    papilla,
    rim,
    lineaAlba,
    tilt,
    spiral,
  };
}

/**
 * Solve a 6x6 symmetric normal-equation system `(A^T A) c = A^T b` via Gauss-Jordan elimination
 * with partial pivoting. Returns an all-zero vector if the design matrix is near-singular.
 */
function solveLinear6(ATA, ATb) {
  const M = Array.from({ length: 6 }, (_, i) => [
    ATA[i * 6], ATA[i * 6 + 1], ATA[i * 6 + 2],
    ATA[i * 6 + 3], ATA[i * 6 + 4], ATA[i * 6 + 5],
    ATb[i],
  ]);
  for (let c = 0; c < 6; c++) {
    let piv = c;
    for (let r = c + 1; r < 6; r++) {
      if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    }
    [M[c], M[piv]] = [M[piv], M[c]];
    if (Math.abs(M[c][c]) < 1e-18) return [0, 0, 0, 0, 0, 0];
    for (let r = 0; r < 6; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= 6; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((r, i) => r[6] / r[i]);
}

// Reusable scratch buffers for accumulating the 6x6 normal equations in `bellyButtonFrame`
// (safe in single-threaded JS execution and avoids per-character typed-array allocations).
const _ATA = new Float64Array(36);
const _ATb = new Float64Array(6);

/**
 * Reconstruct the smooth, invariant abdominal wall tangent frame and quadratic dome over the
 * umbilical rosette purely from untouched outer Ring 4 & dome anchors (100% invariant to sculpting).
 *
 * Returned frame properties:
 *   - `base`        : `[bx, by, bz]` 3D centroid of `RING4_VERTS` (tangent-plane origin)
 *   - `east`        : unit tangent vector pointing toward anatomical left (`+x` in standing rest pose)
 *   - `north`       : unit tangent vector orthogonalized along the superior linea alba (`+y`)
 *   - `out`         : unit outward surface normal (`east x north`, pointing anteriorly `+z`)
 *   - `sx`, `sy`    : physical lateral and vertical half-spans (metres) of `RING4_VERTS`
 *   - `dome`        : `[c0..c5]` coefficients of `h_quad(u, v) = c0 + c1*u + c2*v + c3*u^2 + c4*u*v + c5*v^2`
 *   - `evalDome`    : `(u, v) => h` evaluator for the smooth unsculpted abdominal wall height
 *   - `ring4Local`  : `[u, v, h][]` local coordinates of the 14 `RING4_VERTS`
 *   - `ring4Res`    : `number[]` per-vertex Ring 4 height residuals `h - evalDome(u, v)` for C1 seam blending
 *   - `uc`, `vc`    : TPS-reconstructed tangent coordinates of unsculpted omphalion (`INNER_VERTS[0]`)
 *   - `hc`, `center`: smooth dome height and 3D world position of the unsculpted omphalion reference point
 *   - `torsoDepth`  : anteroposterior waist thickness (metres) from `center` to `LUMBAR_OPP_VERTEX`
 *   - `maxSafeDepth`: upper bound on pit excavation (3.6–9.8 mm) preserving sub-dermal tissue clearance
 */
export function bellyButtonFrame(positions) {
  if (!positions || positions.length !== GNM_VERTICES * 3) return null;

  // 1. Tangent-frame origin at the centroid of untouched `RING4_VERTS`.
  let bx = 0, by = 0, bz = 0;
  const nb = RING4_VERTS.length;
  for (let j = 0; j < nb; j++) {
    const o = RING4_VERTS[j] * 3;
    bx += positions[o];
    by += positions[o + 1];
    bz += positions[o + 2];
  }
  bx /= nb; by /= nb; bz /= nb;

  // 2. Orthonormal tangent triad (`east` = +left, `north` = +superior along linea alba, `out` = +anterior).
  //    `east` averages mid-lateral left vertices (3577, 3579) minus symmetric right vertices (13192, 13194);
  //    `north` Gram-Schmidt orthogonalizes superior Ring 4 (3404, 3407, 13043) minus inferior (3402, 3403, 13041).
  const ex0 = 0.5 * (positions[3577 * 3] + positions[3579 * 3] - positions[13192 * 3] - positions[13194 * 3]);
  const ey0 = 0.5 * (positions[3577 * 3 + 1] + positions[3579 * 3 + 1] - positions[13192 * 3 + 1] - positions[13194 * 3 + 1]);
  const ez0 = 0.5 * (positions[3577 * 3 + 2] + positions[3579 * 3 + 2] - positions[13192 * 3 + 2] - positions[13194 * 3 + 2]);
  const el = Math.hypot(ex0, ey0, ez0) || 1;
  const east = [ex0 / el, ey0 / el, ez0 / el];

  const upX = (positions[3404 * 3] + positions[3407 * 3] + positions[13043 * 3]
    - positions[3402 * 3] - positions[3403 * 3] - positions[13041 * 3]) / 3;
  const upY = (positions[3404 * 3 + 1] + positions[3407 * 3 + 1] + positions[13043 * 3 + 1]
    - positions[3402 * 3 + 1] - positions[3403 * 3 + 1] - positions[13041 * 3 + 1]) / 3;
  const upZ = (positions[3404 * 3 + 2] + positions[3407 * 3 + 2] + positions[13043 * 3 + 2]
    - positions[3402 * 3 + 2] - positions[3403 * 3 + 2] - positions[13041 * 3 + 2]) / 3;
  const upDot = upX * east[0] + upY * east[1] + upZ * east[2];
  const nx0 = upX - upDot * east[0], ny0 = upY - upDot * east[1], nz0 = upZ - upDot * east[2];
  const nl = Math.hypot(nx0, ny0, nz0) || 1;
  const north = [nx0 / nl, ny0 / nl, nz0 / nl];

  const ox0 = east[1] * north[2] - east[2] * north[1];
  const oy0 = east[2] * north[0] - east[0] * north[2];
  const oz0 = east[0] * north[1] - east[1] * north[0];
  const ol = Math.hypot(ox0, oy0, oz0) || 1;
  const out = [ox0 / ol, oy0 / ol, oz0 / ol];

  const project = (v) => {
    const dx = positions[v * 3] - bx;
    const dy = positions[v * 3 + 1] - by;
    const dz = positions[v * 3 + 2] - bz;
    return [
      dx * east[0] + dy * east[1] + dz * east[2],
      dx * north[0] + dy * north[1] + dz * north[2],
      dx * out[0] + dy * out[1] + dz * out[2],
    ];
  };

  // Measure physical Ring 4 half-spans (template defaults: sx ≈ 0.0345 m, sy ≈ 0.0178 m).
  // Relies on fixed `RING4_VERTS` indices: [5]=3577 (+east), [11]=13192 (-east), [2]=3404 (+north), [0]=3402 (-north).
  const ring4Local = RING4_VERTS.map(project);
  const sx = Math.max(0.020, 0.5 * (Math.abs(ring4Local[5][0]) + Math.abs(ring4Local[11][0])));
  const sy = Math.max(0.011, 0.5 * (Math.abs(ring4Local[2][1]) + Math.abs(ring4Local[0][1])));

  // 3. Fit smooth convex 6-term quadratic abdominal dome `h_quad(u, v)` on untouched `DOME_ANCHORS`
  //    via ordinary least squares (`dome[3]` is transverse curvature d^2h / 2 du^2, <= 0 on convex bellies).
  _ATA.fill(0);
  _ATb.fill(0);
  for (let a = 0; a < DOME_ANCHORS.length; a++) {
    const [u, v, h] = project(DOME_ANCHORS[a]);
    const row = [1, u, v, u * u, u * v, v * v];
    for (let i = 0; i < 6; i++) {
      _ATb[i] += row[i] * h;
      for (let j = 0; j < 6; j++) _ATA[i * 6 + j] += row[i] * row[j];
    }
  }
  const dome = solveLinear6(_ATA, _ATb);
  const evalDome = (u, v) => dome[0] + dome[1] * u + dome[2] * v + dome[3] * u * u + dome[4] * u * v + dome[5] * v * v;

  // Ring 4 height residuals relative to smooth dome (faded in via `seamBlend` only near the outer
  // Ring 3 -> Ring 4 boundary so polygon faceting on Ring 4 never warps the central pit floor).
  const ring4Res = ring4Local.map(([u, v, h]) => h - evalDome(u, v));

  // 4. Reconstruct canonical omphalion center (`INNER_VERTS[0] === 3964`) purely from `RING4_VERTS`
  //    so `frame.center` remains bit-identical before and after sculpting any morphotype.
  const w0 = TPS_WEIGHTS[0];
  let uc = 0, vc = 0;
  for (let j = 0; j < nb; j++) {
    uc += w0[j] * ring4Local[j][0];
    vc += w0[j] * ring4Local[j][1];
  }
  const hc = evalDome(uc, vc);
  const center = [
    bx + east[0] * uc + north[0] * vc + out[0] * hc,
    by + east[1] * uc + north[1] * vc + out[1] * hc,
    bz + east[2] * uc + north[2] * vc + out[2] * hc,
  ];

  // 5. Measure true anteroposterior torso thickness at navel height (`OMPHALION` -> `LUMBAR_OPP_VERTEX`)
  //    to cap pit excavation on ultra-lean builds (`torsoDepth <= 0.155 m` -> `maxSafeDepth = 3.6 mm`),
  //    guaranteeing Phase 3 internal dermis/fascia cross-sections never invert or expose internal fat.
  const lumO = LUMBAR_OPP_VERTEX * 3;
  const torsoDepth = Math.max(
    0.12,
    (center[0] - positions[lumO]) * out[0]
      + (center[1] - positions[lumO + 1]) * out[1]
      + (center[2] - positions[lumO + 2]) * out[2],
  );
  const maxSafeDepth = clamp(0.0036 + 0.048 * Math.max(0, torsoDepth - 0.155), 0.0036, 0.0098);

  return {
    base: [bx, by, bz],
    center,
    uc,
    vc,
    hc,
    sx,
    sy,
    east,
    north,
    out,
    dome,
    evalDome,
    ring4Local,
    ring4Res,
    torsoDepth,
    maxSafeDepth,
  };
}

/**
 * Sculpt a procedural anatomical belly button (fossa or protruding button papilla, overhanging
 * superior cutaneous hood, periumbilical cushion rim, tilted/teardrop aperture, and athletic
 * supra-umbilical linea alba groove) in place on `positions`.
 *
 * Strictly bit-for-bit idempotent and re-sculptable across morphotypes: never reads existing
 * `INNER_VERTS` positions, reconstructing every inner vertex from `RING4_VERTS` + `DOME_ANCHORS`.
 */
export function sculptBellyButton(positions, person = {}, overrides = null) {
  if (!positions || positions.length !== GNM_VERTICES * 3) return positions;
  // Support standalone callers that pass a bare `{}` or partial `person` without `person.shape`
  // (whilst full character pipelines have already skipped `sculptBellyButton` for `child` models).
  const navel = (overrides || !person?.navel)
    ? decodeBellyButton(person?.shape ? person : { ...person, shape: [0] }, null, overrides)
    : person.navel;
  if (!navel) return positions;

  const f = bellyButtonFrame(positions);
  if (!f) return positions;

  const { base, uc, vc, sx, sy, east, north, out, dome, evalDome, ring4Local, ring4Res, maxSafeDepth } = f;
  // Outies only excavate a shallow periumbilical moat (`<= 65%` of `maxSafeDepth`) around the proud button.
  const effDepth = navel.type === 'outie'
    ? Math.min(navel.depth, 0.65 * maxSafeDepth)
    : Math.min(navel.depth, maxSafeDepth);

  // Tangential aspect dilation ratios `(kx, ky)` relative to neutral GNM Ring 2 radii (`6.2 x 5.4 mm`),
  // scaled proportionally with the character's abdominal stretch `(sx, sy)` and clamped so adjacent
  // Ring 2 / Ring 3 triangles never fold or lose area on extreme narrow/wide morphotypes.
  const rx = 0.5 * navel.width;
  const ry = 0.5 * navel.height;
  const rxRef = 0.0062 * (sx / 0.0345);
  const ryRef = 0.0054 * (sy / 0.0178);
  const kx = clamp(rx / rxRef, 0.72, 1.32);
  const ky = clamp(ry / ryRef, 0.74, 1.38);

  const ct = Math.cos(navel.tilt), st = Math.sin(navel.tilt);
  const Ru = 0.88 * sx, Rv = 0.88 * sy;
  const nb = RING4_VERTS.length;

  for (let i = 0; i < INNER_VERTS.length; i++) {
    const vIdx = INNER_VERTS[i];
    const w = TPS_WEIGHTS[i];
    // Reconstruct unsculpted tangent position `(u0, v0)` and boundary residual `resInterp` via TPS.
    let u0 = 0, v0 = 0, resInterp = 0;
    for (let j = 0; j < nb; j++) {
      u0 += w[j] * ring4Local[j][0];
      v0 += w[j] * ring4Local[j][1];
      resInterp += w[j] * ring4Res[j];
    }

    // Elliptical normalized radius `qOuter` (`0` at omphalion -> `~1` near Ring 4):
    //   - `wOuter`   : C2 quintic relief envelope decaying smoothly to 0 before Ring 4 (`qOuter = 0.96`).
    //   - `seamBlend`: C2 quintic fade-in of actual Ring 4 polygon height residuals near the outer seam.
    const dx = u0 - uc, dy = v0 - vc;
    const qOuter = Math.hypot(dx / Ru, dy / Rv);
    const wOuter = 1 - quintic01((qOuter - 0.40) / 0.56);
    const seamBlend = quintic01((qOuter - 0.46) / 0.50);

    // Local tilted navel coordinates (`+yt` superior along tilted axis, `+xt` anatomical left)
    const xt = ct * dx + st * dy;
    const yt = -st * dx + ct * dy;

    // Smooth monotonic tangential reshaping of Rings 1 & 2 (`wTang` peaks inside `qOuter < 0.42`)
    // to match morphotype aspect `(kx, ky)` plus downward draping (`ytS < ytW`) of the superior hood lip.
    const wTang = Math.exp(-0.5 * (qOuter / 0.42) ** 2);
    const xtW = xt * (1 + (kx - 1) * wTang);
    const ytW = yt * (1 + (ky - 1) * wTang);
    const wHoodTuck = gauss(ytW - 0.88 * ry, 0.44 * ry) * gauss(xtW, 0.94 * rx);
    const ytS = ytW - (0.00125 * navel.hood * (ry / 0.0065)) * wHoodTuck * wOuter;
    const xtS = xtW;

    // Unrotate sculpted tangential coordinates `(xtS, ytS)` back to abdominal frame `(east, north)`
    const uFinal = uc + (ct * xtS - st * ytS);
    const vFinal = vc + (st * xtS + ct * ytS);

    // Smooth reference wall height evaluated at the final displaced tangent position `(uFinal, vFinal)`
    const hWall = evalDome(uFinal, vFinal) + seamBlend * resInterp;

    // Key Lagrangian trick: evaluate relief `dh` in pre-tucked material coordinates `(xtW, ytW)` rather
    // than displaced `(xtS, ytS)`. That way, superior hood vertices pulled downward (`ytS < ytW`) carry
    // their proud upper-lip elevation out over the fossa opening instead of sliding down into the pit!
    // `taperX` narrows the upper aperture slightly under strong hoods for a natural teardrop contour.
    const taperX = 1 - 0.17 * clamp(navel.hood, 0, 1.2) * smoothstep(0, 0.92 * ry, ytW);
    const ex = xtW / Math.max(0.0028, rx * taperX);
    const ey = ytW / Math.max(0.0028, ry);
    const rho = Math.hypot(ex, ey);

    let dh = 0;
    if (navel.type === 'outie') {
      // Outie relief = recessed annular moat (`rho ≈ 0.80`) + proud central cicatricial button
      // (`dhButton` stands net positive above `hWall` even at `rho = 0`) + upper hood + outer cushion rim.
      const moat = gauss(rho - 0.80, 0.34);
      const rBtn = Math.hypot(xtW / (0.48 * rx), (ytW + 0.04 * ry) / (0.48 * ry));
      const buttonAmp = effDepth * (0.48 + 0.34 * Math.max(0, navel.papilla - 1.0));
      const dhMoat = -effDepth * moat;
      const dhButton = (buttonAmp + 0.38 * effDepth) * Math.exp(-0.5 * rBtn * rBtn);
      const dhHood = effDepth * (0.12 + 0.18 * navel.hood) * gauss(ey - 1.16, 0.42) * gauss(ex, 1.10);
      const dhRim = effDepth * (0.08 + 0.10 * navel.rim) * gauss(rho - 1.36, 0.40);
      dh = (dhMoat + dhButton + dhHood + dhRim) * wOuter;
    } else {
      // Innie relief = recessed umbilical fossa (`dhPit`) + healed central cord mamelon knot (`dhKnot`,
      // tucked slightly inferiorly `-0.10 * ry * hood` beneath the hood) + proud superior hood lip
      // (`dhHood` at `ey ≈ 0.90`) + periumbilical adipose cushion rim (`dhRim` at `rho ≈ 1.05`).
      // Super-Gaussian exponent `2.8` keeps the fossa floor broad inside Ring 1 (`rho < 0.66`) while
      // rising steeply so Ring 2 (`3973`, `3970`, `3975`, `13577`) forms a crisp anatomical rim.
      const fossa = Math.exp(-0.5 * (rho / 0.66) ** 2.8);
      const rMin = Math.max(0.0024, 0.32 * Math.min(rx, ry));
      const rKnot = Math.hypot(xtW / rMin, (ytW + 0.10 * ry * navel.hood) / rMin);
      const dhPit = -effDepth * fossa;
      const dhKnot = effDepth * Math.min(0.28, navel.papilla * 0.58) * Math.exp(-0.5 * rKnot * rKnot);
      const dhHood = effDepth * (0.20 + 0.28 * navel.hood) * gauss(ey - 0.90, 0.38) * gauss(ex, 1.05);
      const dhRim = effDepth * (0.11 + 0.14 * navel.rim) * gauss(rho - 1.05, 0.38)
        * (0.76 + 0.24 * smoothstep(-0.6, 0.8, ey));
      dh = (dhPit + dhKnot + dhHood + dhRim) * wOuter;
    }

    const hFinal = hWall + dh;
    positions[vIdx * 3] = base[0] + east[0] * uFinal + north[0] * vFinal + out[0] * hFinal;
    positions[vIdx * 3 + 1] = base[1] + east[1] * uFinal + north[1] * vFinal + out[1] * hFinal;
    positions[vIdx * 3 + 2] = base[2] + east[2] * uFinal + north[2] * vFinal + out[2] * hFinal;
  }

  // Supra-umbilical linea alba sulcus between left and right rectus abdominis on toned/lean builds.
  // Because `lIdx`, `rIdx`, `out`, and `dome[3]` are all invariant to sculpting, `hTarget` is purely
  // a function of the untouched rectus columns (`naturalArch` restores the quadratic dome rise above
  // the left-right chord before subtracting `sulcusAmp * rowW`), keeping repeated calls idempotent.
  // The `hCur - hTarget > 1.5e-5` guard ensures we only deepen — never flatten — a pre-existing groove.
  if (navel.lineaAlba > 0.04) {
    const sulcusAmp = (0.00035 + 0.00115 * navel.lineaAlba) * (sx / 0.0345);
    for (let r = 0; r < LINEA_ALBA_ROWS.length; r++) {
      const [mIdx, lIdx, rIdx, rowW] = LINEA_ALBA_ROWS[r];
      const mx = 0.5 * (positions[lIdx * 3] + positions[rIdx * 3]);
      const my = 0.5 * (positions[lIdx * 3 + 1] + positions[rIdx * 3 + 1]);
      const mz = 0.5 * (positions[lIdx * 3 + 2] + positions[rIdx * 3 + 2]);
      const halfSpan = 0.5 * Math.hypot(
        positions[lIdx * 3] - positions[rIdx * 3],
        positions[lIdx * 3 + 1] - positions[rIdx * 3 + 1],
        positions[lIdx * 3 + 2] - positions[rIdx * 3 + 2],
      );
      // Natural convex dome rise above the left-right rectus chord from quadratic curvature dome[3] <= 0
      const naturalArch = Math.max(0, -dome[3] * halfSpan * halfSpan);
      const hCur = (positions[mIdx * 3] - mx) * out[0]
        + (positions[mIdx * 3 + 1] - my) * out[1]
        + (positions[mIdx * 3 + 2] - mz) * out[2];
      const hTarget = naturalArch - sulcusAmp * rowW;
      if (hCur - hTarget > 1.5e-5) {
        const delta = hTarget - hCur;
        positions[mIdx * 3] += out[0] * delta;
        positions[mIdx * 3 + 1] += out[1] * delta;
        positions[mIdx * 3 + 2] += out[2] * delta;
      }
    }
  }

  return positions;
}

/**
 * Smooth the sculpted umbilical rosette (`INNER_VERTS`) and any recessed supra-umbilical
 * linea alba midline groove (`LINEA_ALBA_ROWS`) back onto the continuous unsculpted abdominal
 * dome reconstructed from untouched `RING4_VERTS` + `DOME_ANCHORS`.
 *
 * Used strictly for the garment-drape torso envelope so shirts and high-waisted trousers bridge
 * smoothly over the navel without stamping an innie pit, rim ridge, outie button, or midline
 * crease into fabric, while keeping the bare skin mesh untouched.
 */
export function smoothBellyButton(positions) {
  if (!positions || positions.length !== GNM_VERTICES * 3) return positions;
  const f = bellyButtonFrame(positions);
  if (!f) return positions;

  const { base, uc, vc, sx, sy, east, north, out, dome, evalDome, ring4Local, ring4Res } = f;
  const Ru = 0.88 * sx, Rv = 0.88 * sy;
  const nb = RING4_VERTS.length;

  // Measure proud outie apex height before flattening so thin tops keep positive clearance
  // over prominent buttons via a broad, imperceptible envelope lift rather than a local bump.
  const op = OMPHALION_VERTEX * 3;
  const odx = positions[op] - base[0], ody = positions[op + 1] - base[1], odz = positions[op + 2] - base[2];
  const ou = odx * east[0] + ody * east[1] + odz * east[2];
  const ov = odx * north[0] + ody * north[1] + odz * north[2];
  const oh = odx * out[0] + ody * out[1] + odz * out[2];
  const outieLift = Math.max(0, oh - evalDome(ou, ov) - 0.0025);

  for (let i = 0; i < INNER_VERTS.length; i++) {
    const vIdx = INNER_VERTS[i];
    const w = TPS_WEIGHTS[i];
    let u0 = 0, v0 = 0, resInterp = 0;
    for (let j = 0; j < nb; j++) {
      u0 += w[j] * ring4Local[j][0];
      v0 += w[j] * ring4Local[j][1];
      resInterp += w[j] * ring4Res[j];
    }
    const dx = u0 - uc, dy = v0 - vc;
    const qOuter = Math.hypot(dx / Ru, dy / Rv);
    const seamBlend = quintic01((qOuter - 0.46) / 0.50);
    const hFinal = evalDome(u0, v0) + seamBlend * resInterp;

    positions[vIdx * 3] = base[0] + east[0] * u0 + north[0] * v0 + out[0] * hFinal;
    positions[vIdx * 3 + 1] = base[1] + east[1] * u0 + north[1] * v0 + out[1] * hFinal;
    positions[vIdx * 3 + 2] = base[2] + east[2] * u0 + north[2] * v0 + out[2] * hFinal;
  }

  for (let r = 0; r < LINEA_ALBA_ROWS.length; r++) {
    const [mIdx, lIdx, rIdx] = LINEA_ALBA_ROWS[r];
    const mx = 0.5 * (positions[lIdx * 3] + positions[rIdx * 3]);
    const my = 0.5 * (positions[lIdx * 3 + 1] + positions[rIdx * 3 + 1]);
    const mz = 0.5 * (positions[lIdx * 3 + 2] + positions[rIdx * 3 + 2]);
    const halfSpan = 0.5 * Math.hypot(
      positions[lIdx * 3] - positions[rIdx * 3],
      positions[lIdx * 3 + 1] - positions[rIdx * 3 + 1],
      positions[lIdx * 3 + 2] - positions[rIdx * 3 + 2],
    );
    const naturalArch = Math.max(0, -dome[3] * halfSpan * halfSpan);
    const hCur = (positions[mIdx * 3] - mx) * out[0]
      + (positions[mIdx * 3 + 1] - my) * out[1]
      + (positions[mIdx * 3 + 2] - mz) * out[2];
    if (hCur < naturalArch) {
      const delta = naturalArch - hCur;
      positions[mIdx * 3] += out[0] * delta;
      positions[mIdx * 3 + 1] += out[1] * delta;
      positions[mIdx * 3 + 2] += out[2] * delta;
    }
  }

  if (outieLift > 0) {
    const sigU = Math.max(0.055, 1.6 * sx);
    const sigV = Math.max(0.045, 2.5 * sy);
    for (let i = 0; i < positions.length; i += 3) {
      const dx = positions[i] - base[0], dy = positions[i + 1] - base[1], dz = positions[i + 2] - base[2];
      if (dx * dx + dy * dy + dz * dz > 0.04) continue;
      const u = dx * east[0] + dy * east[1] + dz * east[2];
      const v = dx * north[0] + dy * north[1] + dz * north[2];
      const h = dx * out[0] + dy * out[1] + dz * out[2];
      const nu = (u - uc) / sigU, nv = (v - vc) / sigV;
      const r2 = nu * nu + nv * nv;
      if (r2 > 9 || Math.abs(h - evalDome(u, v)) > 0.04) continue;
      const d = outieLift * Math.exp(-0.5 * r2);
      positions[i] += out[0] * d;
      positions[i + 1] += out[1] * d;
      positions[i + 2] += out[2] * d;
    }
  }

  return positions;
}

/**
 * Per-vertex umbilical crevice ambient occlusion in `[0, 0.95]` indexed by full GNM vertex ID (`0..32519`).
 *
 * Blended in `character.js` alongside `glutealCleftOcclusion` and `breastCleftOcclusion` to bake
 * soft macro-scale cavity self-shadowing, roughen recessed dermis, and suppress specular oil inside
 * the pit. On `'outie'` navels, occlusion concentrates inside the annular moat (`rho ≈ 0.80`) and
 * superior hood pocket while leaving the proud central button apex (`OMPHALION_VERTEX`) unoccluded.
 */
export function bellyButtonOcclusion(positions, person = {}, out = new Float32Array(positions.length / 3)) {
  out.fill(0);
  if (!positions || positions.length !== GNM_VERTICES * 3) return out;
  const navel = person?.navel ?? decodeBellyButton(person?.shape ? person : { ...person, shape: [0] });
  if (!navel) return out;
  const f = bellyButtonFrame(positions);
  if (!f) return out;

  const { center, east, north, out: nrm, maxSafeDepth } = f;
  const effDepth = navel.type === 'outie'
    ? Math.min(navel.depth, 0.65 * maxSafeDepth)
    : Math.min(navel.depth, maxSafeDepth);
  const depthStr = clamp(effDepth / 0.0055, 0.52, 1.18);

  const rx = 0.5 * navel.width;
  const ry = 0.5 * navel.height;
  const ct = Math.cos(navel.tilt), st = Math.sin(navel.tilt);

  for (let i = 0; i < INNER_VERTS.length; i++) {
    const v = INNER_VERTS[i];
    const dx3 = positions[v * 3] - center[0];
    const dy3 = positions[v * 3 + 1] - center[1];
    const dz3 = positions[v * 3 + 2] - center[2];
    const du = dx3 * east[0] + dy3 * east[1] + dz3 * east[2];
    const dv = dx3 * north[0] + dy3 * north[1] + dz3 * north[2];
    const dh = dx3 * nrm[0] + dy3 * nrm[1] + dz3 * nrm[2];

    const xt = ct * du + st * dv;
    const yt = -st * du + ct * dv;
    const taperX = 1 - 0.17 * clamp(navel.hood, 0, 1.2) * smoothstep(0, 0.92 * ry, yt);
    const ex = xt / Math.max(0.0028, rx * taperX);
    const ey = yt / Math.max(0.0028, ry);
    const rho = Math.hypot(ex, ey);

    let ao = 0;
    if (navel.type === 'outie') {
      // Moat sulcus occlusion around the raised central button papilla (button peak stays unoccluded)
      const moatAo = 0.68 * gauss(rho - 0.80, 0.30);
      const hoodPocket = 0.34 * clamp(navel.hood, 0, 1.2) * gauss(ey - 0.82, 0.24) * gauss(ex, 0.88);
      ao = (moatAo + hoodPocket) * depthStr;
    } else {
      // Combine planar super-Gaussian bowl aperture shadowing (`fossaAo`), actual sculpted pit
      // recession depth below the reference dome (`recessed`), and overhanging hood shadow (`underHood`).
      const recessed = smoothstep(0.0004, -effDepth * 0.72, dh);
      const fossaAo = (0.64 * Math.exp(-0.5 * (rho / 0.82) ** 2.2) + 0.26 * recessed);
      const underHood = 0.24 * clamp(navel.hood, 0, 1.2) * gauss(ey - 0.42, 0.34) * gauss(ex, 0.78);
      ao = (fossaAo + underHood) * depthStr;
    }
    out[v] = clamp(ao, 0, 0.95);
  }

  // Faint longitudinal self-shadowing along the sculpted supra-umbilical linea alba sulcus
  if (navel.lineaAlba > 0.08) {
    for (let r = 0; r < LINEA_ALBA_ROWS.length; r++) {
      const [mIdx, , , rowW] = LINEA_ALBA_ROWS[r];
      out[mIdx] = Math.max(out[mIdx], 0.14 * navel.lineaAlba * rowW);
    }
  }
  return out;
}

/**
 * Compute skin-anchored per-vertex umbilical attributes (`navelCoord`, `navelMorph`) on the split
 * body trunk geometry (`trunkSource[i] -> GNM vertex sv`), and calibrate cicatricial dermal
 * coloration, matte roughness, subsurface tether density, and specular oil/pore suppression.
 *
 * Attribute packing contract (consumed by `faceLook.js` -> `hbEvalNavelDetail`):
 *   - `navelCoord` (`vec4`):
 *       `.x` = `uNorm`  — tilted lateral coordinate normalized by semi-width `rx` (`[-20, 20]`)
 *       `.y` = `vNorm`  — tilted vertical coordinate normalized by semi-height `ry` (`[-20, 20]`)
 *       `.z` = `hood`   — superior cutaneous hood strength (`[0, 1.25]`)
 *       `.w` = `mask`   — C2 quintic influence weight (`1` inside `1.55 * max(rx, ry)`, `0` at `>= rReach`)
 *   - `navelMorph` (`vec4`):
 *       `.x` = `isOutie`    — `1.0` for `'outie'`, `0.0` for all recessed innie morphotypes
 *       `.y` = `papilla`    — central mamelon / knot prominence (`[0, 1.85]`)
 *       `.z` = `spiral`     — signed scar swirl chirality & strength (`[-1, 1]`)
 *       `.w` = `depthScale` — normalized pit relief scale (`effDepth / 5.8 mm`, clamped to `[0.45, 1.65]`)
 */
export function buildBellyButtonSkinData(trunkSource, restPositions, colorArray, skinParamArray, person, overrides = null) {
  const n = trunkSource.length;
  const navelCoord = new Float32Array(n * 4);
  const navelMorph = new Float32Array(n * 4);
  const navel = (overrides || !person?.navel)
    ? decodeBellyButton(person, null, overrides)
    : person.navel;
  if (!navel || !restPositions || restPositions.length !== GNM_VERTICES * 3) {
    return { navelCoord, navelMorph };
  }

  const f = bellyButtonFrame(restPositions);
  if (!f) return { navelCoord, navelMorph };

  const { center, east, north, out: nrm, maxSafeDepth } = f;
  const effDepth = navel.type === 'outie'
    ? Math.min(navel.depth, 0.65 * maxSafeDepth)
    : Math.min(navel.depth, maxSafeDepth);
  const rx = 0.5 * navel.width;
  const ry = 0.5 * navel.height;
  // Active shading radius (`>= 36 mm`) and wider coordinate guard ring (`rCoordGuard`) ensuring
  // every triangle with at least one `mask > 0` vertex has valid planar UVs on all three corners.
  const rReach = Math.max(0.036, 3.8 * Math.max(rx, ry));
  const rCoordGuard = rReach * 2.5 + 0.045;
  const ct = Math.cos(navel.tilt), st = Math.sin(navel.tilt);
  const isOutie = navel.type === 'outie' ? 1.0 : 0.0;
  const depthScale = clamp(effDepth / 0.0058, 0.45, 1.65);

  for (let i = 0; i < n; i++) {
    const sv = trunkSource[i];
    const dx3 = restPositions[sv * 3] - center[0];
    const dy3 = restPositions[sv * 3 + 1] - center[1];
    const dz3 = restPositions[sv * 3 + 2] - center[2];
    const dzN = dx3 * nrm[0] + dy3 * nrm[1] + dz3 * nrm[2];
    // Reject posterior lumbar/back vertices (`dzN < -0.11 m`) that project onto `(du, dv) ≈ (0, 0)`.
    if (Math.abs(dzN) > 0.11) continue;

    const du = dx3 * east[0] + dy3 * east[1] + dz3 * east[2];
    const dv = dx3 * north[0] + dy3 * north[1] + dz3 * north[2];
    const dist = Math.hypot(du, dv);
    if (dist >= rCoordGuard) continue;

    const xt = ct * du + st * dv;
    const yt = -st * du + ct * dv;
    const uNorm = clamp(xt / Math.max(0.003, rx), -20.0, 20.0);
    const vNorm = clamp(yt / Math.max(0.003, ry), -20.0, 20.0);
    const mask = dist >= rReach
      ? 0
      : 1 - quintic01((dist - 1.55 * Math.max(rx, ry)) / (rReach - 1.55 * Math.max(rx, ry)));

    // CRITICAL GUARD-RING INVARIANT: populate `(uNorm, vNorm)` and uniform morph traits across the
    // full `rCoordGuard` annulus even where `mask === 0`. If `mask === 0` vertices left `(uNorm, vNorm)`
    // at `(0, 0)`, triangles straddling `rReach` would interpolate UV backward toward `(0, 0)` across
    // fragments where interpolated `mask > 0.005`, stamping a ghost navel ring and spiking `fwidth`.
    navelCoord[i * 4] = uNorm;
    navelCoord[i * 4 + 1] = vNorm;
    navelCoord[i * 4 + 2] = navel.hood;
    navelCoord[i * 4 + 3] = mask;

    navelMorph[i * 4] = isOutie;
    navelMorph[i * 4 + 1] = navel.papilla;
    navelMorph[i * 4 + 2] = navel.spiral;
    navelMorph[i * 4 + 3] = depthScale;

    if (mask <= 0) continue;
    const rho = Math.hypot(uNorm, vNorm);

    // Healed umbilical cicatrix (scar dermis inside `rho < 1.35`) lacks sebaceous glands and coarse
    // follicles: raise `.x` roughness, tighten `.y` fibrous scatter, suppress `.z` oil sheen
    // (kept >= 0.025 for f32 shader stability), and zero out `.w` procedural pore relief.
    const scarW = (1 - smoothstep(0.65, 1.35, rho)) * mask;
    if (scarW > 0.01 && skinParamArray) {
      const o4 = i * 4;
      skinParamArray[o4] = clamp(skinParamArray[o4] + 0.14 * scarW, 0.20, 0.92); // rougher matte scar dermis
      skinParamArray[o4 + 1] = clamp(skinParamArray[o4 + 1] * (1 - 0.35 * scarW), 0.04, 1.0); // denser fibrous tether
      skinParamArray[o4 + 2] = clamp(skinParamArray[o4 + 2] * (1 - 0.72 * scarW), 0.025, 0.65); // low oil sheen (>= 0.02 in f32)
      skinParamArray[o4 + 3] = skinParamArray[o4 + 3] * (1 - 0.85 * scarW); // suppress coarse pores on cicatrix
    }
    if (scarW > 0.01 && colorArray) {
      // Subtle physiological periumbilical rosy-melanin warmth (stronger G/B absorption than R)
      const o3 = i * 3;
      colorArray[o3] *= 1 - 0.04 * scarW;
      colorArray[o3 + 1] *= 1 - 0.075 * scarW;
      colorArray[o3 + 2] *= 1 - 0.082 * scarW;
    }
  }

  return { navelCoord, navelMorph };
}

// ---------------------------------------------------------------------------
// Sub-Pixel C-Infinity GLSL Belly Button Micro-Anatomy Shader
// ---------------------------------------------------------------------------

/**
 * Injected into `createRealisticSkinMaterial` in `faceLook.js` for the body mesh (`!isHead`).
 * Evaluates crisp sub-millimetre superior hood fold crease, cicatricial mamelon ring sulcus,
 * chiral spiral/radial puckering striae, and age-dependent periumbilical micro-creases.
 *
 * MAINTAINER WARNING — THREE SHADER TEMPLATE INVARIANTS (`belly-button.test.mjs`):
 *   1. RAW DELIMITER BALANCE: `delimiterDelta` counts every `{`, `}`, `(`, `)` character in the
 *      compiled fragment shader string WITHOUT stripping GLSL comments. Every parenthesis and
 *      brace inside `BELLY_BUTTON_SKIN_GLSL` — including inside `//` comments — MUST be paired
 *      (never write unmatched notation like `1)` or half-open intervals `[0, 1)` in GLSL comments!).
 *   2. UNIFORM CONTROL-FLOW DERIVATIVES: `fwidth( navC.xy )` MUST execute before the early exit
 *      `if ( nMask < 0.005 ) return vec4( 0.0 );` so GPU 2x2 pixel quads never take derivatives
 *      inside divergent branches, and neither exact literal substring should appear earlier in
 *      GLSL comments (verified via `indexOf` in `belly-button.test.mjs`).
 *   3. TEMPLATE LITERAL SYNTAX: Do not use unescaped backticks inside GLSL comments below.
 */
export const BELLY_BUTTON_SKIN_GLSL = /* glsl */`
// Evaluates procedural umbilical micro-detail in body rest space.
// Output channels: vec4( heightMeters, cavityAO, cicatrixWarmth, roughBoost )
//   .x heightMeters   : normal-map bump height offset in metres
//   .y cavityAO       : warm rosy-taupe micro-crevice occlusion [0.0, 0.68]
//   .z cicatrixWarmth : faint scar-tissue tint weight [0.0, 0.85]
//   .w roughBoost     : additive specular roughness inside fold creases [0.0, 0.24]
vec4 hbEvalNavelDetail( vec4 navC, vec4 navM, vec3 restP, float ageT, float viewDist ) {
  // Hoist screen-space filter width into uniform control flow prior to early mask return
  // so 2x2 fragment quad finite differences remain well-defined along the mask boundary.
  float fwNav = length( fwidth( navC.xy ) );

  float nMask = navC.w;
  if ( nMask < 0.005 ) return vec4( 0.0 );
  float softMask = smoothstep( 0.005, 0.08, nMask );

  // View-distance LOD fades (in metres) suppress sub-pixel normal-map shimmer at medium/far range.
  float nearMid = 1.0 - smoothstep( 1.2, 4.4, viewDist );
  float nearMacro = 1.0 - smoothstep( 0.75, 2.6, viewDist );

  vec2 uv = navC.xy;
  float hoodStr = navC.z;
  float isOutie = navM.x;
  float papilla = navM.y;
  float spiral = navM.z;
  float depthSc = navM.w;

  // Multi-band 3D rest-pose noise (restP) warps UV coordinates in skin-material space so folds
  // and cicatricial striae break rotational symmetry without swimming under skeletal deformation.
  float wA = cgNoise( restP * 115.0 + 5.3 ) - 0.5;
  float wB = cgNoise( restP * 115.0 + 19.1 ) - 0.5;
  float wFine = cgNoise( restP * 240.0 + 8.7 ) - 0.5;
  vec2 uvW = uv + vec2( wA, wB ) * 0.075 + vec2( wFine, -wFine ) * 0.032;

  // Match the 3D sculpt's superior hood teardrop narrowing (taperX) so shader creases align with mesh rims.
  float taperX = 1.0 - 0.16 * clamp( hoodStr, 0.0, 1.2 ) * smoothstep( 0.0, 0.95, uvW.y );
  vec2 eUv = vec2( uvW.x / max( 0.55, taperX ), uvW.y );
  float rho = length( eUv );

  float heightM = 0.0;
  float cavityAO = 0.0;
  float cicatrix = 0.0;
  float roughAdd = 0.0;

  // Layer 1: Sub-millimetre parabolic superior cutaneous hood crease (-0.38 mm sulcus) & upper lip roll (+0.20 mm).
  // creaseW widens dynamically with fwNav for analytic frequency clamping (antialiasing).
  if ( hoodStr > 0.02 ) {
    float hoodArc = mix( 0.86, 1.06, isOutie ) - 0.24 * uvW.x * uvW.x;
    float dyHood = uvW.y - hoodArc;
    float latEnv = 1.0 - smoothstep( 0.72, 1.22, abs( uvW.x ) );
    float creaseW = max( 0.095, fwNav * 1.35 );
    float uCrease = dyHood / creaseW;
    float uBroad = dyHood / ( creaseW * 2.1 );
    float foldCrease = ( 0.72 * exp( -0.5 * uCrease * uCrease ) + 0.28 * exp( -0.5 * uBroad * uBroad ) ) * latEnv * clamp( hoodStr, 0.0, 1.25 );
    float uLip = ( dyHood - 0.18 ) / max( 0.16, fwNav * 1.5 );
    float upperLip = exp( -0.5 * uLip * uLip ) * latEnv * clamp( hoodStr, 0.0, 1.25 );
    float aaHood = smoothstep( 0.65, 0.10, fwNav );
    heightM += ( -0.00038 * foldCrease + 0.00020 * upperLip ) * aaHood * nearMid;
    cavityAO += 0.28 * foldCrease * ( 0.65 + 0.35 * aaHood );
    roughAdd += 0.10 * foldCrease;
  }

  // Layer 2: Cicatricial mamelon sulcus & 5-/8-lobed chiral spiral puckering striae inside the umbilical ring.
  // Offset kUv.y inferiorly on hooded innies to track the tucked central cord knot sculpted on the 3D mesh.
  vec2 kUv = vec2( eUv.x, eUv.y + 0.10 * hoodStr * ( 1.0 - isOutie ) );
  float rK = length( kUv );
  if ( rK < 1.85 ) {
    float innerEnv = 1.0 - smoothstep( 1.22, 1.82, rK );
    float ang = atan( kUv.y, kUv.x );
    float swirl = ang + spiral * 1.45 * ( 1.0 - smoothstep( 0.08, 0.95, rK ) ) + wA * 0.55;
    float radialEnv = smoothstep( 0.08, 0.24, rK ) * ( 1.0 - smoothstep( 0.72, 1.08, rK ) );
    float aaStriae = smoothstep( 0.26, 0.04, fwNav ) * nearMacro;
    float puckers = ( 0.55 * sin( swirl * 5.0 + wB * 1.8 ) + 0.45 * sin( swirl * 8.0 - wFine * 2.2 ) ) * radialEnv * aaStriae;

    if ( isOutie > 0.5 ) {
      // Outie micro-relief: sharp annular moat crease (rK = 0.80) + central cord-scar dimple (rK = 0.0).
      float uMoat = ( rK - 0.80 ) / max( 0.14, fwNav * 1.3 );
      float moatSulcus = exp( -0.5 * uMoat * uMoat ) * innerEnv;
      float uCenter = rK / max( 0.16, fwNav * 1.3 );
      float centerDimple = exp( -0.5 * uCenter * uCenter ) * innerEnv;
      heightM += ( -0.00028 * moatSulcus - 0.00018 * centerDimple ) * depthSc * nearMid + 0.00011 * puckers * innerEnv;
      cavityAO += ( 0.30 * moatSulcus + 0.16 * centerDimple ) * depthSc;
      cicatrix += smoothstep( 1.05, 0.25, rK ) * 0.55 * innerEnv;
      roughAdd += 0.10 * moatSulcus;
    } else {
      // Innie micro-relief: sub-pixel fossa bowl deepening + annular mamelon ring sulcus (rK = 0.42).
      float uMam = ( rK - 0.42 ) / max( 0.12, fwNav * 1.3 );
      float mamelonRing = exp( -0.5 * uMam * uMam ) * clamp( papilla * 2.2, 0.25, 1.0 ) * innerEnv;
      float pitBowl = exp( -0.5 * pow( rho / 0.74, 2.2 ) ) * innerEnv;
      heightM += ( -0.00024 * mamelonRing - 0.00022 * pitBowl ) * depthSc * nearMid + 0.00010 * puckers * depthSc * innerEnv;
      cavityAO += ( 0.32 * pitBowl + 0.16 * mamelonRing ) * clamp( depthSc, 0.55, 1.30 );
      cicatrix += smoothstep( 0.98, 0.20, rho ) * 0.65 * innerEnv;
      roughAdd += 0.12 * pitBowl;
    }
  }

  // Layer 3: Delicate horizontal periumbilical skin-laxity micro-creases (+-0.055 mm) emerging with age (ageT).
  if ( ageT > 0.05 && nearMacro > 0.01 && rho > 0.55 && rho < 1.85 ) {
    float aaAge = smoothstep( 0.22, 0.04, fwNav ) * nearMacro;
    float laxFold = sin( ( uvW.y * 5.5 + wA * 1.4 ) * 3.14159 );
    float ringWindow = smoothstep( 0.55, 0.82, rho ) * ( 1.0 - smoothstep( 1.48, 1.85, rho ) );
    float uLax = ( rho - 1.12 ) / 0.26;
    float laxEnv = exp( -0.5 * uLax * uLax ) * ringWindow * ( 1.0 - smoothstep( 0.55, 1.15, abs( uvW.y ) ) );
    heightM += laxFold * laxEnv * ageT * aaAge * 0.000055;
  }

  return vec4(
    heightM * softMask,
    clamp( cavityAO * softMask, 0.0, 0.68 ),
    clamp( cicatrix * softMask, 0.0, 0.85 ),
    clamp( roughAdd * softMask, 0.0, 0.24 )
  );
}
`;
