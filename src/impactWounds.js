// Force-driven impact wounds: maps `impacts` (and optional `trauma`) from `src/ragdoll.js`
// to entries for `character.damages.add`.
//
// Preserves mild bruises, grazes, scratches, and rashes on low-speed falls while producing deep
// compound `flesh_wound` lacerations (exposing subcutaneous fat, muscle, tendon, or cortical bone
// via `src/damage.js` subsurface stratigraphy) and large fracture hematomas (`bruise`) in
// high-energy impacts such as car collisions.

const clamp = (x, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, x));
/** Finely shaped: smaller wounds, closer together. */
const fine = (p) => /Head|Hand/.test(p.segment);
const apart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** Where each kind of damage begins, and where it is as bad as it gets. Work of friction in J/m2, pressure in Pa, squeeze as a share of the tissue. */
export const THRESHOLDS = Object.freeze({
  rash: Object.freeze([500, 5000]),
  graze: Object.freeze([2000, 20000]),
  bruise: Object.freeze([0.55, 0.93]),
  split: Object.freeze([6e5, 2.2e6]),
});
/** Base per-type caps so one kind does not crowd out the others. */
const MOST_BASE = { flesh_wound: 3, light_wound: 13, scratch: 4, bruise: 11, rash: 4 };
const MOST_SEVERE = { flesh_wound: 10, light_wound: 12, scratch: 5, bruise: 14, rash: 4 };
const share = (x, [from, to]) => clamp((x - from) / (to - from));

/** How far around a point (m) the skin went through at least `part` of the same, along the drag and across it. */
function patch(points, p, of, part = 0.45, reach = 0.05) {
  const l = Math.hypot(...p.drag), d = l > 0 ? p.drag.map((x) => x / l) : null;
  let along = 0, across = 0, n = 0;
  for (const q of points) {
    if (q.segment !== p.segment || apart(q.position, p.position) > reach || of(q) < part * of(p)) continue;
    const o = q.position.map((x, c) => x - p.position[c]);
    const a = d ? Math.abs(o[0] * d[0] + o[1] * d[1] + o[2] * d[2]) : 0;
    along = Math.max(along, a);
    across = Math.max(across, Math.sqrt(Math.max(0, apart(q.position, p.position) ** 2 - a * a)));
    n++;
  }
  return { along, across, n };
}

/** The way the hardest pressed skin around a point runs, across the skin: the edge of the bone below it. */
function ridge(points, p, reach = 0.024) {
  const n = p.normal, l = Math.hypot(...n) || 1, m = n.map((x) => x / l);
  const e = Math.abs(m[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const u = [e[1] * m[2] - e[2] * m[1], e[2] * m[0] - e[0] * m[2], e[0] * m[1] - e[1] * m[0]];
  const ul = Math.hypot(...u) || 1, a = u.map((x) => x / ul);
  const b = [m[1] * a[2] - m[2] * a[1], m[2] * a[0] - m[0] * a[2], m[0] * a[1] - m[1] * a[0]];
  let xx = 0, xy = 0, yy = 0;
  for (const q of points) {
    if (q.segment !== p.segment || apart(q.position, p.position) > reach) continue;
    const o = q.position.map((x, c) => x - p.position[c]);
    const x = o[0] * a[0] + o[1] * a[1] + o[2] * a[2];
    const y = o[0] * b[0] + o[1] * b[1] + o[2] * b[2];
    const w = Math.sqrt(Math.max(0, q.pressure)) * q.area;
    xx += w * x * x; xy += w * x * y; yy += w * y * y;
  }
  const t = 0.5 * Math.atan2(2 * xy, xx - yy);
  return a.map((x, c) => x * Math.cos(t) + b[c] * Math.sin(t));
}

/** The same points, each sharing what it went through with the skin around it: one corner of the mesh is not a wound. */
function shared(impacts) {
  const near = new Map(), cell = 0.03;
  const key = (p, i = 0, j = 0, k = 0) => `${p.segment}|${Math.floor(p.position[0] / cell) + i},${Math.floor(p.position[1] / cell) + j},${Math.floor(p.position[2] / cell) + k}`;
  for (const p of impacts) {
    const k = key(p);
    if (!near.has(k)) near.set(k, []);
    near.get(k).push(p);
  }
  return impacts.map((p) => {
    const s = fine(p) ? 0.007 : 0.013;
    const sum = { work: 0, pressure: 0, squeeze: 0, slide: 0 };
    const thin = p.segment === 'Head' ? 3 : 1;
    const drag = [0, 0, 0];
    let weight = 0;
    for (let i = -1; i < 2; i++) for (let j = -1; j < 2; j++) for (let k = -1; k < 2; k++) {
      for (const q of near.get(key(p, i, j, k)) ?? []) {
        const w = q.area * Math.exp(-(apart(p.position, q.position) ** 2) / (2 * s * s));
        weight += w;
        for (const f in sum) sum[f] += w * q[f];
        for (let c = 0; c < 3; c++) drag[c] += w * q.drag[c];
      }
    }
    const whole = Math.max(weight, 2 * Math.PI * s * s * 0.6);
    return {
      ...p,
      work: (thin * sum.work) / whole, // the skin of a face is thin and tears sooner
      pressure: sum.pressure / whole,
      squeeze: sum.squeeze / weight,
      slide: sum.slide / weight,
      drag,
      // Keep original unsmoothed breaking telemetry so compound fractures & force ratios aren't diluted
      forceN: p.forceN ?? 0,
      maxForceN: p.maxForceN ?? 0,
      loadRatio: p.loadRatio ?? 0,
      collider: p.collider ?? null,
    };
  });
}

/** The strongest points, none closer than `gap(p)` to a stronger one. */
function peaks(points, of, gap) {
  const kept = [];
  for (const p of [...points].sort((a, b) => of(b) - of(a))) {
    if (kept.every((k) => apart(k.position, p.position) > gap(k))) kept.push(p);
  }
  return kept;
}

/**
 * Wounds of a fall or collision, the worst first. `most`: how many at most (a body can carry 32).
 * Every entry says why it is there: `because` holds the numbers of the point it came from.
 * Every entry keeps `first` (seconds when that skin point first contacted) for progressive playback.
 */
export function woundsFromImpacts(felt, { most = 30, ageHours = 0, seed = 7, trauma = null } = {}) {
  if (!felt || !felt.length) return [];
  const cap = Math.min(32, most);
  const impacts = shared(felt);
  const bare = impacts.filter((p) => p.cover === 'skin');
  const severeTrauma = Boolean((trauma?.summary?.brokenBoneCount ?? 0) > 0 || (trauma?.summary?.brokenTendonCount ?? 0) > 0);
  const MOST = severeTrauma ? MOST_SEVERE : MOST_BASE;
  const wounds = [];

  const hasDeepBreak = (p) => {
    if (!trauma) return false;
    if (p.boneId && trauma.bones?.[p.boneId]?.broken) return true;
    if (p.tendonId && trauma.tendons?.[p.tendonId]?.broken) return true;
    if (p.muscleId && trauma.muscles?.[p.muscleId]?.broken) return true;
    return false;
  };

  const deepBreakTime = (p) => {
    if (!trauma) return p.first ?? 0;
    const times = [];
    if (p.boneId && trauma.bones?.[p.boneId]?.brokenAt != null) times.push(trauma.bones[p.boneId].brokenAt);
    if (p.tendonId && trauma.tendons?.[p.tendonId]?.brokenAt != null) times.push(trauma.tendons[p.tendonId].brokenAt);
    if (p.muscleId && trauma.muscles?.[p.muscleId]?.brokenAt != null) times.push(trauma.muscles[p.muscleId].brokenAt);
    if (!times.length) return p.first ?? 0;
    return Math.min(...times);
  };

  const segCap = (segment, type) => {
    if (segment === 'Head') return ({ light_wound: 6, bruise: 4, flesh_wound: severeTrauma ? 3 : 2 }[type] ?? 2);
    if (segment.endsWith('Hand')) return 2;
    if (severeTrauma && (type === 'flesh_wound' || type === 'bruise')) return 2;
    return 1;
  };

  const add = (type, list, make) => {
    const n = {};
    for (const p of list) {
      if (Object.values(n).reduce((s, x) => s + x, 0) >= MOST[type]) break;
      if ((n[p.segment] ?? 0) >= segCap(p.segment, type)) continue;
      const w = make(p);
      if (!w) continue;
      n[p.segment] = (n[p.segment] ?? 0) + 1;
      const l = Math.hypot(...p.drag);
      wounds.push({
        type,
        position: [...p.position],
        normal: [...p.normal],
        tangent: l > 1e-9 ? p.drag.map((x) => x / l) : [0, 1, 0],
        angle: 0,
        ageHours,
        first: p.first ?? 0,
        seed: seed + wounds.length * 41,
        ...w,
        segment: p.segment,
        because: {
          squeeze: p.squeeze,
          pressure: p.pressure,
          work: p.work,
          slide: p.slide,
          forceN: p.forceN,
          maxForceN: p.maxForceN,
          loadRatio: p.loadRatio,
          collider: p.collider,
        },
      });
    }
  };

  const work = (p) => p.work;
  const gap = (p) => (fine(p) ? 0.026 + 0.25 * p.slide : 0.07);

  // 1. Skin splitting & compound lacerations (bare skin breaking OR severe blunt rupture through cloth)
  const splitCandidates = impacts.filter((p) => {
    if (p.cover === 'skin') {
      if (p.loadRatio >= 1.0) return true;
      if (p.bony > 0.6 && p.pressure > THRESHOLDS.split[0]) return true;
      return false;
    }
    if (p.cover === 'cloth') {
      // Compound laceration through clothing only in severe high-energy impacts
      return p.loadRatio >= 1.15 && p.pressure > 2.4 * THRESHOLDS.split[0];
    }
    return false;
  });

  add('flesh_wound', peaks(splitCandidates, (p) => Math.max(p.pressure, p.loadRatio * THRESHOLDS.split[0]) * (p.segment === 'Head' ? 1.3 : 1) * (hasDeepBreak(p) ? 1.25 : 1), () => 0.065), (p) => {
    const s = share(p.pressure, THRESHOLDS.split);
    const over = Math.max(p.loadRatio || 1, p.pressure / THRESHOLDS.split[0]);
    const deepBreak = hasDeepBreak(p);

    // High-energy crash / compound laceration: gape deep enough to expose fat, muscle, tendon, or bone
    if (over > 1.6 || (deepBreak && over > 1.25)) {
      const k = clamp((Math.max(over, deepBreak ? 1.7 : over) - 1.3) / 2.2, 0, 1);
      return {
        split: true,
        compound: p.cover === 'cloth' || deepBreak,
        severity: clamp(0.85 + 0.13 * k, 0.85, 0.98),
        tangent: ridge(impacts, p),
        length: (0.025 + 0.043 * k) * (fine(p) ? 0.72 : 1),
        width: (0.006 + 0.0075 * k) * (fine(p) ? 0.75 : 1),
        first: deepBreak ? Math.min(p.first ?? 0, deepBreakTime(p)) : (p.first ?? 0),
      };
    }

    const skin = p.soft - 0.009 * (1 - p.bony);
    const deep = clamp((skin / 0.65 - 0.0022) / 0.0105, 0.02, 0.8);
    if (deep < 0.25) {
      // Never emit `light_wound` for a blunt split without grazing friction work
      if (p.work >= THRESHOLDS.graze[0]) {
        return { type: 'light_wound', split: true, severity: 1, tangent: ridge(impacts, p), radiusU: 0.008 + 0.005 * s, radiusV: 0.0034 };
      }
      return {
        split: true,
        severity: clamp(0.35 + 0.20 * s, 0.35, 0.55),
        tangent: ridge(impacts, p),
        length: (0.012 + 0.010 * s) * (fine(p) ? 0.8 : 1),
        width: 0.0034,
      };
    }
    return {
      split: true,
      severity: deep ** (1 / 1.15),
      tangent: ridge(impacts, p),
      length: (0.013 + 0.012 * s) * (fine(p) ? 0.8 : 1),
      width: fine(p) ? 0.004 : 0.0046,
    };
  });

  // 2. Road-rash / directional grazes on bare skin
  const isSplit = (p) => wounds.some((w) => w.split && apart(w.position, p.position) < 0.012);
  add('light_wound', peaks(bare.filter((p) => p.work > THRESHOLDS.graze[0] && !isSplit(p)), work, gap), (p) => {
    const s = share(p.work, THRESHOLDS.graze);
    const a = patch(bare, p, work, 0.45, p.segment === 'Head' ? 0.018 : 0.05);
    const small = p.segment === 'Head' ? 0.85 : fine(p) ? 0.55 : 1;
    const highEnergy = clamp((p.work / THRESHOLDS.graze[1]) - 0.5, 0, 1);
    return {
      severity: 0.55 + 0.45 * Math.sqrt(s),
      radiusU: clamp(a.along + 0.25 * p.slide, 0.009, 0.034 + 0.022 * highEnergy) * small,
      radiusV: clamp(a.across, 0.007, 0.021 + 0.012 * highEnergy) * small,
    };
  });

  // 3. Multi-track directional scratches
  add('scratch', peaks(bare.filter((p) => p.slide > 0.03 && p.work > 0.25 * THRESHOLDS.graze[0]), (p) => p.slide * Math.sqrt(p.work), gap), (p) => {
    if (wounds.some((w) => w.type === 'light_wound' && apart(w.position, p.position) < 0.6 * w.radiusU)) return null;
    return {
      severity: 0.6 + 0.4 * share(p.work, THRESHOLDS.graze),
      length: clamp(p.slide * 0.45, 0.014, fine(p) ? 0.026 : 0.065),
      width: 0.0014,
      tracks: 2 + (p.slide > 0.15 ? 1 : 0),
    };
  });

  // 4. Friction rash around grazes
  add('rash', peaks(bare.filter((p) => p.work > THRESHOLDS.rash[0] && !wounds.some((w) => w.type === 'light_wound' && apart(w.position, p.position) < 0.5 * gap(p))), work, (p) => gap(p) * 1.5), (p) => {
    const a = patch(bare, p, work, 0.12, 0.08), small = fine(p) ? 0.6 : 1;
    return {
      severity: 0.45 + 0.45 * share(p.work, THRESHOLDS.rash),
      radiusU: clamp(a.along * 1.2 + 0.3 * p.slide, 0.016, 0.05) * small,
      radiusV: clamp(a.across * 1.2, 0.013, 0.036) * small,
    };
  });

  // 5. Subcutaneous bruises & deep fracture/rupture hematomas
  const crush = (p) => {
    const base = p.squeeze * (0.8 + 0.2 * p.bony);
    const boost = hasDeepBreak(p) ? 0.35 : 0;
    return base + boost;
  };
  add('bruise', peaks(impacts.filter((p) => p.cover !== 'shoe' && crush(p) > THRESHOLDS.bruise[0]), crush, (p) => (fine(p) ? 0.03 : 0.065)), (p) => {
    const c = crush(p);
    const deepBreak = hasDeepBreak(p);
    const a = patch(impacts, p, crush, 0.72, 0.075);
    const maxR = c > 1.1 || deepBreak ? 0.058 : 0.034;
    const r = clamp(0.5 * (a.along + a.across) + (deepBreak ? 0.014 : 0.006), 0.012, maxR) * (fine(p) ? 0.75 : 1);
    const sev = clamp(
      (0.45 + 0.55 * share(c, THRESHOLDS.bruise)) * (p.cover === 'cloth' ? (deepBreak ? 0.96 : 0.8) : 1),
      0.45,
      0.98,
    );
    return {
      severity: sev,
      radiusU: r,
      radiusV: r * 0.80,
    };
  });

  const weight = { flesh_wound: 1.5, light_wound: 1.3, bruise: 1, scratch: 0.95, rash: 0.7 };
  const rank = (w) => (w.compound ? 2.1 : w.split ? weight.flesh_wound : w.severity * weight[w.type]);
  return wounds.sort((a, b) => rank(b) - rank(a)).slice(0, cap);
}
