// Unified production hair API (`createHair`) and multi-character LOD & frame-budget manager (`createHairBudgetManager`).
//
// Combines:
//   - Data-driven groom compilation & style/melanin/greying reconfiguration (`hairGroom.js`, `hairLook.js`)
//   - NeDO incremental-potential rod physics with WASM SIMD, DER curly twist, per-bone SDF collision (`hairMotion.js`)
//   - Shared `WindField` (Kaimal gusts, divergence-free curl turbulence, SDF wind shadow, hair self-shielding)
//   - Zero-upload GPU guide-texture ribbon deformation + optional 50k+ camera-facing micro-strand tier (`hairGpu.js`)
//   - Optional 4-slice key-light Deep Opacity Maps (`hairDeepOpacity.js`) and WebGPU compute tier (`nedo/rodsGpu.js`)
//   - Automatic `hero` / `mid` / `far` LOD switching and multi-character per-frame CPU budget enforcement

import * as THREE from 'three';
import { buildRealisticHair } from './hairLook.js';
import { HAIR, createHairMotion, loadHairRodsWasm } from './hairMotion.js';
import { buildGpuHairStrands } from './hairGpu.js';
import { createHairDeepOpacity } from './hairDeepOpacity.js';
import { WebGpuRodRunner } from './nedo/rodsGpu.js';
import { WIND_PRESETS, WindField, createWindField } from './wind.js';

export { WIND_PRESETS, WindField, createWindField, loadHairRodsWasm };

const LOD_CONFIGS = Object.freeze({
  hero: Object.freeze({ guides: 220, rate: 180, simEvery: 1, useStrands: true }),
  mid: Object.freeze({ guides: 52, rate: 120, simEvery: 1, useStrands: false }),
  far: Object.freeze({ guides: 0, rate: 0, simEvery: 0, useStrands: false }),
});

function resolveWindInput(windInput, collider = null) {
  if (!windInput) return { windField: null, windArg: null };
  if (windInput instanceof WindField) {
    if (collider && !windInput.collider) windInput.attachCollider(collider);
    return { windField: windInput, windArg: windInput };
  }
  if (typeof windInput === 'function') {
    return { windField: null, windArg: windInput };
  }
  if (typeof windInput === 'string') {
    const wf = createWindField({ preset: windInput, collider });
    return { windField: wf, windArg: wf };
  }
  if (typeof windInput === 'object') {
    const wf = createWindField({ ...windInput, collider: windInput.collider ?? collider });
    return { windField: wf, windArg: wf };
  }
  return { windField: null, windArg: null };
}

/**
 * Create a complete production hair controller for a `character` built by `createHuman` / `buildHuman`.
 */
export function createHair(people, character, {
  style = null,
  color = null,
  groom = null,
  lod = 'hero',
  wind = null,
  set = HAIR,
  rate = null,
  guides = null,
  gpuDeform = true,
  worker = false,
  strands = false,
  strandCount = 52000,
  deepOpacity = false,
  deepOpacityOptions = {},
  webgpuDevice = null,
  useSdf = true,
  exact = false,
  skin = null,
  over = [],
  hat = null,
} = {}) {
  // Rebuild character scalp hair meshes if style, color, or custom groom JSON was passed
  if (style !== null || color !== null || groom !== null) {
    character.params ??= {};
    character.params.hair ??= {};
    if (style !== null) character.params.hair.style = style;
    if (color !== null) character.params.hair.color = color;
    const oldScalp = (character.hairMeshes ?? []).filter((m) => !m.userData?.isBeard);
    const beardOnly = (character.hairMeshes ?? []).filter((m) => m.userData?.isBeard);
    const parent = oldScalp[0]?.parent ?? character.human?.root ?? null;
    for (const m of oldScalp) {
      m.removeFromParent();
      m.geometry?.dispose?.();
    }
    const rebuilt = buildRealisticHair(character, { groomSpec: groom }) ?? [];
    if (parent) for (const m of rebuilt) parent.add(m);
    character.hairMeshes = [...rebuilt, ...beardOnly];
  }

  const scalpMeshes = (character.hairMeshes ?? []).filter((m) => m.geometry?.getAttribute('hairTang') && !m.userData?.isBeard);
  const rootGroup = new THREE.Group();
  rootGroup.name = 'hair';

  let currentLod = LOD_CONFIGS[lod] ? lod : 'hero';
  let { windField, windArg } = resolveWindInput(wind);
  let motion = null;
  let gpuStrandsObj = null;
  let domObj = deepOpacity ? createHairDeepOpacity(deepOpacityOptions) : null;
  let webgpuRunner = null;
  let frameCounter = 0;

  function buildTier(tierName) {
    if (gpuStrandsObj) {
      gpuStrandsObj.mesh.removeFromParent();
      gpuStrandsObj.dispose();
      gpuStrandsObj = null;
    }
    if (webgpuRunner) {
      webgpuRunner.dispose();
      webgpuRunner = null;
    }
    if (motion) {
      motion.group.removeFromParent();
      motion.dispose();
      motion = null;
    }

    currentLod = LOD_CONFIGS[tierName] ? tierName : 'hero';
    if (!scalpMeshes.length) return;

    const cfg = LOD_CONFIGS[currentLod];
    if (currentLod === 'far') {
      // Far LOD: zero physics CPU cost; restore native hardware-skinned scalp hair meshes
      for (const m of scalpMeshes) m.visible = true;
      return;
    }

    motion = createHairMotion(people, character, {
      guides: guides ?? cfg.guides,
      rate: rate ?? cfg.rate,
      set,
      exact,
      skin,
      over,
      hat,
      wind: windArg,
      useSdf,
      gpuDeform,
      worker,
    });
    if (!motion) return;

    if (windField && motion.collider && typeof motion.collider.signedDistance === 'function') {
      windField.attachCollider(motion.collider);
    }

    rootGroup.add(motion.group);

    if (strands && cfg.useStrands) {
      gpuStrandsObj = buildGpuHairStrands(character, motion.strands, {
        strandCount,
        guideTex: motion.gpuDeformer?.guideTex ?? null,
      });
      if (gpuStrandsObj) {
        for (const d of motion.drawn) d.visible = false;
        motion.group.add(gpuStrandsObj.mesh);
      }
    }

    if (domObj) {
      for (const d of motion.drawn) domObj.attachMaterial(d.material);
      if (gpuStrandsObj) domObj.attachMaterial(gpuStrandsObj.mesh.material);
    }

    if (webgpuDevice && !motion.strands.hasActiveTwist()) {
      webgpuRunner = new WebGpuRodRunner(webgpuDevice, motion.strands);
    }
  }

  buildTier(currentLod);

  const stats = {
    get lod() { return currentLod; },
    get guides() { return motion?.stats.guides ?? 0; },
    get points() { return motion?.stats.points ?? 0; },
    get ribbons() { return motion?.stats.ribbons ?? 0; },
    get strandCount() { return gpuStrandsObj?.strandCount ?? 0; },
    get collider() { return motion?.stats.collider ?? 'none'; },
    get gpuDeform() { return motion?.stats.gpuDeform ?? false; },
    get deepest() { return motion?.stats.deepest ?? 0; },
    get strain() { return motion?.stats.strain ?? 0; },
    get ms() { return motion?.stats.ms ?? 0; },
    get drawMs() { return motion?.stats.drawMs ?? 0; },
    get substeps() { return motion?.stats.substeps ?? 0; },
    get adaptiveBoosts() { return motion?.stats.adaptiveBoosts ?? 0; },
    get strainClamps() { return motion?.stats.strainClamps ?? 0; },
    get velocityClamps() { return motion?.stats.velocityClamps ?? 0; },
    get cuts() { return motion?.stats.cuts ?? 0; },
  };

  const controller = {
    group: rootGroup,
    character,
    get motion() { return motion; },
    get strands() { return motion?.strands ?? null; },
    get windField() { return windField; },
    get gpuStrands() { return gpuStrandsObj; },
    get deepOpacity() { return domObj; },
    get webgpuRunner() { return webgpuRunner; },
    get lod() { return currentLod; },
    stats,

    update(dt, { draw = true, renderer = null } = {}) {
      frameCounter++;
      if (!motion || currentLod === 'far') return controller;
      motion.update(dt, { draw });
      if (gpuStrandsObj && draw) {
        const wVec = windField ? windField.sample(0, 1.6, 0, frameCounter * dt) : null;
        gpuStrandsObj.update(motion.strands, wVec, frameCounter * dt);
      }
      if (domObj && renderer && draw) {
        domObj.update(renderer, rootGroup);
      }
      return controller;
    },

    preroll(seconds = 1.0, poseFn = null, stepDt = 1 / 60) {
      motion?.preroll(seconds, poseFn, stepDt);
      if (gpuStrandsObj && motion) gpuStrandsObj.update(motion.strands, null, 0);
      return controller;
    },

    settle(seconds = 1.5) {
      motion?.settle(seconds);
      if (gpuStrandsObj && motion) gpuStrandsObj.update(motion.strands, null, 0);
      return controller;
    },

    pause() { motion?.pause(); return controller; },
    resume() { motion?.resume(); return controller; },
    get paused() { return motion?.paused ?? false; },

    get timeScale() { return motion?.timeScale ?? 1; },
    set timeScale(s) { if (motion) motion.timeScale = s; },

    setWind(nextWind) {
      const res = resolveWindInput(nextWind, motion?.collider ?? null);
      windField = res.windField;
      windArg = res.windArg;
      if (motion) motion.wind = windArg;
      return controller;
    },

    setLod(nextLod) {
      if (nextLod && LOD_CONFIGS[nextLod] && nextLod !== currentLod) {
        buildTier(nextLod);
      }
      return controller;
    },

    syncCpu() {
      motion?.syncCpu();
      return controller;
    },

    reset() {
      frameCounter = 0;
      motion?.reset();
      return controller;
    },

    dispose() {
      if (gpuStrandsObj) { gpuStrandsObj.dispose(); gpuStrandsObj = null; }
      if (webgpuRunner) { webgpuRunner.dispose(); webgpuRunner = null; }
      if (domObj) { domObj.dispose(); domObj = null; }
      if (motion) { motion.dispose(); motion = null; }
      rootGroup.removeFromParent();
    },
  };

  return controller;
}

/**
 * Multi-character LOD & global per-frame simulation budget manager (Phase 6.4).
 * Assigns `hero` / `mid` / `far` tiers dynamically by camera distance, visibility, and total ms budget.
 */
export function createHairBudgetManager({
  budgetMs = 2.5,
  maxHeroes = 2,
  heroDistance = 2.8,
  midDistance = 7.5,
} = {}) {
  const entries = new Set();
  const _headPos = new THREE.Vector3();
  const _camPos = new THREE.Vector3();

  return {
    get size() { return entries.size; },
    register(hairController, { priority = 0 } = {}) {
      const entry = { hair: hairController, priority, lastMs: 0.5, dist: 0 };
      entries.add(entry);
      return () => entries.delete(entry);
    },
    unregister(hairController) {
      for (const e of entries) if (e.hair === hairController) entries.delete(e);
    },
    updateAll(dt, cameraOrPosition = null, options = {}) {
      if (!entries.size) return { totalMs: 0, heroCount: 0, midCount: 0, farCount: 0 };
      let hasCam = false;
      if (cameraOrPosition) {
        hasCam = true;
        if (cameraOrPosition.isCamera || cameraOrPosition.position) _camPos.copy(cameraOrPosition.position);
        else if (Array.isArray(cameraOrPosition)) _camPos.set(cameraOrPosition[0], cameraOrPosition[1], cameraOrPosition[2]);
      }

      const list = [...entries];
      for (const e of list) {
        const headBone = e.hair.character?.human?.byName?.Bip01_Head;
        if (hasCam && headBone) {
          headBone.getWorldPosition(_headPos);
          e.dist = _headPos.distanceTo(_camPos);
        } else {
          e.dist = 0;
        }
      }
      list.sort((a, b) => (b.priority - a.priority) || (a.dist - b.dist));

      let spentMs = 0, heroCount = 0, midCount = 0, farCount = 0;
      for (const e of list) {
        const visible = e.hair.character?.human?.root?.visible !== false;
        let targetLod = 'far';
        if (visible) {
          if ((!hasCam || e.dist <= heroDistance) && heroCount < maxHeroes && spentMs + e.lastMs <= budgetMs) {
            targetLod = 'hero';
          } else if ((!hasCam || e.dist <= midDistance) && spentMs + 0.35 <= budgetMs * 1.25) {
            targetLod = 'mid';
          }
        }
        e.hair.setLod(targetLod);
        const t0 = performance.now();
        e.hair.update(dt, options);
        const elapsed = performance.now() - t0;
        if (targetLod !== 'far') e.lastMs = 0.7 * e.lastMs + 0.3 * elapsed;
        spentMs += elapsed;
        if (targetLod === 'hero') heroCount++;
        else if (targetLod === 'mid') midCount++;
        else farCount++;
      }
      return { totalMs: spentMs, heroCount, midCount, farCount };
    },
  };
}
