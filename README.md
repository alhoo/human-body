# human-body

Parametric adult human body generator for [Three.js](https://threejs.org/) (`>=0.180.0`): 47 DNA genes produce rigged 32,520-vertex adult bodies (~5 ms per mesh) with internal anatomy, WASM joint correctives, elastic-rod hair motion, biomechanical walking/running/turning gait, procedural and baked motion clips, FACS facial expressions, stationary 3D moles and birthmarks, six biological skin damage families, conformal jewellery, live wristwatches, piercings, and 1D NeDO necklace draping.

- **Live:** <https://www.anomalia.io/human-body/> (the armpit, wind, film and Movement Lab demos need WebAssembly, which that site's security policy blocks, so they run only in a local copy)
- **License:** [Apache License 2.0](LICENSE) (third-party data and model attributions in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); the film's soundtrack is not included, see there)
- **Node:** `>=20.0.0` (ES modules, zero runtime API keys)
- **Public motion:** Original procedural loops, bundled physics-optimized Shuffle and Salsa motion loops (`model/clips/`), and user-supplied motion JSON clips via `human-body/motion`. Restricted AIST++ dance references are excluded from this public release.

---

## Install

The package is not on npm: the `human-body` there is another project. Install it from GitHub:

```bash
npm install github:alhoo/human-body three
```

To run the demos and tests, clone the repository instead:

```bash
git clone https://github.com/alhoo/human-body.git
cd human-body
npm install
```

## Local demos and website

Start the built-in zero-dependency HTTP server (supports byte-range seeking for MP4 video playback):

```bash
npm run serve
```

Then open:

- <http://127.0.0.1:8833/site/> — website with the 73-second film, rendered by the engine
- <http://127.0.0.1:8833/demo/index.html> — parametric body shape sliders & skin marks
- <http://127.0.0.1:8833/demo/anatomy.html> — internal anatomy viewer with live cross-section planes
- <http://127.0.0.1:8833/demo/wardrobe.html> — clothes sewn from patterns and draped on the body: T-shirt, long sleeve, scrubs, field jacket, plaid wool jacket, flannel shirt, trench coat, floral dress, running and training kit, cargos, pleated mini, knitted beanie; standing and walking
- <http://127.0.0.1:8833/demo/damage.html> — dermatological skin damage lab (inflict, inspect & heal)
- <http://127.0.0.1:8833/demo/collision.html> — car collision & multi-tissue trauma lab (skin, tendons, muscles, bones)
- <http://127.0.0.1:8833/demo/lipsync.html> — interactive lip sync lab (formant voice, hybrid/pure audio, live mic & 15-viseme audition)
- <http://127.0.0.1:8833/demo/shy.html> — interactive look & 7-stage shy beat lab (eye-leads-head tracking, clamped head turn, blush & posture fallback)
- <http://127.0.0.1:8833/demo/wind.html> — production NeDO hair, WindField aerodynamics & GPU micro-strand lab
- <http://127.0.0.1:8833/demo/showcase.html> — the film itself, playing live: the stage that `site/media/showcase.mp4` is recorded from
- <http://127.0.0.1:8833/demo/controller.html> — Movement Lab: write a program in the movement language and watch a body run it (early)
- <http://127.0.0.1:8833/demo/dance/> — soft tissue and satin in motion, after baking it (below)

### Bake the dance

The dance demo and one act of the live film play back a simulation that is too large for the repository. Compute it on your own computer:

```bash
npm run bake
```

This builds the solver with `clang` and writes about 750 MB to `demo/dance/out/`. Expect 20 minutes or more. Finished steps are kept if you run it again; `npm run bake -- --force` starts over. It needs macOS with the Xcode command line tools, or Linux with `clang` and `libblocksruntime-dev`. The Linux path is new and has only been tried on macOS so far (`NEDO_PORTABLE=1 npm run bake`). Details: [demo/dance/README.md](demo/dance/README.md).

---

## Quickstart

### 1. Shape & Tape Measurements (`human-body/dna`, `human-body/shape`)

```js
import { decodePerson, sampleDNA } from 'human-body/dna';
import { buildBody, parseBody } from 'human-body/shape';

const model = await (await fetch('/node_modules/human-body/model/model.json')).json();
const body = parseBody(
  model,
  await (await fetch('/node_modules/human-body/model/female.bin')).arrayBuffer(),
);
const person = decodePerson(model, sampleDNA(17), { kind: 'woman' });
// person: sex, age, height (m), weight (kg), bmi, fat (RFM), tape measurements, shape weights
const { positions } = buildBody(body, person); // Float32Array (32,520 * 3), soles at y = 0
```

### 2. Full Character with Gait, Correctives, Production Hair & Wind (`human-body/character`, `human-body/gait`, `human-body/correctives`, `human-body/hair`, `human-body/wind`)

```js
import { createHuman, loadHumans } from 'human-body/character';
import { createGait, loadGait } from 'human-body/gait';
import { bendCharacter, loadCorrectives } from 'human-body/correctives';
import { createHair, createHairBudgetManager, createWindField, loadHairRodsWasm } from 'human-body/hair';

const [people, gaitData, correctives] = await Promise.all([
  loadHumans(),
  loadGait(),
  loadCorrectives(),
  loadHairRodsWasm(), // optional SIMD128 f64 WASM accelerator for NeDO hair rods
]);

const actor = createHuman(people, {
  parent: scene,
  seed: 17,
  kind: 'woman',
  age: 28,
  bmi: 21.5,
  params: { hair: { style: 'ponytail', color: '#241811' } },
  skinMarks: { moleDensity: 1.2 },
  adornments: 'formal',
});

// A lean, semi-muscular man: 1.82 m, 79.5 kg, 12 % body fat. Anything given explicitly wins over the build.
const athlete = createHuman(people, { parent: scene, build: 'athletic', seed: 17, age: 30 });
// Muscle relief by itself, on any man: 0 (smooth, the default) to 1.5
const toned = createHuman(people, { parent: scene, kind: 'man', seed: 31, bmi: 23, muscleTone: 0.6 });
actor.root.scale.setScalar(1 / actor.scaleFactor);

const gait = createGait(gaitData, actor, { seed: 17, variation: 0.45 });
const walk = gait.at(gait.preferred); // or gait.run(3.2, { turn: -0.3 })
const bend = bendCharacter(people, correctives, actor.character);
const wind = createWindField({ preset: 'breeze', speed: 4.5, gustiness: 0.30, turbulence: 0.24 });
const hair = createHair(people, actor.character, {
  lod: 'hero',       // 'hero' | 'mid' | 'far' (or manage crowds via createHairBudgetManager)
  wind,              // Kaimal gusts + divergence-free 3D curl turbulence + SDF shadow + hair self-shielding
  gpuDeform: true,   // zero-upload float-texture GPU ribbon deformation (< 0.15 ms main-thread upload)
  strands: false,    // set `true` for 50k+ camera-facing sub-pixel anti-aliased GPU micro-strands in close-ups
});
scene.add(hair.group);

// Per frame:
walk.pose(seconds);
bend.update({ live: true }); // `bend.update()` for a still picture: slower, and settled at once
hair.update(dt);
```

### 3. Procedural Motion & JSON Clips (`human-body/motion`)

Play built-in procedural motions (`poseIdle`, `poseSitIdle`, `poseDanceProcedural`), load the bundled **Shuffle** and **Salsa** motion loops (`MOCAP_DANCES` / `loadDanceClip`), or import portable JSON clips retargeted from motion-capture pipelines:

```js
import {
  MOCAP_DANCES,
  createMotionClip,
  loadDanceClip,
  loadMotionClip,
  poseDanceProcedural,
  poseIdle,
  poseSitIdle,
} from 'human-body/motion';

poseIdle(actor, seconds);
poseSitIdle(actor, seconds);
poseDanceProcedural(actor, 'stepBounce', seconds); // 'stepBounce' | 'swayTurn' | 'athleticGroove'

// Bundled Shuffle & Salsa loops (physics-optimized + createPace-smoothed, auto-scaled by leg length):
// Object.keys(MOCAP_DANCES): 'shuffle' | 'shuffleRunningMan' | 'shuffleGroove' | 'salsa' | 'salsaMaleShines' | 'salsaFemaleShines'
const shuffle = createMotionClip(await loadDanceClip('shuffle'), actor);
shuffle.apply(seconds);

const salsa = createMotionClip(await loadDanceClip('salsa'), actor);
salsa.apply(seconds);

const clip = createMotionClip(await loadMotionClip('/clips/walk.json'), actor);
clip.apply(seconds);
```

Expected JSON format for `createMotionClip`:

```json
{
  "fps": 30,
  "duration": 4.0,
  "source": "mocap",
  "loop": true,
  "rootPosition": [[0, 0, 0]],
  "bones": {
    "Bip01_Pelvis": [[0, 0, 0, 1]],
    "Bip01_Spine": [[0, 0, 0, 1]]
  }
}
```

### 4. Realistic Lip Sync (`human-body/lipSync`)

Zero-dependency English G2P, Cohen–Massaro dominance coarticulation, 15-viseme external timeline import (Oculus/Meta OVR, Rhubarb, ARKit/Polly/Azure), multi-band acoustic audio analysis, hybrid text-to-audio alignment, and an articulated 3D tongue inside the oral cavity:

```js
import { createLipSync } from 'human-body/lipSync';

const lipSync = createLipSync(people, actor);
lipSync.setExpression({ smile: 0.45 });
lipSync.speakText('Forty-seven genes shape every adult body.');
// Or analyze real audio / PCM samples (optionally pass `{ text }` for hybrid alignment):
// lipSync.speakAudio(audioBuffer, { text: 'Hello world.' });
// Or stream a live microphone / HTMLMediaElement:
// lipSync.connectAudio(mediaStream);

// Per frame:
lipSync.update(dt);
```

### 5. Internal Anatomy, Skin Marks, Damages & Adornments

- **`human-body/anatomy`, `human-body/anatomyRig`, `human-body/anatomyView`, `human-body/section`** — Fit bones, muscles, organs, and subcutaneous fat inside any adult body envelope, rig them to the skeleton, and slice with arbitrary cross-section planes.
- **`human-body/muscleForce`, `human-body/jointLoads`, `human-body/skinVeil`** — How hard each of about 50 muscles pulls, left and right, while a body moves, worked out from its movement, weight and muscle size. `human-body/squat`, `human-body/lunge`, `human-body/curl` and `human-body/pushUp` make movements to look at, fitted to any body; a walk of `createGait` works too. `view.setEffort(muscleForces(actor, inside, walk).at(t))` lets the muscles of an anatomy view glow by it, and `createSkinVeil(character)` fades the skin above them. See it at `demo/anatomy.html?work=walk` (or `squat`, `lunge`, `curl`, `pushup`).
- **`human-body/beardLook`** — Realistic 3D facial hair (`beard: 'full'` or `{ style, color, grey, length, density, curl, cheekLine, neckLine, moustache, soulPatch }`, plus independent `moustache` / `mustache` and `character.setMoustache(...)` / `character.setMustache(...)`) across 10 beard styles (`none`, `shadow`, `stubble`, `short`, `moustache`, `goatee`, `vanDyke`, `mutton`, `full`, `long`) and 10 moustache styles (`none`, `shadow`, `stubble`, `natural`, `chevron`, `pencil`, `handlebar`, `walrus`, `horseshoe`, `english`) including beardstaches (e.g. `{ beard: 'stubble', moustache: 'chevron' }`), waxed handlebar/english wings, dermal 5-o'clock follicle shadow, androgenic clump atlas, Marschner/Kajiya-Kay strand shading, age-coupled salt-and-pepper greying, collar draping, and live FACS jaw/lip/smile expression lockstep via `character.setBeard(...)`.
- **`human-body/faceExpression`** — FACS facial expression rig driving lids, brows, lashes, cheeks, jaw/dental arches, articulated 3D tongue, speech channels (`lipFunnel`, `lipStretch`, `lipPress`, `lowerLipTuck`, `jawForward`), blush, and cornea-safe blinks.
- **`human-body/skinMarks`** — Procedural dermatological moles and congenital birthmarks anchored in stationary 3D rest space across `head` and `body`.
- **`human-body/damage`** — Six biological lesion families (`bruise`, `rash`, `mosquito_bite`, `scratch`, `light_wound`, `flesh_wound`) with 3D relief sculpting and healing timelines via `character.damages`.
- **`human-body/tissueStrength`, `human-body/ragdoll`, `human-body/impactWounds`** — Per-person maximum surviving forces (`N`) for skin, tendons, muscles, and bones, moving 3D vehicle & primitive impact simulation (live `createImpactWorld` or batch `createRagdoll` / `simulateImpact`), dynamic fracture/rupture mechanics, crash-test telemetry (`headPeakG`, `hic15`), and force-driven skin/deep-tissue wounds.

```js
import { createRagdoll, createVehicleCollider, woundsFromImpacts } from 'human-body';

const car = createVehicleCollider({ kind: 'sedan', speedKmh: 45, position: [-0.85, 0, 0] });
const crash = createRagdoll(actor, { people, duration: 1.6, colliders: [car] });
console.log(crash.trauma.summary.brokenBoneIds, crash.trauma.summary.hic15);
actor.character.damages.add(woundsFromImpacts(crash.impacts, { trauma: crash.trauma }));
```
- **`human-body/adornments` & `human-body/necklaceString`** — Parametric rings, necklaces (with 1D string jump-settle draping), bracelets, anklets, earrings, live-ticking wristwatches (`setWatchTime()`), and 15 anatomical piercing sites via `character.adornments`.
- **`human-body/humanPace`** — Clamps dance loops below peak joint angular speeds recorded from real dancers while keeping arms clear and soles above the floor.
- **`human-body/limits`** — Age- and build-adjusted range-of-motion tables (`personLimits`, `hipFlexionLimit`, `kneeForHip`).

### 6. Movement Language (early) (`human-body/movement`, `human-body/controller`)

A small language for what a body should do ([docs/motion-language.md](docs/motion-language.md)). Programs are parsed, checked against the person's joint ranges and run in fixed steps.

**So far the body moves into positions and holds them** (`go`, `pose`, `hold`, stated angles and contacts). It steps there one limb at a time, leads its weight so that the centre of pressure follows what carries it, and keeps what touches the floor on it. Walking, grasping, jumps, flips, strikes, standing on the hands and reactions are not built; `state.notPerformed` lists what was skipped. It is kinematics, not physics. A way that needs longer than asked is taken longer. Joints keep their speed from step to step and stay within what people can do; in quick wide steps the weight is still not always over what carries it. Planning happens in `play`, on the main thread, and takes from seconds to about a minute. The plan is in [docs/ai-controller-plan.md](docs/ai-controller-plan.md).

```js
import { createLibrary } from 'human-body/movement';
import { createController } from 'human-body/controller';

const library = createLibrary(`
  routine sit_low { arms overhead; knees bent 90; hips bent 80; hold 2s }
`);
// scales the actor to its true size; `skin`: what bendCharacter gave, if it draws the skin, so that flesh meets the floor as drawn
const controller = createController(actor, { library, skin: bend });
const { ok, problems } = controller.play('sit_low');

// Per frame:
controller.update(dt);
```

---

## Subpath Exports

| Subpath | Module |
| --- | --- |
| `human-body` | `src/index.js` |
| `human-body/character` | `src/character.js` |
| `human-body/dna` | `src/dna.js` |
| `human-body/shape` | `src/shape.js` |
| `human-body/muscleTone` | `src/muscleTone.js` |
| `human-body/rig` | `src/rig.js` |
| `human-body/limits` | `src/limits.js` |
| `human-body/gait` | `src/gait.js` |
| `human-body/humanPace` | `src/humanPace.js` |
| `human-body/motion` | `src/motion.js` |
| `human-body/movement` | `src/movement/index.js` |
| `human-body/controller` | `src/controller/index.js` |
| `human-body/correctives` | `src/correctives.js` |
| `human-body/hair` | `src/hair.js` |
| `human-body/hairLook` | `src/hairLook.js` |
| `human-body/hairGroom` | `src/hairGroom.js` |
| `human-body/hairStyles` | `src/hairStyles.js` |
| `human-body/hairMotion` | `src/hairMotion.js` |
| `human-body/wind` | `src/wind.js` |
| `human-body/nedo/rods` | `src/nedo/rods.js` |
| `human-body/nedo/sdf` | `src/nedo/sdf.js` |
| `human-body/beardLook` | `src/beardLook.js` |
| `human-body/faceExpression` | `src/faceExpression.js` |
| `human-body/lipSync` | `src/lipSync.js` |
| `human-body/skinMarks` | `src/skinMarks.js` |
| `human-body/damage` | `src/damage.js` |
| `human-body/tissueStrength` | `src/tissueStrength.js` |
| `human-body/ragdoll` | `src/ragdoll.js` |
| `human-body/impactWounds` | `src/impactWounds.js` |
| `human-body/adornments` | `src/adornments.js` |
| `human-body/necklaceString` | `src/necklaceString.js` |
| `human-body/anatomy` | `src/anatomy.js` |
| `human-body/anatomyRig` | `src/anatomyRig.js` |
| `human-body/anatomyView` | `src/anatomyView.js` |
| `human-body/section` | `src/section.js` |
| `human-body/jointLoads` | `src/jointLoads.js` |
| `human-body/muscleForce` | `src/muscleForce.js` |
| `human-body/skinVeil` | `src/skinVeil.js` |
| `human-body/squat` | `src/squat.js` |
| `human-body/lunge` | `src/lunge.js` |
| `human-body/curl` | `src/curl.js` |
| `human-body/pushUp` | `src/pushUp.js` |
| `human-body/dumbbells` | `src/dumbbells.js` |
| `human-body/poser` | `src/poser.js` |
| `human-body/model/*` | `model/*` (~36 MB data, bundled Shuffle/Salsa clips & WASM assets) |

---

## Tests

```bash
npm test
```

Runs every suite in `test/*.test.mjs` with Node's built-in test runner. That takes a few minutes; run a single file with `node --test test/gait.test.mjs`.

---

## Known Limits

- **Adults only (18–90):** The underlying shape model covers adults only; passing an age under 18 returns `shape: null`.
- **Body fat estimate:** Reported body fat is estimated from height and waist circumference using Relative Fat Mass (Woolcott & Bergman 2018), not volumetric integration of the mesh.
- **Not for medical use:** Anatomy fitting and dermatological shading are intended for graphics, look-dev, and visualization, not clinical diagnosis.
- **Muscle forces are estimates:** They follow from the movement, not from measurements. Muscles that brace a joint from both sides, tendons that store energy, and what a muscle loses by being short, long or fast are left out. Walking, squats, lunges, curls and push-ups are worked out; the levers of arm and trunk muscles are typical values that have not been checked one by one. A movement can ask more than a person has: the muscles then show full effort and `undone` says what is missing.
- **Model weight size:** `model/` ships ~35 MB of binary data, including ~14 MB of male and female internal anatomy atlases.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Attribution

Code authored for this repository is licensed under the [Apache License 2.0](LICENSE). Upstream shape, anatomy, anthropometric, and motion-capture sources are documented in full in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md):

- **Shape:** GNM Body v4 (Google, Apache License 2.0, modified), aligned using ANSUR II and NHANES 2017–2018 statistics.
- **Anatomy:** BodyParts3D (© DBCLS, CC BY 4.0, modified) and Human Reference Atlas / HuBMAP (CC BY 4.0, modified).
- **Gait:** CMU Motion Capture Database (`mocap.cs.cmu.edu`, NSF EIA-0196217) and published equations from Moissenet et al. (2019), Mikos et al. (2018), and Fukuchi et al. (2017).
- **Cloth / string solver:** NEDO (code and trained weights) and Newton (Apache License 2.0, modified).
- **Soundtrack:** made with [Suno](https://suno.com); not covered by the Apache License.
