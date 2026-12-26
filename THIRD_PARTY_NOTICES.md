# Third-Party Notices

This repository (`human-body`) includes code, statistical models, and derived geometry adapted from the following upstream projects and public datasets.

## Body Shape Model

- **GNM Body v4** (Google) — <https://github.com/google/GNM>
  - License: Apache License 2.0
  - Modifications: separated by biological sex, reduced to 39 shape components, inner mouth and cornea meshes removed, and rescaled/aligned to anthropometric target distributions.

## Anthropometric & Body Composition Statistics

- **ANSUR II** (U.S. Army Natick Soldier Research, Development and Engineering Center)
  - Public anthropometric survey statistics used to align proportions and tape measurements.
- **NHANES** (U.S. Centers for Disease Control and Prevention, 2017–2018 and body-scan cycles)
  - Public population statistics used for adult height, weight, waist, and fat/lean distribution targets.
- **Relative Fat Mass (RFM)** — Woolcott & Bergman (2018)
  - Published empirical formula used to estimate body fat share from height and waist circumference.

## Internal Anatomy

- **BodyParts3D** — © The Database Center for Life Science (DBCLS)
  - License: Creative Commons Attribution 4.0 International (CC BY 4.0)
  - Modifications: selected anatomical structures, voxelised, refilled, simplified, and fitted/warped into the parametric adult body envelopes (`model/anatomy-male.*`, `model/anatomy-female.*`, `model/subsurface.bin`, and `model/muscle-male.bin`).
- **Human Reference Atlas / HuBMAP 3D Reference Organs**
  - License: Creative Commons Attribution 4.0 International (CC BY 4.0)
  - Modifications: pelvic and pelvic-organ meshes selected, cleaned, and fitted into the parametric adult body envelopes.

## Gait & Biomechanics

- **CMU Motion Capture Database** — <http://mocap.cs.cmu.edu>
  - Created with funding from NSF EIA-0196217. Used to learn residual pelvis, trunk, head, and arm motion statistics in `model/gait.json`.
- **Moissenet, Leboeuf & Armand (2019)** — *Scientific Reports* 9:9510
  - License: CC BY 4.0
  - Published walking hip, knee, and ankle kinematic equations implemented in `src/gaitAngles.js`.
- **Mikos et al. (2018)** — *PLoS ONE* 13(6):e0199215
  - License: CC BY 4.0
  - Published walking cadence equations implemented in `src/gaitAngles.js`.
- **Fukuchi, Fukuchi & Duarte (2017)** — *PeerJ* 5:e3298
  - License: CC BY 4.0
  - Published running kinematic curves referenced in `src/gaitAngles.js`.
- **Browning & Kram (2007)**
  - Published step-width relationship referenced in gait calibration.
- **Rajagopal et al. (2016)** — *IEEE Trans Biomed Eng* 63(10):2068–2079; model file `Rajagopal2016.osim` in opensim-org/opensim-models
  - Fibre lengths of the leg muscles, rounded, used in `src/muscleForce.js`; muscle strengths used as a comparison in `test/muscle-work-men.test.mjs`. No file of the model is included.

## Physics & Demo Solvers

- **NEDO (Neural Deformable Optimizer)** — <https://github.com/zhojyu/nedo> — and **Newton** (cloth/soft-tissue simulation reference)
  - License: Apache License 2.0
  - Modifications: 1D string draping/VBD formulation in `src/necklaceString.js` and optional offline simulation code in `demo/dance/nedo.c`. The trained checkpoint `2026-12-05.pt` is included as `demo/dance/weights/nedo-weights.*`, converted to little-endian float32; the values are unchanged.

## Website

- **three.js** — <https://threejs.org>, MIT License. Copied into the built website (`npm run site`) with its license; otherwise installed from npm.

## Soundtrack

- `site/media/soundtrack.mp3`, also heard in `site/media/showcase.mp4`, was made by Lasse Hyyrynen with [Suno](https://suno.com). It is **not** covered by this repository's Apache License 2.0. Reuse outside this project is subject to Suno's terms.

## Excluded Datasets

- **AIST++ Dance Database:** All choreography derived from or tuned to AIST++ measurements is explicitly **excluded** from this public release and kept solely as internal reference outside this repository. Public demos use original procedural motions (`src/motion.js`) and support importing user-supplied motion JSON clips via `createMotionClip()`.
