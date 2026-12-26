# Feature Coverage Audit: Website & Video

Complete feature list derived from all **JS/MJS files** in `src/`, `src/vendor/`, `demo/`, `demo/bend/`, `demo/dance/`, and `tools/`, scored against:

- **Website (`Web`):** [site/index.html](site/index.html), which is built around the film. The scores refer to its earlier version with 9 studio stills; these are still in `site/media/` (`still-shape.jpg`, `still-gait.jpg`, `still-ragdoll.jpg`, `still-anatomy.jpg`, `still-face.jpg`, `still-dermatology.jpg`, `still-wardrobe.jpg`, `still-adornments.jpg`, `still-softtissue.jpg`).
- **Video (`Video`):** `site/media/showcase-av1.mp4`, `showcase-hevc.mp4` (73.0 s, 1920×1080, 60 fps) and `showcase.mp4` (H.264, 1280×720); captions in `site/media/showcase.en.vtt`. Seven acts cut to the sung words of `site/media/soundtrack.mp3`, directed by [demo/showcase.js](demo/showcase.js) with one file per act in [demo/film/acts](demo/film/acts). Recorded by [tools/record-showcase.mjs](tools/record-showcase.mjs), with sound effects by [tools/film-sound.mjs](tools/film-sound.mjs) and captions by [tools/film-captions.mjs](tools/film-captions.mjs).

## Scoring Rubric (0–5)

| Score | Meaning |
| --- | --- |
| **5** | Clearly depicted in detail/motion with strong framing and no notable visual flaws. |
| **4** | Clearly recognizable and well supported, with minor framing, motion, or polish caveats. |
| **3** | Partially shown (one variant/angle, static where motion matters, or subtle close-up detail). |
| **2** | Weakly glimpsed, cropped, occluded, edge-on, or only implied. |
| **1** | Mentioned in text, module lists, code snippets, or demo links only — no visual depiction. |
| **0** | Not depicted or mentioned in the website or video (internal plumbing or deprecated stubs). |

## Summary Snapshot

- **Art direction of the film:** one coloured paper sweep per act, a softbox key, a rim light and a few props (height chart, clapperboard, cones, cable ramp, garment rail, scissors, marquee letters). [demo/film/render.js](demo/film/render.js) averages 24–32 renders per frame, so depth of field, motion blur and soft shadows are computed and not painted on. Every feature is named on screen with its module. The site stills were shot earlier, on the set of [demo/soundstage.js](demo/soundstage.js).
- **Strongest coverage (4–5 across Web & Video):** 47-gene adult diversity (1.54 m petite to 1.95 m muscular, BMI 33.6 heavy build, 82-year-old bearded senior), subcutaneous soft-fat pads & belly-button morphotypes, curved non-sliding running sprint + slow-mo sneaker foot IK + bare-knee WASM joint correctives, Winter 2009 / `personLimits` slow-mo ragdoll crash, 5 of the 6 healing skin lesion families, placed where the fall hurt her (`bruise`, `flesh_wound`, `scratch`, `light_wound`, `rash`), macro 3D mole-removal surgery + `cafeAuLait` birthmark, multi-layer cornea/iris eyes + FACS expressions + smooth crown hair parting, live `wear()` runway outfits (plaid flannel, trench coat, striped sweater, floral sundress, hats, boots/wellies, comedic red boxing gloves), 4 conformal ring styles + live-ticking chronograph watch dial facing camera + ear/eyebrow/nostril/septum piercings + 1D NeDO jump-settle pearl necklace bounce, 66,620-tet Neo-Hookean soft-tissue FEM + 12,228-vertex Loop-subdivided satin nightdress + coronal/sagittal anatomy slices, lip-synced singing, and full-cast dancing on motion-capture clips (`createMotionClip`).
- **Previously noted visual defects resolved:**
  - `still-dermatology.jpg` now frames all 6 lesion families plus a stationary brown mole cleanly on the bare dorsal/lateral forearm with truthful `alt` text.
  - `still-adornments.jpg` now rotates the left wrist so the navy-blue chronograph dial and live-ticking hands face straight into the lens alongside 4 rings, gold bangle, NeDO pearl necklace, and eyebrow/ear/nostril/septum piercings.
  - Tank-top shoulder z-fighting and chin-tag `gloveShell` neck artifacts were fixed in [src/vendor/wardrobe.js](src/vendor/wardrobe.js), and crown hair root subdivision/parting is smooth in [src/hairLook.js](src/hairLook.js).

---

## 1. Core Body, DNA, Shape & Rig (`src/`)

| Feature | Primary JS File(s) | Web | Video | Evidence & Notes |
| --- | --- | :---: | :---: | --- |
| 47-gene DNA v2 decoder (v1 upgrade, tape measures, height/BMI/RFM, 12 residual modes, adult 18–90 limit) | [src/dna.js](src/dna.js), [src/vendor/population.js](src/vendor/population.js) | 5 | 5 | Act 1 lines up five adults against a metric height chart (1.54 m, 1.95 m, BMI 33.6, 82 years, medium build). At `0:09–0:12` eight more bodies are swapped in on the beat, each with its measurements and its 47 genes as bars. Also `still-shape.jpg`; hero `decodePerson` card and FAQ document adult 18–90 scope. |
| 32,520-vertex parametric mesh (~5 ms build) & diversity across sex, age, height, BMI | [src/shape.js](src/shape.js), [src/vendor/params.js](src/vendor/params.js) | 5 | 5 | Act 1 (`0:00–0:16`), and `1:00–1:02`, where a sweep turns five dancers into their wireframes while a counter runs to 32,520. Also `still-shape.jpg`. |
| Sculpted gluteal & breast clefts + cavity AO | [src/shape.js](src/shape.js) | 3 | 3 | Mentioned in `#pipeline` (`shape.js: Soft-fat pads, clefts`); in the film only on bare-torso male builds (`0:12–0:16`). |
| Calibrated subcutaneous soft-fat pad sculpting (`sculptSoftFatPads`) | [src/shape.js](src/shape.js) | 5 | 5 | Bare-torso BMI 33.6 build beside a lean muscular one in `still-shape.jpg` and Act 1, with a close-up and its own title on *"soft, fat"* (`0:15–0:16`); called out in `#details` and `#pipeline`. |
| Muscle relief on lean men, baked from the fitted muscle atlas (`muscleTone`), and the `athletic` build (`BUILDS`) | [src/muscleTone.js](src/muscleTone.js), [tools/export_muscle.mjs](tools/export_muscle.mjs) | 0 | 4 | In the film: the 1.95 m man flexes shirtless with a title of its own (`0:12–0:13`) and dances in Act 6; one of the eight bodies at `0:10`. Not on the site yet. "Athletic man" in `demo/index.html`, "Build" in `demo/axilla.html`. Men only. |
| Procedural belly button / umbilicus (5 morphotypes: `vertical`, `hooded`, `round`, `horizontal`, `outie`, DNA decoder & shader) | [src/bellyButton.js](src/bellyButton.js) | 4 | 5 | Labelled side by side at `0:14–0:15`: a `hooded` navel and an `outie` (`still-shape.jpg`), plus `bellyButton.js` in `#pipeline` and `#details`. |
| Bip01 + extended skeleton (22 base bones, 15 finger joints/hand, eye bones, limb twist helpers, roll-split elbows) | [src/rig.js](src/rig.js), [src/vendor/bases.js](src/vendor/bases.js), [src/vendor/skeletonMath.js](src/vendor/skeletonMath.js) | 4 | 5 | The ragdoll dive (`0:22–0:24`), the ringed hand (`0:44–0:47`), three motion-capture dances and a dancing skeleton (`1:02–1:07`). |
| Age- and BMI-adjusted joint ROM limits (fingers, eyes, hamstring coupling) | [src/limits.js](src/limits.js), [src/vendor/jointLimits.js](src/vendor/jointLimits.js) | 5 | 5 | Limits the ragdoll ([demo/ragdoll.js](demo/ragdoll.js)) in `still-ragdoll.jpg` and `0:22–0:24`; `#pipeline` code and the `#simulation` ragdoll tab. |
| Arm/hand body-clearance solver (dynamic torso slice envelope & thigh tubes) | [src/armClearance.js](src/armClearance.js) | 4 | 4 | BMI 33.6 build with his hands on his belly in Act 1 (`0:02–0:16`) and in `still-shape.jpg`. |
| Segment body-mass & Cholesky inertia calculator (Winter 2009 densities) | [src/bodyMass.js](src/bodyMass.js) | 5 | 5 | `weighBody()` weighs the segments for the dive over the cable (`still-ragdoll.jpg`, `0:22–0:24`); hero exports, `#pipeline` code and `#simulation` tab 1. |
| Character assembly, `wear()` live outfit swapping & `createHuman` API | [src/character.js](src/character.js), [src/index.js](src/index.js) | 5 | 5 | Act 4 (`0:38–0:44`) calls `wear()` on every spin: seven outfits, the last one with boxing gloves. `still-wardrobe.jpg`, `#simulation` tab 3 and `#pipeline` code. |
| Non-adult/robot legacy parameter defs (`child`, `robot` paints/glows) & robot dance rig | [src/vendor/params.js](src/vendor/params.js), [src/vendor/danceRig.js](src/vendor/danceRig.js) | 0 | 0 | Internal legacy vendor code; `#faq` explicitly documents adult-only (`age >= 18`) package scope. |
| Base-mesh geometry/subdivision/auto-rigging utilities | [src/vendor/human3dMath.js](src/vendor/human3dMath.js), [src/vendor/rigBinder.js](src/vendor/rigBinder.js), [src/vendor/geometry.js](src/vendor/geometry.js), [src/vendor/meshUtils.js](src/vendor/meshUtils.js) | 0 | 0 | Internal geometry infrastructure (not a standalone visual feature). |

## 2. Motion, Gait & Correctives (`src/` + `demo/bend/`)

| Feature | Primary JS File(s) | Web | Video | Evidence & Notes |
| --- | --- | :---: | :---: | --- |
| Biomechanical walking & running gait (aerial flight phase, Froude transition, stride roll, pelvic/trunk balance) | [src/gait.js](src/gait.js), [src/gaitAngles.js](src/gaitAngles.js) | 5 | 5 | Act 2 (`0:16–0:22`): the sprint round the cones, then slow motion at foot level. `still-gait.jpg`; `#pipeline` shows the call. |
| Curved turning gait (planted sole heading lock, turning lean/lead) | [src/gait.js](src/gait.js), [src/gaitAngles.js](src/gaitAngles.js) | 5 | 5 | The runner leans into the corner on *"Sprint around a corner"* (`0:16–0:18`); `still-gait.jpg`. |
| Foot-grounding IK (`createFooting`, prevents sole sink on stiff ankles/swings) | [src/footing.js](src/footing.js) | 4 | 5 | Slow-motion close-up of a planted shoe at `0:18–0:20`, *"zero sliding on the floor"*. |
| WASM pose-space joint correctives (`bendCharacter`, dual-quat + learned flesh offset) | [src/correctives.js](src/correctives.js), `demo/bend/*.mjs/.js` | 4 | 5 | Bare knees in the slow-motion close-up (`0:18–0:20`); shoulders under raised arms ([src/raisedArm.js](src/raisedArm.js), with deltoid and trapezius in [src/shoulderMuscles.js](src/shoulderMuscles.js)) at `0:12`, `0:21` and in the finale (`1:07–1:11`); `#pipeline` and `#details`. |
| Procedural poses & dances (`poseIdle`, `poseSitIdle`, `stepBounce`, `swayTurn`, `athleticGroove`) | [src/motion.js](src/motion.js) | 4 | 3 | `poseIdle` keeps everybody alive in Acts 1, 4, 5 and 6. The procedural dances are not in the film, which uses motion-capture clips. |
| Motion JSON clip loader/player (`createMotionClip`, `loadMotionClip`, `sampleClipFromPoser`) | [src/motion.js](src/motion.js) | 4 | 5 | Act 7 (`1:00–1:07`) runs on five clips: shuffle, groove, running man, and both parts of a salsa, one of them on the 82-year-old and one on a skeleton. |
| Joint-speed limiter for dance loops (`createPace`, `HUMAN_PEAK` CMU limits) | [src/humanPace.js](src/humanPace.js) | 4 | 0 | Documented in `#pipeline` and `#install`. Not used in the film. |
| Runtime soft-tissue physics hook (`character.enableMotion`) | [src/character.js](src/character.js) | 0 | 0 | Currently a no-op stub (`enableMotion() {}`); full volumetric soft-tissue FEM is showcased via the baked `demo/dance/` tetrahedral pipeline (Section 8). |

## 3. Internal Anatomy & Sectioning (`src/`)

| Feature | Primary JS File(s) | Web | Video | Evidence & Notes |
| --- | --- | :---: | :---: | --- |
| Atlas fitting inside any adult body (female & male atlases, bones, muscles, organs, fat) | [src/anatomy.js](src/anatomy.js) | 5 | 5 | The male atlas in `0:56–0:57` and dancing at `1:05–1:06`; the inside of the female dancer at `0:54–0:56`. Both atlases in `still-anatomy.jpg`. |
| Anatomy skeletal rigging (ulna/radius pronation, patella tracking, 2:1 scapulohumeral rhythm) | [src/anatomyRig.js](src/anatomyRig.js) | 4 | 5 | A skeleton with organs dances a shuffle at `1:05–1:06` and joins the last pose with raised arms (`1:07–1:11`). |
| Multi-layer anatomy view & colour-coded tissues (toggleable `fat`, `muscles`, `bones`, `organs`, `filling`) | [src/anatomyView.js](src/anatomyView.js) | 4 | 5 | The dancing figure changes on each beat at `1:05–1:06`: bones, + organs, + muscles. |
| Live cross-section plane slicing (`section`, sagittal & coronal posed cuts) | [src/section.js](src/section.js) | 5 | 5 | A coronal cut travels through a standing man (`0:56–0:57`) and one follows the dancer live (`0:54–0:56`); `still-anatomy.jpg`. |
| Muscles at work: joint loads, about 50 muscle forces per side, glowing muscles, fading skin, force panel (walk, squat, lunge, dumbbell curl, push-up) | [src/jointLoads.js](src/jointLoads.js), [src/muscleForce.js](src/muscleForce.js), [src/squat.js](src/squat.js), [src/lunge.js](src/lunge.js), [src/curl.js](src/curl.js), [src/pushUp.js](src/pushUp.js), [src/poser.js](src/poser.js), [src/dumbbells.js](src/dumbbells.js), [src/skinVeil.js](src/skinVeil.js) | 0 | 0 | Newer than the film and the website; see `demo/anatomy.html?work=walk`, `squat`, `lunge`, `curl` or `pushup`. |
| Surface non-fold / anti-overlap unfolder (`links`, `unfold`) | [src/unfold.js](src/unfold.js) | 0 | 0 | Internal geometry solver utility. |

## 4. Face, Eyes, Hands, Hair & Hair Motion (`src/`)

| Feature | Primary JS File(s) | Web | Video | Evidence & Notes |
| --- | --- | :---: | :---: | --- |
| Realistic face sculpting & skin shader (SSS, roughness zones, dual-lobe specular, pores/creases, age) | [src/faceLook.js](src/faceLook.js), [src/vendor/skinColor.js](src/vendor/skinColor.js), [src/vendor/skinPixels.js](src/vendor/skinPixels.js) | 5 | 5 | Five close-ups (`0:01–0:04`), the 82-year-old (`0:13`), macros of the skin of an arm, a cheek and the lips in raking light (`0:34–0:37`) and the wink (`1:11`). `still-face.jpg`. |
| Multi-layer eyes (fibrous iris, sclera, convex cornea, meniscus, caruncle, lid contact shadow) | [src/faceLook.js](src/faceLook.js) | 5 | 5 | One move from the face into a macro of the iris (`0:37–0:38`); `still-face.jpg`; the wink at `1:12`. |
| 3D directional eyebrows & clumped eyelashes | [src/faceLook.js](src/faceLook.js) | 5 | 5 | `0:37–0:38`, `0:48–0:49`, `still-face.jpg` and `still-adornments.jpg`. |
| FACS expression rig (38 channels + procedural upper/lower dental arches) | [src/faceExpression.js](src/faceExpression.js) | 5 | 5 | Everybody jumps at the clapperboard (`0:07–0:09`), doubt at *"wait"* (`0:42`), and the wink (`1:12`). `still-face.jpg`, `still-ragdoll.jpg`, `still-wardrobe.jpg`. |
| Realistic hand anatomy (sculpted hands, creases, wrist veins, solid 3D fingernails) | [src/handLook.js](src/handLook.js) | 5 | 5 | A palm held up to the camera, with its creases (`0:42`), the back of a hand at `0:44–0:47` and `still-adornments.jpg`: knuckles, tendons and solid nails beside four ring styles. |
| 15 procedural hairstyles, 5 beard styles, smooth crown parting, anisotropic shading | [src/hairLook.js](src/hairLook.js), [src/vendor/hair.js](src/vendor/hair.js), [src/vendor/hairline.js](src/vendor/hairline.js) | 5 | 5 | Act 1 alone shows more than ten styles and three beards (goatee, short, full); bun, buzz, bob and long hair follow. |
| Elastic-rod dynamic hair simulation (`createHairMotion`, `Strands`, `Surface`, gravity/inertia) | [src/hairMotion.js](src/hairMotion.js) | 4 | 5 | A ponytail in the sprint and the slow-motion dive (`0:16–0:24`), and long hair in the slow-motion spin (`0:57–1:00`). |
| Lip sync from text and sound (15 visemes) | [src/lipSync.js](src/lipSync.js) | 4 | 5 | Every singer in the film mouths the sung word at its measured time ([demo/film/lyrics.js](demo/film/lyrics.js)), with a title at `0:20–0:22`; own lab in `demo/lipsync.html`. |
| Axilla hair (natural, trimmed, shaved) | [src/axillaHair.js](src/axillaHair.js) | 0 | 4 | Under the raised arms of the 1.95 m man (`0:12–0:13`) and shaved on the runner; own lab in `demo/axilla.html`. |

## 5. Wardrobe & Footwear (`src/vendor/`)

| Feature | Primary JS File(s) | Web | Video | Evidence & Notes |
| --- | --- | :---: | :---: | --- |
| Tailored clothes: cut from patterns, sewn, draped by a cloth solver, with hems, seams, stitches, pockets and woven fabric (11 tops, 9 bottoms, knitted beanie; hood, collars, layers) | [src/tailor/](src/tailor/index.js) | 5 | 0 | [demo/wardrobe.html](demo/wardrobe.html). Everything worn in the film is sewn this way, except the dancer's bikini and satin dress in act 6. |
| Procedural garments fitted to body (24 tops, 13 bottoms, 7 hats, 6 gloves, 16 fabrics, 7 patterns) | [src/vendor/wardrobe.js](src/vendor/wardrobe.js) | 5 | 5 | Act 4 (`0:38–0:44`): raincoat, hoodie, leather and pleats, plaid flannel, trench coat, floral dress; bobble hat, hard hat and fedora; work and boxing gloves. `still-wardrobe.jpg`, `still-shape.jpg`. |
| Parametric 3D court/athletic sneakers & 5 other shoe types (`boots`, `wellies`, `dress`) | [src/vendor/sneakers.js](src/vendor/sneakers.js), [src/vendor/wardrobe.js](src/vendor/wardrobe.js) | 5 | 5 | Slow-motion close-up of the sneakers at `0:18–0:20`; dress shoes at `0:00–0:02`; wellies and boots in Act 4. |

## 6. Dermatology: Skin Marks & Damage (`src/`)

| Feature | Primary JS File(s) | Web | Video | Evidence & Notes |
| --- | --- | :---: | :---: | --- |
| Stationary 3D moles (`intradermal`, etc.) & congenital birthmarks (`cafeAuLait`) | [src/skinMarks.js](src/skinMarks.js) | 5 | 5 | Act 3 (`0:32–0:34`): scissors snip a raised `intradermal` mole beside a `cafeAuLait` birthmark; `still-dermatology.jpg`. |
| `bruise` (subcutaneous ecchymosis, 4-phase purple -> green -> yellow chromophore timeline) | [src/damage.js](src/damage.js) | 5 | 5 | `0:28–0:32` shows bruises where the fall squeezed her most (brow, temple, arms, knee), from `woundsFromImpacts` ([demo/impactWounds.js](demo/impactWounds.js)), turning yellow from day 1 to day 15 with the real `ageHours` clock; `still-dermatology.jpg`. |
| `rash` (erythematous maculopapular papules) | [src/damage.js](src/damage.js) | 5 | 5 | `0:28–0:32` shows friction rash where her skin was dragged lightly over the floor, healing from day 1 to day 15 with the real `ageHours` clock; `still-dermatology.jpg`. |
| `mosquito_bite` (axon-reflex ruby flare + blanched wheal domes) | [src/damage.js](src/damage.js) | 5 | — | `still-dermatology.jpg`. No longer in the film: its wounds now come from the fall, and a fall does not bite. |
| `scratch` (multi-track furrowed relief + scab healing cycle) | [src/damage.js](src/damage.js) | 5 | 5 | `0:28–0:32` shows scratches on the limbs she slid on, healing from day 1 to day 15 with the real `ageHours` clock; `still-dermatology.jpg`. |
| `light_wound` (directional floor-scrape abrasion + mole-snip healing spot) | [src/damage.js](src/damage.js) | 4 | 5 | `0:28–0:32` labels the grazes on nose and lip where she landed on her face, healing from day 1 to day 15 with the real `ageHours` clock; `still-dermatology.jpg`. |
| `flesh_wound` (uncropped parted dermal laceration + healing scar timeline) | [src/damage.js](src/damage.js) | 5 | 5 | `0:28–0:32` has cuts at knee and forearm where the blow split the skin, closing from day 1 to day 15 with the real `ageHours` clock; `still-dermatology.jpg`. |
| Named anatomical damage regions & rest-space evaluation (`resolveDamageRegion`, `setStageAll`) | [src/damage.js](src/damage.js) | 4 | 5 | The film places its wounds by contact point instead (`0:24–0:32`); interactive lab linked in `#install`. |

## 7. Adornments, Watches, Piercings & String Physics (`src/`)

| Feature | Primary JS File(s) | Web | Video | Evidence & Notes |
| --- | --- | :---: | :---: | --- |
| Conformal finger rings (all 4 styles: `band`, `solitaire`, `signet`, `eternity`; metals & gems) | [src/adornments.js](src/adornments.js) | 5 | 5 | All four styles on one hand at `0:44–0:45` and in `still-adornments.jpg`. |
| Necklaces (`pearls` clearing skin/clavicles) & 1D NeDO jump-settle string physics (`drapeNecklaceNedoString`) | [src/adornments.js](src/adornments.js), [src/necklaceString.js](src/necklaceString.js) | 5 | 5 | Worn from `0:46`; the jump at `0:49` and its slow-motion landing at `0:50–0:52` play the solved string; `still-adornments.jpg`. |
| Bracelets (`bangle`, `tennis`) | [src/adornments.js](src/adornments.js) | 5 | 4 | Diamond `tennis` bracelet in Act 5 (`0:46–0:50`); gold `bangle` in `still-adornments.jpg`. |
| Earrings (`drop` pearl) & 15 anatomical piercing sites (`eyebrow`, `helix`, `industrial`, `tragus`, `nostril`, `septum`, `navel`) | [src/adornments.js](src/adornments.js) | 5 | 5 | `0:48–0:49` names six sites on one face: ear lobe, upper lobe, eyebrow, nostril, septum and labret; `still-adornments.jpg`. |
| Live-ticking wristwatches (`chronograph`, `setWatchTime`) | [src/adornments.js](src/adornments.js) | 5 | 5 | Close-up at `0:45–0:46`: the watch reads 10:09 and ticks once on every beat; `still-adornments.jpg`. |

## 8. Volumetric Soft-Tissue FEM & Satin Cloth Simulation (`demo/dance/`)

| Feature | Primary JS File(s) | Web | Video | Evidence & Notes |
| --- | --- | :---: | :---: | --- |
| Satin nightdress pattern & 300 Hz cloth simulation (`12,228` Loop-subdivided verts, anisotropic satin shader, `fitted`/`sheer`/`satin` modes) | [demo/dance/pattern.js](demo/dance/pattern.js), [demo/dance/bake.mjs](demo/dance/bake.mjs), [demo/bakedDanceStage.js](demo/bakedDanceStage.js) | 5 | 5 | Act 6 (`0:52–1:00`): the satin follows the dance and flares in the slow-motion spin; `still-softtissue.jpg`, `#simulation` tab 2. |
| Volumetric Neo-Hookean soft-tissue FEM (`18 mm` lattice, `66,620` tets at `180 Hz`, dynamic rebound + live deforming coronal tissue cut) | [demo/dance/lattice.js](demo/dance/lattice.js), [demo/bakedDanceStage.js](demo/bakedDanceStage.js) | 5 | 5 | `0:52–0:54`: her skin gives way to the simulated tetrahedra, coloured by how far they swing; `0:54–0:56` sets her live coronal section beside her; `still-softtissue.jpg`. |
| Interactive lab links (`demo/index.html`, `demo/anatomy.html`, `demo/damage.html`, `demo/collision.html`, `demo/lipsync.html`, `demo/shy.html`) | `demo/*.html` | 5 | — | Six live WebGL2 labs are listed under `#demos` on [site/index.html](site/index.html). |
