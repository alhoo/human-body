# Human body generator

Generates adult bodies from a vector of 47 numbers. Open `index.html` through a server that serves the repository root, for example the `softtissue` entry in `.claude/launch.json`: <http://localhost:8833/experiments/human-body/>.

Five pages:

- <http://localhost:8833/experiments/human-body/>: shape one body with sliders.
- <http://localhost:8833/experiments/human-body/motion.html>: the **motion lab**. New people walk, run, turn, sit and dance next to the current characters.
- <http://localhost:8833/experiments/human-body/anatomy.html>: the **anatomy viewer**. Bones, muscles, organs and fat of any adult, layer by layer or cut open, standing or moving.
- <http://localhost:8833/experiments/human-body/damage.html>: the **skin damage lab**. Inflict, inspect and heal bruises, rashes, mosquito bites, scratches, light abrasions and deep flesh wounds across any build or skin tone.
- <http://localhost:8833/experiments/human-body/dance/>: **15 seconds of dance** with simulated soft tissue and a satin nightdress. Bake it first: [dance](dance/README.md).

This is Phases 1 to 5 of the [plan](docs/human-body-generator-plan.md): outer shape, movement, anatomy, flesh at the joints, moving hair and a walk of their own. Skin and faces are placeholders, and the game does not use it. Results and open faults: [tools/human-body](tools/README.md).

```js
import { decodePerson, sampleDNA } from 'human-body/dna';
import { buildBody, parseBody } from 'human-body/shape';

const model = await (await fetch('model/model.json')).json();
const body = parseBody(model, await (await fetch('model/female.bin')).arrayBuffer());
const person = decodePerson(model, sampleDNA(17), { kind: 'woman' }); // sex, age, height, weight, bmi, fat, tape measurements, shape
const { positions } = buildBody(body, person);                        // metres, soles at y = 0, height exact
```

A person who moves takes the place of `createUnifiedActor`:

```js
import { createHuman, loadHumans } from 'human-body/character';

const people = await loadHumans();
const actor = createHuman(people, { parent: scene, seed: 7, kind: 'woman', age: 40, bmi: 24 }); // or an outfit, a theme, a dna
actor.root.scale.setScalar(1 / actor.scaleFactor);   // true size; motion is written for a leg of 1.04 m
poseDanceLocal(actor.root, actor.rig, 'groove', time, { autoSync: false }); // or poseSit, poseWalker (the walk of today's characters)
actor.character.human.setHand('left', { curl: 0.6 });
actor.sync();
```

Their own walk, and a dance held to human speeds:

```js
import { createGait, loadGait } from 'human-body/gait';
import { createPace } from 'human-body/humanPace';

const gait = createGait(await loadGait(), actor, { seed: 7 }); // variation: 0 for perfectly even steps
const walk = gait.at(gait.preferred);                          // metres a second; solved once per speed, keep the result
const run = gait.run(gait.preferredRun, { turn: 0.4 });        // or gait.walk(1.3, { turn }), mode: 'auto' across walk-run transition
const metres = walk.pose(seconds);                             // poses the actor, tells how far the ground has passed. No sync() needed

const salsa = createPace(actor, { seconds: DANCE_LOOPS.salsa.seconds, sample: (t) => { poseDanceLocal(actor.root, actor.rig, 'salsa', t, { autoSync: false }); actor.sync(); } });
salsa.apply(seconds);
```

- **`anatomy.js`**: puts bones, muscles, organs and fat into one person: 3 to 30 seconds of processor time, most for heavy people. `anatomyRig.js` moves them with the skeleton, `section.js` cuts them open.
- **`dna.js`**: the 47 genes. The first 22 are the character generator's own, in the same order; new ones are only ever added at the end. Shorter vectors are filled with 0.
- **`shape.js`**: turns a person into 32,520 vertices, about 5 ms per body.
- **`character.js`**: a person with head, eyes, hair, moles and birthmarks, skin damages, jewellery, watch, piercings and clothes, bound to the existing motion. `wear()` changes clothes (and re-drapes adornments); `character.setSkinMarks()` updates moles and birthmarks; `character.damages` adds, ages and clears skin injuries; `character.adornments` equips, updates and clears jewellery, watches and piercings.
- **`adornments.js`**: parametric 3D jewellery (`ring` band/solitaire/signet/eternity conformal to any finger phalanx, `necklace` chain/pendant/choker/pearls draped over skin and clothes, `bracelet` bangle/chain/cuff/beads/tennis, `anklet`, `earrings`), wristwatches (`classic`, `chronograph`, `dive`, `smart` fitted to the oval distal forearm on left or right wrist, dorsal or volar, with leather/silicone/NATO/oyster-link straps, procedural dial textures, domed sapphire crystal, and live 3D hands via `setWatchTime()`), and 15 anatomical piercing sites (`earlobe`, `upper_lobe`, `helix`, `tragus`, `industrial`, `nostril`, `septum`, `bridge`, `eyebrow`, `lip`, `labret`, `philtrum`, `monroe`, `navel`, `nipple`) tracking joint-flesh correctives and FACS facial expressions.
- **`skinMarks.js`**: procedural dermatological moles (`junctional`, `compound`, `intradermal`, `lentigo`, plus facial/collarbone beauty marks) and congenital birthmarks (`cafeAuLait`, `portWine`, `melanocytic`, `hypopigmented`) anchored by triangle and barycentrics on the 32,520-vertex body and evaluated in stationary 3D rest space across `head` and `body` (WebGL2 and WebGPU TSL) with 3D papular dome micro-relief and Beer-Lambert chromophore shading.
- **`damage.js`**: hyper-realistic dermatological and soft-tissue skin damages (`bruise`, `rash`, `mosquito_bite`, `scratch`, `light_wound`, `flesh_wound`) evaluated in stationary 3D rest space across `head` and `body` (both WebGL2 and the game client's WebGPU TSL material pipeline in `apps/game-client/src/render/cast/characterMaterials.ts`), with 3D laceration/edema vertex sculpting, 36+ semantic body regions, posed raycast-to-rest hit mapping, and biological healing timelines.
- **`rig.js`**: skeleton and skin weights. The first 22 bones are the `Bip01_` ones; fingers, eyes, elbows and twist helpers hang below them.
- **`limits.js`**: range of motion for one person, narrower with age and bulk, plus fingers, eyes and hamstrings.
- **`correctives.js`**: what flesh does at bent joints, for skin and clothes: `bendCharacter(people, learned, character).update()` after posing. How it was learned and how good it is: [bend](bend/README.md).
- **`hairMotion.js`**: moving hair. `createHairMotion(people, character)` gives a group for the scene; call `update(dt)` once a picture. Strands are elastic rods with the weight, bend and air drag of real hair. They lie on skin and clothes, push and rub each other, and keep their length. With `exact: true` for films every ribbon also stays out of the skin. Short styles stay as they were made.
- **`gait.js`**: walking, running and turning fitted to one body: feet that roll without sliding on straight or curved paths, balance (and aerial running flight or inward turn banking) from its own mass, joint curves of real walkers and runners, a personal manner. `gaitAngles.js` holds the published equations and recorded curves, `bodyMass.js` the weight of each part, `gaitCheck.mjs` the measurements.
- **`humanPace.js`**: keeps a dance below the joint speeds of recorded dancers, arms outside the body and soles on the floor.
- **`clip.mjs`**: records the walking clip from the motion lab: `node clip.mjs out/walk.mp4`.
- **`armClearance.js`, `footing.js`**: keep arms out of the body and soles on the floor.
- **`model/`**: 32 MB, half of it anatomy, written by [`export.py`, `export_rig.py` and `anatomy_export.py`](tools/README.md). Do not edit by hand.
- **Under-18s** get `shape: null`: no body and no anatomy from here. The source model knows adults only. The character generator still makes them.
- **Body fat** is an estimate from height and waist (relative fat mass, Woolcott & Bergman 2018), not from the mesh.

`node --test experiments/human-body/*.test.mjs` runs everything in about five minutes. `limits-*.test.mjs` run the existing `jointLimits.test.mjs` on the new bodies. `human-body.test.mjs` checks the vector layout, version 1 vectors, height and weight, extreme genes, the match with NHANES, and that the browser builds the same bodies as Python.

The shapes derive from [GNM Body](https://github.com/google/GNM) by Google, Apache License 2.0, changed here: separated by sex, reduced to 39 shapes, inner mouth and cornea removed. Statistics from ANSUR II and NHANES. Anatomy: BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International, and the Human Reference Atlas, CC BY 4.0, both changed; details in [tools/human-body](tools/README.md).
