# Fifteen seconds of dance

A generated woman (seed 55, 24 years, 1.72 m, BMI 18.5) dances in a satin nightdress. On the right the same body, cut open from side to side, shows muscle, fat and organs moving under the skin. Everything soft is simulated beforehand; the page only plays it back.

Open <http://127.0.0.1:8833/demo/dance/> through `npm run serve`, after baking (below).

## How it works

1. **Dance** (`choreography.js`): a stance with one hand at the waist, original procedural routines (shimmy bounce, hip-shake whip, freeze hold, step-touch bounce, pivot sway), quick turns to both sides, and the stance again. Optionally accepts a user-supplied motion JSON clip via `createMotionClip()` from `human-body/motion`.
2. **Flesh** (`lattice.js`, `nedo.c`): the body of [tools](../../tools/README.md) as 18 mm cells, 66,620 tetrahedra, each as soft as the fat, muscle or organ inside it. Bones carry it. The energy is the stable Neo-Hookean one of NEDO, solved with Newton steps, 180 per second.
3. **Dress** (`pattern.js`, `nedo.c`): 12,228 points, 23,992 triangles, 120 g/m². Energies, contact, friction and the trained network are NEDO's, 300 steps per second. A guard from the same reference keeps the cloth from passing through itself.
4. **Picture** (`page.js`): skin, dress and cut face from the baked files, with three.js.

## The short dance of the film

`swing.js` is a second dance of 3.4 seconds for the satin shot of [the film](../film/README.md): step, sway and turn on the beat, arms that float up and sink, relaxed hands that trail behind them, and a face that stays with the camera. It has its own bake in `out/swing` (`node bake.mjs scene swing`, then `./nedo` with the files there) and wears the bikini's bottom under the dress. Its breasts have 0.3 of the firmness used in the long dance, some 0.8 kPa, close to values measured on women who move; they go up and down by about 3 cm there, instead of 1 cm.

## Baking

`npm run bake`, from the repository's root, builds the solver and runs its three steps for both dances. By hand, and to measure the result:

```
cd demo/dance
clang -O3 -ffast-math -fno-finite-math-only -mcpu=native -fblocks nedo.c -framework Accelerate -o nedo
node bake.mjs scene                                             # ~20 s
./nedo tissue out/scene.bin out/tissue.bin                      # ~1 min
./nedo cloth out/scene.bin out/tissue.bin out/cloth.bin         # ~11 min; nedo_from=10.2 resumes
node look.mjs                                                   # how far the flesh moves
every=12 ./nedo crossings out/scene.bin out/cloth.bin           # places where the dress passes through itself
python3 -I edge.py                                              # how far the skin pulls the top edge apart
node record.mjs out/dance.mp4                                   # the clip; needs the server and Chrome
```

`out/` is git-ignored and takes about 750 MB. The network's weights are in `weights/`; `NEDO_WEIGHTS_DIR` names another folder. On macOS the solver uses Accelerate. Elsewhere, or with `NEDO_PORTABLE=1`, `portable.h` takes its place; that path has not been run on Linux yet.

## Hair and joints (Phase 4)

`hair.js` simulates 260 guide strands on the skin and dress of the same moment, 240 steps a second, and hangs every ribbon of the hairstyle on the three guides beside it. A single picture starts 1.2 seconds earlier and runs up to its time. `bend.js` adds the flesh at the joints where the dress does not lie. `expression.js` and `../faceExpression.js` drive her face, eyelids, brows, lashes, gaze and teeth across the routines. `?hairmotion=0`, `?flesh=0` and `?expression=0` turn them off.

## Measured

| | |
|---|---|
| Movement against the nearest bone, at most | belly 26 mm, thigh 14-24 mm, calf 21 mm, buttock 19 mm, upper arm 11 mm, breast 7 mm |
| Bounce after the last step | gone within half a second |
| Forces left over per flesh step | 1.5 % on average, 68 % in the worst step |
| Tetrahedra turned inside out | 0.004 % of all, over all steps |
| Dress solver against the JavaScript port of NEDO | forces within 0.00004 %, network updates within 0.005 % |
| Dress with 20 solver iterations per step instead of 5 | after a second the folds lie 25 mm apart on average, but the stretch is the same within 1-2 % |
| Places where the dress passes through itself | 1 to 203 of 36,000 edges at a time, in sharp creases and at the armholes; without the guard 8,600 |
| Dress points inside the skin | 0.04 % on average, at most 13 mm deep |
| Stretch | over 1.2 times for at most 6 % of the edges at any moment; up to 3.4 times at single points of the armhole, where it is held |

## What is not right yet

- **Folds are plausible, not exact.** The dress uses 5 solver iterations per step, like NEDO's own ballet, rumba and jump scenes. Twenty leave 55 to 85 times less unresolved force and put the folds elsewhere, at 3-4 times the computing time (`nedo_iterations=20`).
- **Flesh touches flesh only on bare skin.** `bend.js` adds the [learned bends](../bend/README.md) to arms, shoulders and legs below the hem. Under the dress the skin stays as it was, because the dress was simulated on it; there thigh and thigh still pass through each other a little.
- **The top edge and straps are held to the skin by springs.** NEDO's fabric stretches, so friction alone would not hold it up.
- **Arms are partly ignored by the dress:** near the top edge, and where an arm presses cloth on the trunk. Cloth caught between two skins is let go.
- **Only the dress uses NEDO's network.** The flesh uses its energy with an ordinary solver, because the network was trained on cloth.
- **Firmness is from published ranges**, not measured on a person of this build.
- **Soles sink up to 35 mm into the floor** in the routines at two or three moments. The player lifts the whole picture by as much; the simulation does not know a floor.
- **Expressions are scripted to the music, not captured from a dancer.** She wears plain shorts under the dress, because she hops and turns.

## Credits

NEDO, Apache License 2.0; its guard against self-crossing is adapted from Newton, Apache License 2.0. Both are changed here. Anatomy: see [tools](../../tools/README.md). Motion in this public demo uses original procedural routines (`src/motion.js` / `demo/dance/choreography.js`) and supports user-supplied motion JSON clips.
