# Flesh at bent joints

Plain skinning blends the matrices of the bones. A folded elbow loses flesh and passes through itself, a raised shoulder swells by up to a third of its volume. This folder simulates what flesh does instead, learns it, and measures the result. What runs in the browser is [`correctives.js`](../correctives.js) with [`correctives.c`](../correctives.c), built to WebAssembly by `correctives.build.sh`.

```js
const learned = await loadCorrectives(read);              // read(file) -> ArrayBuffer of model/<file>
const bend = bendCharacter(people, learned, character);   // skin and clothes of buildHuman
bend.update({ live: true });                              // after posing, in every frame of a moving body: goes on from the frame before
bend.update();                                            // a still: 16 rounds from scratch; { rounds: 40 } for the gate and for films
```

## How it works

1. **Simulate.** `bend.c` holds a body as an elastic lattice of 14 mm cells with the bones, muscles and fat of Phase 3. Muscles contract, skin does not pass through skin. `train.mjs` bends 60 random adults into 24 poses each: single joints through their range, and random poses an arm and a leg can really take.
2. **Learn.** `learn.py` predicts the difference to plain skinning from the angles of the nearby joints, build and sex, by ridge regression. Left and right share one half. The answer is reduced to 15 to 70 patterns per part of the body, 3.7 MB together.
3. **Enforce.** Three things always hold in flesh, so they are not left to the learning: stretched skin is taut, touching skin pushes apart, and every joint keeps its volume. `correctives.c` goes over them until they hold or the given rounds are used up.

Two choices mattered most. The correction is learned in the frame of blended turns (dual quaternions), because the blended matrix collapses exactly where the correction is needed. And the arm is only posed with the twist it takes by itself, give or take what a shoulder can reach: beyond that the flesh can wind either way, and nothing can learn it.

## Measured

On 12 people the learning never saw (17.8 to 41.8 BMI, 35 to 88 years), 37 poses each through the full range of every joint, `node gate.mjs 100 101 ...`:

| | Plain skinning | With correctives | Gate |
|---|---|---|---|
| Volume change at a joint, worst | 31.4 % | 1.7 % | 3 % |
| Overlap of skin with skin, worst | 26 mm (the most the check can see) | 2.3 mm in one pose, 2.0 mm or less in the others | 2 mm |
| Poses that pass both | 130 of 444 | 443 of 444 | all |

Distance to the simulated skin along its normal, on unseen people and poses (rms, before the third step): forearm 4.0 -> 1.9 mm, upper arm 10.2 -> 5.1, chest 7.9 -> 2.8, waist 8.6 -> 2.5, thigh 10.3 -> 4.0, shin 8.7 -> 2.0.

Time per pose on an M3 on battery: 1 to 2 ms for the learned part, 5 to 10 ms more for each round of contact and volume.

## Not met: 3 mm from MHR

MHR (Meta) learned its correctives from body scans, so it is the nearest thing to a real reference here. `tools/human-body/check_bends.py` gives MHR the shape of our person, ties our skin to it, bends both alike and measures how far they part near the joint. For a woman of 65 and a man of 35:

- **The gate asked for 3 mm. Half of the points are within 4.9 to 5.0 mm, and only 33 to 35 % within 3 mm.** Over all bends that is no nearer to MHR than plain skinning (5.4 and 5.5 mm against 5.3 and 5.7).
- Better than plain skinning: elbows (2 to 4.5 mm typically) and hip at 45 degrees. Worse: arms raised or held forward (6.5 to 8.5 mm).
- The simulation itself is just as far from MHR as the learned version. So the difference lies in the simulated flesh or in the comparison, not in the learning.
- The comparison cannot see 3 mm reliably. MHR matches our people at rest only to 3.1 mm, and its hinges sit elsewhere in the limb. Scans of real people in these poses would settle it; MHR alone cannot.

## What is not right yet

- **The one pose that misses the gate** is a heavy man of 70 with an arm pressed across his chest (person 105): 2.3 mm instead of 2.
- **Shoulders** are the least certain part: farthest from MHR, and with the largest learning error. Raised arms are therefore not left to it alone: from 65° on, [`raisedArm.js`](../../src/raisedArm.js) smooths the skin round the shoulder, gives the body's own forms back and opens the armpit. From 48° on the skin also follows the muscles on top of the shoulder ([`shoulderMuscles.js`](../../src/shoulderMuscles.js)): the front, middle and rear deltoid and the upper trapezius, laid between the places on the bones where they begin and end, thicker as they get shorter. Without them half of the flesh over the upper arm bone went missing at 135°; with them five bodies keep 72 to 87 % of it.
- **Clothes** follow the bent skin they were cut from ([`clothOnSkin.js`](../../src/clothOnSkin.js)); necklines, armholes, cuffs and open fronts of tops are evened out along themselves ([`hems.js`](../../src/hems.js)); collars and hoods pass over the folds of the skin.
- **Skin sliding** is only learned roughly (about 4 to 7 mm). It does not change the shape, but a tattoo or a mole would show it.
- **Hands, feet and head** have no correctives; they fade to plain skinning.
- **Deep folds need many rounds.** With 2 rounds, as on the live page, an arm pressed across the chest can still cut in by several millimetres.
- **Clothes** go along with the skin under them. They do not fold.
- **For the game** the learned part is affordable for a few near people. The third step is for close-ups and films until it is made faster.

## Files

`person.js`, `poses.js`: one person ready to bend, and poses. `today.mjs`: plain skinning against the solver. `train.mjs`, `export.mjs`, `learn.py try|fit`: data, export of the rig, error on unseen people, and writing `model/correctives.*`. `gate.mjs`: the table above. `verify.mjs`: checks the inside/outside test of the gate by solid angles. `forMhr.mjs`: data for the MHR comparison. `../bendSheet.mjs`: before-and-after pictures. `out/` can be deleted; the 60 people take about two hours to make again. `learn.py` first rebuilds its cache (240 MB) from them.
