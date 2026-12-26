# hair-check

Measures hair quality so changes to the groom, the solver or the shading can be judged by numbers, not by eye alone. This is phase 0 of the hair production plan.

| Command | What it does | Runtime |
|---|---|---|
| `node tools/hair-check/metrics.mjs` | Shape metrics for the default cases, as JSON | ~25 s |
| `node tools/hair-check/metrics.mjs --sim` | Also simulates a head shake for 90 frames | ~2 min |
| `node tools/hair-check/metrics.mjs --sim --check tools/hair-check/baseline/metrics.json` | Exits 1 if any metric got worse than its tolerance | ~2 min |
| `node tools/hair-check/metrics.mjs --sim --write tools/hair-check/baseline/metrics.json` | Accepts the current state as the new baseline | ~2 min |
| `node tools/hair-check/shoot.mjs` | Six views per case, rendered headless, into `out/hair-check/` | ~1 min |
| `node tools/hair-check/shoot.mjs --check` | Compares a small grey image per case with `baseline/` (fails above a mean difference of 3/255) | ~1 min |
| `node tools/hair-check/shoot.mjs --write` | Accepts the current renders as the new baseline | ~1 min |

Add `--case style:seed:kind` (repeatable) to either script to limit the run, for example `--case long:24:woman`.

To look at a case by hand, open `http://127.0.0.1:8833/tools/hair-check/index.html?style=bob&seed=44` after `npm run serve`. Other parameters: `kind=man`, `color=%23231914`, `only=close|front|top|side|back|threeq`, `nohair`, `nohead` (green head, so gaps show), `size=1600x1000`.

## Metrics

Larger is always worse. The allowed increase per metric is `TOLERANCE` in `metrics.mjs`.

| Metric | Meaning |
|---|---|
| `bare.{front,top,back,left,right}`, `bareMean`, `bareMax` | Fraction of the scalp inside the hairline that is seen uncovered from each side. A software z-buffer is used, with every card counted as opaque, so this finds holes in the geometry: a bald trench along the part, a thin first centimetre at the hairline. |
| `partMm` | Median width of the uncovered part seen from above, for styles that have a part. |
| `kinked` | Fraction of ribbons with a turn of more than 60° between two rows (hooks, zigzags). |
| `inside` | Fraction of ribbon points more than 1 mm inside the head. |
| `deepestMm`, `stretchPct` | Deepest penetration of the skin, and the largest stretch of a strand, during the shake (`--sim`). |
| `buildMs`, `simMs`, `drawMs` | Timings. They are reported but not checked, because they depend on the machine and its load. |

`shoot.mjs` drives Chrome over the DevTools protocol, with no dependencies. Set `CHROME_PATH` if Chrome is not in a standard place. It needs a GPU, or SwiftShader as a fallback, and it can't run inside a sandbox that forbids starting a browser.
