// Hair of the dancer: simulated on the way, on the simulated skin and dress of the same moment.
import { createHairMotion } from '../hairMotion.js';

/** `pose(t)` puts body, bones and skin to time t; `skin(out)` gives the skin in world metres; `over`: points of the dress at rest. */
export function dancerHair(people, character, scene, { pose, skin, over = [], step = 1 / 60, warm = 1.2 }) {
  const hair = createHairMotion(people, character, { guides: 260, rate: 240, exact: true, skin, over }); if (!hair) return null;
  scene.add(hair.group); let now = null;
  return Object.assign(hair, {
    /** Take the hair to time t. Small steps forward go on from the last picture; anything else starts a little earlier and runs up to it. */
    invalidate() { now = null; },
    to(t) {
      if (now === null || t < now || t - now > 0.2) { now = Math.max(0, t - warm); pose(now); hair.reset(); hair.settle(now > 0 ? 0.3 : 1.5); }
      while (now < t - 1e-6) { const next = Math.min(t, now + step); pose(next); hair.update(next - now, { draw: next > t - 1e-6 }); now = next; }
    },
  });
}
