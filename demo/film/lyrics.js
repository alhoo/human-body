// The song, word by word: when each word is sung in `site/media/soundtrack.mp3` (s), and the mouth that sings it.
import { textToLipSync } from '../../src/lipSync.js';

/** [start, end, word]; heard with Whisper and set right by hand against the lyrics. */
export const WORDS = [
  [3.72, 4.40, 'Forty'], [4.40, 5.02, 'seven'], [5.02, 5.70, 'genes'], [6.86, 7.52, 'action'],
  [9.30, 9.58, 'Forty'], [9.58, 9.96, 'seven'], [9.96, 10.30, 'genes'], [10.30, 10.50, 'in'], [10.50, 10.94, 'five'], [10.94, 11.62, 'milliseconds'], [11.62, 12.22, 'flat'],
  [12.62, 12.96, 'tall'], [13.02, 13.42, 'small'], [13.64, 13.92, 'eighty'], [13.92, 14.36, 'two'], [14.56, 14.80, 'belly'], [14.80, 15.22, 'buttons'], [15.42, 15.76, 'soft'], [15.76, 16.28, 'fat'],
  [16.58, 17.02, 'Sprint'], [17.02, 17.60, 'around'], [17.60, 17.76, 'a'], [17.76, 18.28, 'corner'], [18.32, 18.74, 'zero'], [18.74, 19.30, 'sliding'], [19.30, 19.50, 'on'], [19.50, 19.66, 'the'], [19.66, 20.12, 'floor'],
  [20.62, 20.94, 'Watch'], [20.94, 21.28, 'out'], [21.28, 21.66, 'for'], [21.66, 21.92, 'the'], [21.92, 22.36, 'cable'], [22.46, 22.92, 'whoa'], [23.06, 23.38, 'ragdoll'], [23.38, 23.56, 'to'], [23.56, 23.76, 'the'], [23.76, 24.16, 'core'],
  [24.42, 24.72, 'Flesh'], [24.72, 24.86, 'and'], [24.86, 25.18, 'bone'], [25.18, 25.38, 'in'], [25.38, 25.64, 'three'], [25.64, 25.90, 'jay'], [25.90, 26.26, 'ess'], [26.60, 26.82, 'what'], [26.82, 26.94, 'a'], [26.94, 27.48, 'glorious'], [27.48, 27.98, 'mess'],
  [28.42, 28.68, 'Study'], [28.68, 29.12, 'every'], [29.12, 29.60, 'bruise'], [29.60, 29.76, 'and'], [29.76, 30.10, 'scrape'], [30.16, 30.54, 'watch'], [30.54, 30.72, 'the'], [30.72, 31.12, 'scabs'], [31.12, 31.32, 'heal'], [31.32, 31.54, 'back'], [31.54, 31.68, 'in'], [31.68, 32.04, 'shape'],
  [32.06, 32.44, 'Snip'], [32.44, 32.74, 'that'], [32.74, 33.18, 'pesky'], [33.18, 33.48, 'raised'], [33.48, 33.76, 'mole'], [33.76, 34.22, 'clean'], [34.26, 34.70, 'freshest'], [34.70, 35.20, 'dermis'], [35.20, 35.54, 'ever'], [35.54, 37.84, 'seen'],
  [39.56, 39.98, 'Plaid'], [39.98, 40.60, 'flannel'], [40.72, 40.96, 'trench'], [40.96, 41.24, 'coat'], [41.36, 41.62, 'floral'], [41.62, 41.94, 'dress'], [42.02, 42.48, 'wait'], [42.82, 43.14, 'boxing'], [43.14, 43.60, 'gloves'],
  [44.06, 44.18, 'Swap'], [44.18, 44.28, 'em'], [44.28, 44.46, 'off'], [44.46, 44.62, 'for'], [44.62, 45.02, 'diamond'], [45.02, 45.42, 'rings'], [45.42, 45.64, 'and'], [45.64, 45.96, 'ticking'], [45.96, 46.36, 'watches'], [46.52, 47.26, 'everyone'], [47.26, 47.76, 'loves'],
  [47.84, 48.38, 'Fifteen'], [48.38, 49.04, 'piercings'], [49.12, 49.42, 'jump'], [49.42, 49.58, 'and'], [49.58, 49.88, 'watch'], [49.88, 50.10, 'the'], [50.10, 50.50, 'pearl'], [50.50, 51.08, 'necklace'], [51.08, 51.60, 'bounce'],
  [51.72, 52.10, 'Sixty'], [52.10, 52.42, 'six'], [52.42, 53.00, 'thousand'], [53.02, 53.48, 'soft'], [53.48, 54.00, 'tissue'], [54.00, 54.44, 'tets'], [54.52, 55.02, 'every'], [55.02, 55.52, 'single'], [55.52, 56.06, 'ounce'],
  [56.12, 56.42, 'Slice'], [56.42, 56.60, 'the'], [56.60, 57.02, 'organs'], [57.16, 57.40, 'spin'], [57.40, 57.56, 'the'], [57.56, 58.02, 'satin'], [58.08, 58.34, 'slow'], [58.34, 58.60, 'moe'], [58.60, 59.02, 'on'], [59.02, 59.28, 'the'], [59.28, 59.76, 'floor'],
  [59.80, 60.06, 'Thirty'], [60.06, 60.40, 'two'], [60.40, 61.40, 'thousand'], [61.46, 62.36, 'vertices'], [62.44, 62.96, 'who'], [62.96, 63.46, 'could'], [63.46, 63.98, 'ask'], [63.98, 64.34, 'for'], [64.34, 66.60, 'more'],
  [67.40, 67.92, 'Human'], [67.92, 68.60, 'body'], [71.62, 72.18, 'Human'], [72.18, 72.86, 'body'],
];

const events = [];
for (const [a, b, word] of WORDS) {
  const said = textToLipSync(word, { leadPad: 0, tailPad: 0 }).events; if (!said.length) continue;
  const from = said[0].start, k = (b - a) / Math.max(1e-3, said[said.length - 1].end - from);
  for (const e of said) events.push({ ...e, start: a + (e.start - from) * k, end: a + (e.end - from) * k });
}
// a track of the engine keeps its own list of events and its length: one as long as the song, filled with ours
const track = textToLipSync('a', { leadPad: 0, tailPad: 80 }); track.events.length = 0; track.events.push(...events);
const EVENT_AT = (t) => events.some((e) => t > e.start - 0.14 && t < e.end + 0.14);
/** Mouth shape at time t of the song, as weights of the face rig. */
export const mouthAt = (t) => (EVENT_AT(t) ? track.evaluate(t) : null);
export const wordAt = (t) => WORDS.find(([a, b]) => t >= a && t < b);
export const BEAT = 0.4992, beat = (t) => (t - 0.2) / BEAT;
/** 1 on every beat: rises for `lead` seconds before it and sinks after it, without a jump, so a body that bobs to it dances and does not twitch. */
export const pulse = (t, lead = 0.17) => { const p = (((t - 0.2) % BEAT) + BEAT) % BEAT, u = p > BEAT - lead ? (BEAT - p) / lead : Math.min(1, p / (BEAT - lead)); return 1 - u * u * (3 - 2 * u); };
