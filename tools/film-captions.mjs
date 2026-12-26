// Captions of the showcase film from the words of its song.   node tools/film-captions.mjs   writes site/media/showcase.en.vtt
import { writeFileSync } from 'node:fs';
import { WORDS } from '../demo/film/lyrics.js';

// lines as they are read: how many words of the song each one takes, and how it is written
const LINES = [[3, 'Forty-seven genes'], [1, 'Action!'], [7, 'Forty-seven genes in five milliseconds flat'], [4, 'Tall, small, eighty-two'], [4, 'Belly buttons, soft, fat'], [4, 'Sprint around a corner'], [5, 'Zero sliding on the floor'], [5, 'Watch out for the cable!'], [5, 'Whoa! Ragdoll to the core'], [7, 'Flesh and bone in 3JS'], [4, 'What a glorious mess'], [5, 'Study every bruise and scrape'], [7, 'Watch the scabs heal back in shape'], [6, 'Snip that pesky raised mole clean'], [4, 'Freshest dermis ever seen'], [4, 'Plaid flannel, trench coat'], [2, 'Floral dress'], [3, 'Wait… boxing gloves!'], [6, 'Swap ’em off for diamond rings'], [3, 'and ticking watches'], [2, 'Everyone loves'], [2, 'Fifteen piercings'], [7, 'Jump, and watch the pearl necklace bounce'], [6, 'Sixty-six thousand soft tissue tets'], [3, 'Every single ounce'], [3, 'Slice the organs'], [8, 'Spin the satin, slow-mo on the floor'], [4, 'Thirty-two thousand vertices'], [5, 'Who could ask for more?'], [2, 'Human body!'], [2, 'Human body']];
const EFFECTS = [[0.2, 3.5, '[funk intro, heads whoosh by]'], [23.7, 24.35, '[thud]'], [37.1, 38.15, '[camera dives into her eye]'], [43.72, 44.02, '[punch]'], [65.5, 67.2, '[bones rattle, drums build]'], [68.7, 71.4, '[confetti, applause]']];
const time = (t) => `00:${String(Math.floor(t / 60)).padStart(2, '0')}:${(t % 60).toFixed(3).padStart(6, '0')}`, cues = []; let i = 0;
for (const [n, text] of LINES) { const words = WORDS.slice(i, i + n); i += n; cues.push([words[0][0] - 0.06, words.at(-1)[1] + 0.35, text]); }
if (i !== WORDS.length) throw new Error(`${i} words in the lines, ${WORDS.length} in the song`);
for (const e of EFFECTS) cues.push(e); cues.sort((a, b) => a[0] - b[0]);
cues.forEach((c, k) => { const next = cues[k + 1]?.[0] ?? 73; c[1] = Math.min(Math.max(c[1], c[0] + 0.9), next - 0.02, 73); });
writeFileSync(new URL('../site/media/showcase.en.vtt', import.meta.url), `WEBVTT\n\n${cues.map(([a, b, x]) => `${time(a)} --> ${time(b)}\n${x}\n`).join('\n')}`); console.log(cues.length, 'cues', 'shortest', Math.min(...cues.map(([a, b]) => b - a)).toFixed(2));
