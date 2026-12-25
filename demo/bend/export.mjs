// What learn.py needs of the skeleton: out/learn/rig.json (names, joints, faces, weights, which points take part).
import fs from 'node:fs';
import { makePerson, people } from './person.js';
import { whoIs } from './train.mjs';
const me = await makePerson(whoIs(0)), { rig, faces } = people, use = []; me.part.forEach((x, v) => { if (x) use.push(v); });
fs.writeFileSync(new URL('out/learn/rig.json', import.meta.url), JSON.stringify({ names: rig.names, jointNames: rig.joints, coarse: [...rig.coarse], vertices: rig.vertices, skinIndex: [...rig.skinIndex], skinWeight: [...rig.skinWeight].map((x) => +x.toFixed(6)), faces: [...faces], use }));
console.log(use.length, rig.names.join(' '));
