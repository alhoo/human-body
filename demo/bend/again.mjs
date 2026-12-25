// How much of the answer is the grid: the same two poses, solved with other cells. node again.mjs write out/x.bin   (env SHIFT, CELL, JOINT, ... as in person.js)
import fs from 'node:fs';
import { makePerson, solvePoses } from './person.js';
import { whoIs } from './train.mjs';
const me = await makePerson(whoIs(+(process.env.WHO ?? 2))), arm = (up, plane, twist = 0, flex = 17) => ({ arm: { up, plane, twist }, elbow: { flex } }), both = (o) => ({ left: o, right: o });
const poses = process.env.FROM ? JSON.parse(fs.readFileSync(new URL(`out/learn/${process.env.WHO}.json`, import.meta.url))).poses.slice(...process.env.FROM.split(',').map(Number)) : [both(arm(130, 5)), both(arm(130, 85)), both(arm(90, 60, 50, 60)), both({ hip: { flex: 80, abd: 10, twist: 20 }, knee: { flex: 90 } })], t = performance.now(), { skins, plain, notes } = solvePoses(me, poses, { tag: `again${process.pid}` });
fs.writeFileSync(process.argv[2], Buffer.concat([Buffer.from(skins.buffer), Buffer.from(plain.buffer), Buffer.from(me.S.buffer)])); console.log(process.argv[2], `${((performance.now() - t) / 1000).toFixed(0)} s`, notes.map((x) => `${x.moved} mm ${x.seconds ?? ''} s`).join(', '));
