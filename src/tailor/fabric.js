// Fabric: what a cloth looks like from a hand's breadth away and from across the street. Each is a small tile of its knit or weave, computed once as
// heights and yarn colours, so that far away it blurs into an even surface instead of shimmering. Seams and stitches come from the sheet (sheet.js).
import * as THREE from 'three';
import { rng } from '../vendor/geometry.js';

const fract = (x) => x - Math.floor(x), smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

const TURN = Math.PI * 2, spots = new Map();
/** Round lumps, one in each cell of a pattern that repeats after n x m cells: 1 on top of one, 0 between them. */
function lumps(x, y, n, m) {
  const id = `${n}|${m}`; if (!spots.has(id)) { const r = rng(n * 31 + m); spots.set(id, Float32Array.from({ length: n * m * 2 }, () => 0.15 + 0.7 * r())); } const S = spots.get(id), i = Math.floor(x), j = Math.floor(y); let d = 9;
  for (let a = i - 1; a <= i + 1; a++) for (let b = j - 1; b <= j + 1; b++) { const k = ((((b % m) + m) % m) * n + (((a % n) + n) % n)) * 2; d = Math.min(d, (a + S[k] - x) ** 2 + (b + S[k + 1] - y) ** 2); } return Math.sqrt(Math.max(0, 1 - d * 1.15));
}
/** Curls of a fleece: each a tuft of its own height, twisted like a snail. */
function curls(x, y, n, m) {
  const id = `c${n}|${m}`; if (!spots.has(id)) { const r = rng(n * 17 + m); spots.set(id, Float32Array.from({ length: n * m * 4 }, () => r())); } const S = spots.get(id), i = Math.floor(x), j = Math.floor(y); let top = 0;
  for (let a = i - 2; a <= i + 2; a++) for (let b = j - 2; b <= j + 2; b++) { const k = ((((b % m) + m) % m) * n + (((a % n) + n) % n)) * 4, dx = x - a - 0.1 - 0.8 * S[k], dy = y - b - 0.1 - 0.8 * S[k + 1], d = Math.hypot(dx, dy) / (0.72 + 0.35 * S[k + 2]); if (d < 1) top = Math.max(top, (1 - d * d) * (0.62 + 0.38 * S[k + 3]) * (0.86 + 0.14 * Math.cos(Math.atan2(dy, dx) * (S[k] > 0.5 ? 1 : -1) + d * 9 + S[k + 1] * TURN))); }
  return top;
}
/** `yarn(u, v)` for a tile of `n` x `m` repeats: [height in mm, colour share] with u, v in repeats. */
const WEAVES = {
  // wales of V-shaped stitches
  jersey: { size: 0.0128, n: 12, m: 14, bump: 0.9, yarn: (u, v) => { const x = fract(u) - 0.5, a = Math.abs(x) * 2, t = fract(v + a * 0.55); return [0.16 * Math.sin(Math.PI * Math.min(1, a * 1.02)) ** 0.7 * (0.72 + 0.28 * Math.sin(Math.PI * t)), 1]; } },
  micro: { size: 0.0064, n: 12, m: 14, bump: 0.5, yarn: (u, v) => WEAVES.jersey.yarn(u, v) },
  rib: { size: 0.0176, n: 8, m: 16, bump: 1, yarn: (u, v) => { const x = fract(u), ridge = smooth(0.02, 0.3, x) * smooth(0.98, 0.7, x), w = fract(u * 2) - 0.5, a = Math.abs(w) * 2, t = fract(v + a * 0.5); return [0.62 * ridge + 0.07 * Math.sin(Math.PI * a) * (0.6 + 0.4 * Math.sin(Math.PI * t)), 1]; } },
  // thick yarn on thick needles: the same stitches, large enough to be counted
  knit: { size: 0.036, n: 8, m: 10, bump: 0.8, yarn: (u, v) => { const [h, c] = WEAVES.jersey.yarn(u, v); return [h * 4.4 + 0.10 * lumps(u * 6, v * 6, 48, 60), c]; } },
  // 3/1 twill: the warp runs over three wefts and under one, a step further with every yarn
  denim: { size: 0.0132, n: 24, m: 20, bump: 1, yarn: (u, v) => { const i = Math.floor(u), j = Math.floor(v), x = fract(u) - 0.5, y = fract(v) - 0.5, under = (((i + j) % 4) + 4) % 4 === 0; if (under) return [0.1 * Math.sqrt(Math.max(0, 1 - (y * 1.9) ** 2)), 0]; const k = (((i + j) % 4) + 4) % 4, s = (k - 1 + fract(v)) / 3; return [0.22 * Math.sqrt(Math.max(0, 1 - (x * 1.95) ** 2)) * (0.62 + 0.38 * Math.sin(Math.PI * s)), 1]; } },
  // fulled wool: a twill under a nap of short hairs
  wool: { size: 0.0144, n: 12, m: 12, bump: 0.8, yarn: (u, v) => { const t = fract((u + v) / 2), hair = lumps(u * 3, v * 3, 36, 36); return [0.16 * Math.sin(Math.PI * t) ** 0.8 + 0.2 * hair, 1]; } },
  // shearling: curls that stand close together
  sherpa: { size: 0.058, n: 10, m: 10, bump: 0.85, even: true, yarn: (u, v) => [2.5 * curls(u, v, 10, 10) + 0.16 * lumps(u * 5, v * 5, 50, 50), 1] },
  // one over, one under, of fine yarn
  plain: { size: 0.0084, n: 24, m: 24, bump: 0.7, yarn: (u, v) => { const over = (Math.floor(u) + Math.floor(v)) % 2 === 0, x = fract(u) - 0.5, y = fract(v) - 0.5, [across_, along_] = over ? [x, y] : [y, x]; return [0.1 * Math.sqrt(Math.max(0, 1 - (across_ * 1.9) ** 2)) * (0.55 + 0.45 * Math.cos(Math.PI * along_)), over ? 1 : 0.95]; } },
  twill: { size: 0.0108, n: 24, m: 18, bump: 0.8, yarn: (u, v) => { const i = Math.floor(u), j = Math.floor(v), x = fract(u) - 0.5, y = fract(v) - 0.5, k = (((i + j) % 3) + 3) % 3; if (k === 0) return [0.07 * Math.sqrt(Math.max(0, 1 - (y * 1.9) ** 2)), 0.9]; const s = (k - 1 + fract(v)) / 2; return [0.15 * Math.sqrt(Math.max(0, 1 - (x * 1.95) ** 2)) * (0.6 + 0.4 * Math.sin(Math.PI * s)), 1]; } },
};
/** How the fabrics behave: weight kg/m², bending stiffness N m, and how they take light. */
export const CLOTHS = {
  heavyJersey: { weave: 'jersey', weight: 0.26, stiff: 2.2e-5, rough: 0.93, sheen: 0.55, streak: 0.05, mottle: 0.05, crease: 0.4 },
  stretchJersey: { weave: 'micro', weight: 0.2, stiff: 0.7e-5, give: 0.02, rough: 0.82, sheen: 0.5, streak: 0.03, mottle: 0.03 },
  ribbed: { weave: 'rib', weight: 0.22, stiff: 1.0e-5, give: 0.015, rough: 0.92, sheen: 0.5, streak: 0.03, mottle: 0.04, crease: 0.3 },
  sport: { weave: 'micro', weight: 0.21, stiff: 0.9e-5, give: 0.02, rough: 0.68, sheen: 0.45, streak: 0.02, mottle: 0.03 },
  mesh: { weave: 'jersey', weight: 0.13, stiff: 0.7e-5, give: 0.01, rough: 0.8, sheen: 0.4, streak: 0.02, mottle: 0.05, allowance: 0.25, crease: 1.6 },
  nylon: { weave: 'plain', weight: 0.11, stiff: 1.6e-5, rough: 0.62, sheen: 0.35, streak: 0.02, mottle: 0.04, allowance: 0.35, crease: 1.8 },
  sweat: { weave: 'jersey', weight: 0.33, stiff: 5e-5, rough: 0.97, sheen: 0.8, streak: 0.06, mottle: 0.05, heather: 0.32, crease: 0.45 },
  twill: { weave: 'twill', weight: 0.27, stiff: 7e-5, rough: 0.86, sheen: 0.25, streak: 0.08, mottle: 0.07, allowance: 0.45, crease: 1.7 },
  poplin: { weave: 'plain', weight: 0.17, stiff: 3.2e-5, rough: 0.8, sheen: 0.22, streak: 0.04, mottle: 0.05, allowance: 0.45, crease: 2.1 },
  washed: { weave: 'twill', weight: 0.33, stiff: 1.5e-4, rough: 0.93, sheen: 0.2, streak: 0.1, mottle: 0.13, allowance: 0.6, wear: 0.5, crease: 2.2 },
  flannel: { weave: 'twill', weight: 0.22, stiff: 2.2e-5, rough: 0.97, sheen: 0.6, streak: 0.03, mottle: 0.06, allowance: 0.45, crease: 1.5 },
  gabardine: { weave: 'twill', weight: 0.31, stiff: 1.3e-4, rough: 0.78, sheen: 0.25, streak: 0.04, mottle: 0.04, allowance: 0.55, crease: 1.1 },
  crepe: { weave: 'plain', weight: 0.14, stiff: 0.8e-5, give: 0.008, rough: 0.8, sheen: 0.3, streak: 0.02, mottle: 0.04, allowance: 0.25, crease: 0.8 },
  wool: { weave: 'wool', weight: 0.42, stiff: 2e-4, rough: 1, sheen: 0.8, streak: 0.03, mottle: 0.07, allowance: 0.5, crease: 0.8 },
  shearling: { weave: 'sherpa', weight: 0.4, stiff: 1.6e-4, rough: 1, sheen: 0.9, streak: 0, mottle: 0.1, allowance: 0 },
  fleece: { weave: 'jersey', weight: 0.3, stiff: 6e-5, rough: 0.97, sheen: 0.7, streak: 0.05, mottle: 0.06, crease: 0.6 },
  knit: { weave: 'knit', weight: 0.5, stiff: 2e-4, rough: 1, sheen: 0.85, streak: 0.03, mottle: 0.08, heather: 0.1, allowance: 0 },
  denim: { weave: 'denim', weight: 0.4, stiff: 1.6e-4, rough: 0.88, sheen: 0.12, streak: 0.2, mottle: 0.12, allowance: 0.5, wear: 0.85, crease: 0.35 },
};

const tiles = new Map(), shared = (data, px) => { const t = new THREE.DataTexture(data, px, px, THREE.RGBAFormat); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.anisotropy = 16; t.needsUpdate = true; t.userData.shared = true; return t; };
/** Tile of a weave: red and green the slope, blue how deep it lies, alpha the colour of the yarn. */
function weaveTile(name) {
  if (tiles.has(name)) return tiles.get(name); const w = WEAVES[name], px = 256, r = rng(7), H = new Float32Array(px * px), C = new Float32Array(px * px), thick = Array.from({ length: w.n }, () => (w.even ? 1 : 0.86 + 0.28 * r())); let top = 0;
  for (let y = 0; y < px; y++) for (let x = 0; x < px; x++) { const u = ((x + 0.5) / px) * w.n, v = ((y + 0.5) / px) * w.m, [h, c] = w.yarn(u, v); H[y * px + x] = h * thick[Math.floor(u)]; C[y * px + x] = c * (0.94 + 0.06 * thick[Math.floor(u)]); top = Math.max(top, H[y * px + x]); }
  const data = new Uint8Array(px * px * 4), step = (w.size * 1000) / px; for (let y = 0; y < px; y++) for (let x = 0; x < px; x++) { const o = y * px + x, dx = (H[y * px + ((x + 1) % px)] - H[y * px + ((x + px - 1) % px)]) / (2 * step) * w.bump, dy = (H[((y + 1) % px) * px + x] - H[((y + px - 1) % px) * px + x]) / (2 * step) * w.bump, l = Math.hypot(dx, dy, 1); data[o * 4] = 127.5 - (127.5 * dx) / l; data[o * 4 + 1] = 127.5 - (127.5 * dy) / l; data[o * 4 + 2] = 255 * (H[o] / top); data[o * 4 + 3] = 255 * Math.min(1, C[o]); }
  const t = shared(data, px); tiles.set(name, t); return t;
}
/** Unevenness of yarn over a quarter of a metre: red streaks along the warp, green clouds, blue single fibres of another colour, alpha creases. */
function unevenTile() {
  if (tiles.has('uneven')) return tiles.get('uneven'); const px = 512, r = rng(11), grid = (n, m) => { const g = Float32Array.from({ length: n * m }, () => r()); return (x, y) => { const a = x * n, b = y * m, i = Math.floor(a), j = Math.floor(b), u = a - i, v = b - j, s = u * u * (3 - 2 * u), t = v * v * (3 - 2 * v), at = (p, q) => g[(((q % m) + m) % m) * n + (((p % n) + n) % n)]; return (at(i, j) * (1 - s) + at(i + 1, j) * s) * (1 - t) + (at(i, j + 1) * (1 - s) + at(i + 1, j + 1) * s) * t; }; };
  const s1 = grid(256, 7), s2 = grid(110, 4), c1 = grid(5, 5), c2 = grid(13, 13), c3 = grid(34, 34), f1 = grid(200, 64), f2 = grid(340, 120), k1 = grid(18, 9), k2 = grid(40, 21), data = new Uint8Array(px * px * 4);
  for (let y = 0; y < px; y++) for (let x = 0; x < px; x++) { const u = (x + 0.5) / px, v = (y + 0.5) / px, o = (y * px + x) * 4; data[o] = 255 * (0.6 * s1(u, v) + 0.4 * s2(u, v)); data[o + 1] = 255 * (0.5 * c1(u, v) + 0.3 * c2(u, v) + 0.2 * c3(u, v)); data[o + 2] = 255 * smooth(0.52, 0.9, 0.5 * f1(u + 0.02 * c3(u, v), v) + 0.5 * f2(u, v)); data[o + 3] = 255 * (0.6 * k1(u, v) + 0.4 * k2(u, v)); }
  const t = shared(data, px); tiles.set('uneven', t); return t;
}

const COMMON = /* glsl */`
uniform sampler2D uTile, uTileB, uUneven, uSheet; uniform float uTileSize, uTileSizeB, uYarns, uYarnsB, uStreak, uMottle, uHeather, uWear, uAllowance, uCamo, uRelief, uCrease, uLined, uPile, uPileB, uShine; uniform vec3 uSett, uLining, uCloth, uWeft, uFade, uThread, uCamoA, uCamoB, uCamoC, uMetal;
varying vec2 vCut, vSheet; varying vec4 vLook; // hollow, inside, second weave, metal
float hbHeight = 0.0; vec3 hbWeave = vec3( 0.0, 0.0, 1.0 ); float hbThread = 0.0;
float hbN( vec2 p ) { vec2 i = floor( p ), f = fract( p ); f = f * f * ( 3.0 - 2.0 * f ); vec4 h = fract( sin( vec4( dot( i, vec2( 127.1, 311.7 ) ), dot( i + vec2( 1, 0 ), vec2( 127.1, 311.7 ) ), dot( i + vec2( 0, 1 ), vec2( 127.1, 311.7 ) ), dot( i + 1.0, vec2( 127.1, 311.7 ) ) ) ) * 43758.5453 ); return mix( mix( h.x, h.y, f.x ), mix( h.z, h.w, f.x ), f.y ); }
// cotton keeps creases where it was sat on and folded; metres in, metres out
float hbCreases( vec2 p ) { vec2 q = p + 0.02 * vec2( hbN( p * 17.0 ), hbN( p * 17.0 + 9.0 ) ); float a = hbN( q * vec2( 13.0, 30.0 ) + 3.0 ), b = hbN( q * vec2( 42.0, 24.0 ) + 40.0 ), c = hbN( q * vec2( 60.0, 95.0 ) ); return 0.0016 * a + 0.00085 * b + 0.0003 * c; }
float hbBand( float t, float a, float b ) { float e = 0.006 + fwidth( t ); return smoothstep( a - e, a + e, t ) * smoothstep( b + e, b - e, t ); }
// the stripes of a plaid in one direction, over one repeat
vec3 hbSett( float t, vec3 wide ) { vec3 c = uCloth; c = mix( c, uCamoC, 0.75 * hbBand( t, 0.52, 0.66 ) ); c = mix( c, wide, hbBand( t, 0.05, 0.30 ) ); c = mix( c, uCamoB, max( max( hbBand( t, 0.015, 0.06 ), hbBand( t, 0.29, 0.345 ) ), max( 0.85 * hbBand( t, 0.40, 0.418 ), max( 0.85 * hbBand( t, 0.585, 0.605 ), 0.85 * hbBand( t, 0.80, 0.822 ) ) ) ) ); return mix( c, uCloth, 0.5 * hbBand( t, 0.17, 0.182 ) ); }
// a print of flowers with five petals and leaves, one in some of the cells of a grid
vec3 hbFlowers( vec3 cloth, vec2 p, float cell, float seed, float many, vec3 petal, float w ) {
  vec2 q = p / cell, c0 = floor( q ); w = w / cell + 0.006;
  for ( int a = -1; a <= 1; a ++ ) for ( int b = -1; b <= 1; b ++ ) { vec2 c = c0 + vec2( a, b ); vec4 h = fract( sin( vec4( dot( c, vec2( 127.1, 311.7 ) ), dot( c, vec2( 269.5, 183.3 ) ), dot( c, vec2( 419.2, 371.9 ) ), dot( c, vec2( 97.3, 157.1 ) ) ) + seed ) * 43758.5453 ); if ( h.w > many ) continue;
    vec2 d = q - c - 0.22 - 0.56 * h.xy; float r = length( d ), t = atan( d.y, d.x ) + h.z * 6.2832, R = 0.30 + 0.12 * h.x;
    for ( int k = 0; k < 2; k ++ ) { float e = h.z * 9.0 + float( k ) * 2.3, u = dot( d, vec2( cos( e ), sin( e ) ) ) - R * 1.05, v = dot( d, vec2( - sin( e ), cos( e ) ) ), leaf = abs( v ) - 0.085 * max( 0.0, 1.0 - u * u / ( 0.052 ) ); cloth = mix( cloth, uCamoC * ( 0.85 + 0.3 * smoothstep( 0.0, 0.03, abs( v ) ) ), smoothstep( w, - w, leaf ) * step( abs( u ), 0.23 ) ); }
    float edge = R * ( 0.60 + 0.40 * pow( abs( cos( 2.5 * t ) ), 0.7 ) ); cloth = mix( cloth, petal * ( 0.70 + 0.34 * smoothstep( 0.05, R, r ) - 0.10 * smoothstep( 0.93, 1.0, abs( cos( 2.5 * t ) ) ) ), smoothstep( w, - w, r - edge ) ); cloth = mix( cloth, uCamoB * 0.55, smoothstep( w, - w, r - R * 0.24 ) ); }
  return cloth;
}
float hbCamo( vec2 p, float s ) { vec2 q = p + 0.055 * vec2( hbN( p * 17.0 + s ), hbN( p * 19.0 + 7.0 + s ) ); return hbN( q * vec2( 7.0, 12.0 ) + s * 3.7 ) * 0.62 + hbN( q * vec2( 21.0, 30.0 ) + s ) * 0.28 + hbN( q * 70.0 + s ) * 0.10; }
`;
const COLOUR = /* glsl */`
  vec4 tl = vLook.z > 0.5 ? texture2D( uTileB, vCut / uTileSizeB, 0.7 ) : texture2D( uTile, vCut / uTileSize, 0.7 ), un = texture2D( uUneven, vCut / 0.25 ), sh = texture2D( uSheet, vSheet );
  hbWeave = vec3( tl.rg * 2.0 - 1.0, 1.0 );
  vec3 cloth = uCloth;
  if ( uCamo > 3.5 ) { float t = fract( vCut.y / uSett.x ); cloth = mix( cloth, uCamoA, hbBand( t, 0.3, 0.3 + uSett.y ) ); } // stripes across
  else if ( uCamo > 2.5 ) { float w = 0.5 * ( length( dFdx( vCut ) ) + length( dFdy( vCut ) ) ); cloth = hbFlowers( cloth, vCut + 3.0, 0.027, 5.0, 0.5, uCamoB, w ); cloth = hbFlowers( cloth, vCut, 0.062, 1.0, 0.72, uCamoA, w ); }
  else if ( uCamo > 1.5 ) { // plaid: a twill of both where they cross; the broad stripes of the weft are of the strong colour and beaten close, those of the warp are pale
    vec2 q = vCut + 0.0007 * vec2( hbN( vCut * 900.0 ), hbN( vCut.yx * 900.0 ) ), r = q / uSett.xy + vec2( 0.56, 0.35 ); float tw = ( vCut.x + vCut.y ) / 0.0024, wt = fwidth( tw ); float over = mix( smoothstep( 0.3, 0.7, abs( fract( tw ) - 0.5 ) * 2.0 ), 0.5, clamp( wt * 1.6, 0.0, 1.0 ) );
    r -= floor( r ); vec3 warp = hbSett( r.x, mix( mix( uCloth, uCamoC, 0.7 ), uCamoA, uSett.z ) ), weft = hbSett( r.y, uCamoA ); cloth = mix( warp, weft, mix( 0.12 + 0.76 * over, 1.0, 0.82 * ( 1.0 - uSett.z ) * hbBand( r.y, 0.015, 0.345 ) ) ); cloth *= 0.9 + 0.2 * hbN( vCut * vec2( 2100.0, 1500.0 ) );
  } else if ( uCamo > 0.5 ) { float a = hbCamo( vCut, 1.0 ), b = hbCamo( vCut, 23.0 ), c = hbCamo( vCut, 51.0 ), w = fwidth( a ) + 0.002; cloth = mix( cloth, uCamoA, smoothstep( 0.55 - w, 0.55 + w, a ) ); cloth = mix( cloth, uCamoB, smoothstep( 0.60 - w, 0.60 + w, b ) ); cloth = mix( cloth, uCamoC, smoothstep( 0.665 - w, 0.665 + w, c ) ); }
  bool second = uLined > 0.5 && vLook.z > 0.5; if ( second ) cloth = uLining;
  float edge = sh.b, high = max( 0.0, - vLook.x ), low = max( 0.0, vLook.x );
  if ( uWear > 0.0 && ! second ) { // indigo sits on the outside of the yarn: it goes where cloth is rubbed, on ridges, seams and folded edges
    float rub = 0.30 + 0.80 * ( un.g - 0.5 ) + 1.0 * high - 0.9 * low + 0.55 * exp( - edge * edge / 5.0 ) * ( 0.25 + 1.5 * un.a ) - 0.22 * exp( - ( edge - 5.0 ) * ( edge - 5.0 ) / 8.0 ) * ( 1.4 - 1.5 * un.a );
    cloth = mix( cloth, uFade, clamp( uWear * sh.a * ( rub + uStreak * 2.2 * ( un.r - 0.5 ) ), 0.0, 1.0 ) );
    cloth = mix( uWeft, cloth, 0.60 + 0.40 * tl.a );
  } else cloth *= 1.0 + uStreak * ( un.r - 0.5 ) * 2.0;
  cloth *= 1.0 + uMottle * ( un.g - 0.5 ) * 2.0;
  cloth = mix( cloth, uWeft, uHeather * un.b );
  cloth *= mix( 1.0, 0.62 + 0.52 * tl.b, 0.75 );
  float pile = vLook.z > 0.5 ? uPileB : uPile; cloth *= mix( 1.0, 0.34 + 0.78 * smoothstep( 0.0, 0.72, tl.b ), pile );
  cloth *= 1.0 - 0.30 * min( 1.0, low * 1.6 );
  // stitches: a thread that dives into the cloth, and the cloth it draws in
  float d = sh.r, aa = max( fwidth( d ), 0.04 ), run = fract( sh.g ), sharp = clamp( 0.55 / aa, 0.0, 1.0 ), stitch = smoothstep( 0.40 + aa, 0.40 - aa * 0.4, d ) * mix( 0.7, smoothstep( 0.02, 0.14, run ) * smoothstep( 0.86, 0.72, run ), clamp( 1.6 - fwidth( sh.g ) * 3.0, 0.0, 1.0 ) ) * sharp;
  hbThread = stitch; float bow = sin( 3.14159 * clamp( run / 0.86, 0.0, 1.0 ) );
  hbHeight = 0.0003 * stitch * sqrt( max( 0.0, 1.0 - d * d / 0.25 ) ) * ( 0.4 + 0.6 * bow ) - 0.00022 * exp( - d * d / 1.3 ) * sharp;
  cloth *= 1.0 - 0.20 * exp( - d * d / 0.7 ) * ( 1.0 - stitch ) * sharp;
  cloth = mix( cloth, uThread * ( 0.72 + 0.4 * bow ), stitch );
  // seams: a groove, and the folded cloth under it that stands out a little
  float gs = max( fwidth( edge ), 0.05 ), groove = exp( - edge * edge / ( 0.22 + gs * gs ) ) * clamp( 0.8 / gs, 0.0, 1.0 ); cloth *= 1.0 - 0.45 * groove;
  hbHeight += - 0.00035 * groove + 0.001 * uAllowance * smoothstep( 8.0, 6.0, edge ) + uRelief * 0.0011 * exp( - edge / 6.0 ) * ( un.a - 0.5 );
  if ( pile > 0.0 ) hbHeight += pile * ( 0.0045 * hbN( vCut * 62.0 ) + 0.002 * hbN( vCut * 130.0 ) );
  if ( uCrease > 0.0 ) hbHeight += uCrease * hbCreases( vCut );
  if ( ( ! gl_FrontFacing || vLook.y > 0.5 ) && uLined > 0.5 ) cloth = uLining * ( 0.78 + 0.2 * tl.b );
  else if ( ! gl_FrontFacing || vLook.y > 0.5 ) cloth = mix( cloth, uWeft, uWear > 0.0 ? 0.45 : 0.0 ) * 0.72;
  if ( vLook.w > 0.5 ) { cloth = uMetal * ( 0.75 + 0.5 * un.g ); if ( vLook.z > 0.5 ) { float t = vCut.y / 0.0027, w = fwidth( t ); cloth *= mix( smoothstep( 0.18, 0.3, abs( fract( t ) - 0.5 ) ) * 1.1 + 0.12, 0.6, clamp( w * 1.5, 0.0, 1.0 ) ); } // teeth of a zip
    hbHeight = 0.0; hbWeave = vec3( 0.0, 0.0, 1.0 ); }
  diffuseColor.rgb = cloth;
`;
const NORMAL = /* glsl */`
  { vec3 px = dFdx( - vViewPosition ), py = dFdy( - vViewPosition ), a = cross( py, normal ), b = cross( normal, px ); vec2 s = dFdx( vCut ), t = dFdy( vCut ); vec3 T = a * s.x + b * t.x, B = a * s.y + b * t.y; float k = max( dot( T, T ), dot( B, B ) ); k = k > 0.0 ? inversesqrt( k ) : 0.0;
    float side = dot( px, a ); vec3 g = sign( side ) * ( dFdx( hbHeight ) * a + dFdy( hbHeight ) * b ); vec3 n = normalize( abs( side ) * normal - g );
    float far = smoothstep( 0.2, 1.1, length( s ) * ( vLook.z > 0.5 ? uYarnsB / uTileSizeB : uYarns / uTileSize ) ); normal = normalize( n + ( T * hbWeave.x + B * hbWeave.y ) * k * sign( side ) * ( 1.0 - hbThread ) * ( 1.0 - 0.9 * far ) ); }
`;

/** Material of a cloth. `color`, `weft` (second yarn), `fade` (worn), `thread`: colours; `camo`, `plaid`, `flowers`, `stripes`: up to three more colours, for spots, crossed stripes, a print, or stripes across; `sett`: [width, height, even] of one repeat of a plaid, metres, `even` 1 if both ways are alike; or [height, share] of a stripe; `shine`: 0 for buttons of horn or plastic; `lining`: of the inside and of pieces of the second weave; `sheet`: texture from `drawSheet`. */
export function clothMaterial(cloth, { color = '#888888', weft = '#f2f0ea', fade = null, thread = null, camo = null, sheet, weave = null, second = 'rib', metal = '#b59c6e', relief = 1, lining = null, plaid = null, flowers = null, stripes = null, sett = null, shine = 1 }) {
  const C = CLOTHS[cloth], w = weave ?? C.weave, c = (x) => new THREE.Color(x), base = c(color), m = new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: C.rough, sheen: C.sheen, sheenRoughness: 0.55, sheenColor: base.clone().lerp(c('#ffffff'), 0.1).multiplyScalar(0.4), specularIntensity: 0.32, side: THREE.DoubleSide });
  const u = { uTile: { value: weaveTile(w) }, uTileSize: { value: WEAVES[w].size }, uYarns: { value: WEAVES[w].n }, uTileB: { value: weaveTile(second) }, uTileSizeB: { value: WEAVES[second].size }, uYarnsB: { value: WEAVES[second].n }, uMetal: { value: c(metal) }, uUneven: { value: unevenTile() }, uSheet: { value: sheet }, uStreak: { value: C.streak }, uMottle: { value: C.mottle }, uHeather: { value: C.heather ?? 0 }, uWear: { value: C.wear ?? 0 }, uAllowance: { value: C.allowance ?? 0.15 }, uRelief: { value: relief }, uCrease: { value: C.crease ?? 0 }, uCamo: { value: camo ? 1 : plaid ? 2 : flowers ? 3 : stripes ? 4 : 0 }, uShine: { value: shine }, uSett: { value: new THREE.Vector3(...(sett ?? (stripes && !plaid ? [0.026, 0.42] : [0.17, 0.205, 0]))) }, uLined: { value: lining ? 1 : 0 }, uPile: { value: w === 'sherpa' ? 1 : 0 }, uPileB: { value: second === 'sherpa' ? 1 : 0 }, uLining: { value: c(lining ?? color) },
    uCloth: { value: base }, uWeft: { value: c(weft) }, uFade: { value: c(fade ?? color) }, uThread: { value: c(thread ?? color) }, ...Object.fromEntries(['A', 'B', 'C'].map((k, i) => [`uCamo${k}`, { value: c((camo ?? plaid ?? flowers ?? stripes)?.[i] ?? color) }])) };
  m.userData.uniforms = u; m.userData.sheet = sheet;
  m.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, u);
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute vec2 cut, sheet; attribute vec4 look; uniform float uPile;\nvarying vec2 vCut, vSheet; varying vec4 vLook;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvCut = cut; vSheet = sheet; vLook = look;\nif ( uPile > 0.0 ) { vec2 q = vec2( abs( cut.x ), cut.y ) * 95.0; transformed += objectNormal * 0.0016 * ( sin( q.x * 1.3 + 2.0 * sin( q.y * 0.9 ) ) * sin( q.y * 1.7 + 1.4 * sin( q.x * 0.8 ) ) + 0.5 * sin( q.x * 2.9 + q.y * 2.3 ) ); } // tufts\n');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\n' + COMMON).replace('#include <color_fragment>', '#include <color_fragment>\n{' + COLOUR + '}').replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nif ( vLook.w > 0.5 ) roughnessFactor = 0.42;').replace('#include <metalnessmap_fragment>', '#include <metalnessmap_fragment>\nif ( vLook.w > 0.5 ) metalnessFactor = 0.9 * uShine;').replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>\n' + NORMAL);
  };
  m.customProgramCacheKey = () => 'hb-cloth-11'; return m;
}
