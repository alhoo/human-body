// Search for the feature points nearest to a place in cellular (Voronoi) noise, written for GPUs: skin does this several times per pixel.
//
// Each cell holds one point, in [lo, lo + span] of the cell on every axis. The cells are written out one by one instead of in loops with
// early exits, which are slower because neighbouring pixels leave them at different times. The share of an axis in the hashes of a cell is
// worked out once per axis and not once per cell.

/** Needed once in a shader before `cellSearch`. The share of one axis in cgHash( cell ), cgHash( cell + b ) and cgHash( cell + c ), see NOISE_GLSL. */
export const CELL_GLSL = /* glsl */`
vec3 hbCellHash( float cell, vec3 shift ) { return fract( ( cell + shift ) * 0.3183099 + 0.1 ) * 17.0; }
`;

const SHIFT = { x: '17.3, 3.9', y: '5.1, 23.7', z: '9.7, 13.1' };

/**
 * GLSL that visits the cells around `p` and runs `hit` for each, with `jit` (three hashes in [0, 1)), `r` (from `p` to the point) and
 * `dist2` in scope. `reach` counts the axes on which a cell may be on the far side: 0 gives the 8 nearest cells, enough for the nearest
 * point (missed once in 2500 times), and 1 gives 20 cells, enough for the three nearest (missed once in 10000 times).
 */
export function cellSearch({ lo, span, reach, hit }) {
  const each = [0, 1, 2].slice(0, reach ? 3 : 2), out = ['vec3 ip = floor( p ), fp = fract( p ), side = mix( vec3( -1.0 ), vec3( 1.0 ), step( 0.5, fp ) );'];
  for (const c of 'xyz') for (const k of each) out.push(`float o${c}${k} = ${['0.0', `side.${c}`, `-side.${c}`][k]}; vec3 h${c}${k} = hbCellHash( ip.${c} + o${c}${k}, vec3( 0.0, ${SHIFT[c]} ) );`);
  out.push('vec3 jit, r; float dist2;');
  for (const z of each) for (const y of each) for (const x of each) {
    if ([x, y, z].filter((k) => k === 2).length > reach) continue;
    out.push(`jit = fract( hx${x} * hy${y} * hz${z} * ( hx${x} + hy${y} + hz${z} ) ); r = vec3( ox${x}, oy${y}, oz${z} ) + ${lo} + ${span} * jit - fp; dist2 = dot( r, r ); ${hit}`);
  }
  return out.join('\n  ');
}
