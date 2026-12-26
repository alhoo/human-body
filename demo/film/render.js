// Offline-quality film renderer: every frame is the average of many renders in linear light. Each one sees the
// scene from another point of the lens, at another moment of the shutter, with the key light on another point of
// its softbox and the sky light from another direction. Depth of field, motion blur, area shadows, ambient
// occlusion and antialiasing all come out of that average, without screen-space tricks.
import * as THREE from 'three';

const GOLDEN = Math.PI * (3 - Math.sqrt(5));
/** Point `i` of `n` on the unit disc (sunflower). */
export const onDisc = (i, n, turn = 0) => {
  const r = Math.sqrt((i + 0.5) / n), a = i * GOLDEN + turn;
  return [r * Math.cos(a), r * Math.sin(a)];
};
/** A step through `n` points that visits all of them: `want`, or the next number that shares no divisor with `n`. */
export const stride = (want, n) => { const gcd = (a, b) => (b ? gcd(b, a % b) : a); while (gcd(want, n) > 1) want++; return want; };
const VERT = 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4( position.xy, 0.0, 1.0 ); }';

export function createFilmRenderer(canvas, { width = 1920, height = 1080 } = {}) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(1);
  renderer.setSize(width, height, false);
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.localClippingEnabled = true;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  const target = (w, h, type, depthBuffer = false) => new THREE.WebGLRenderTarget(w, h, { type, depthBuffer, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false });
  let W = 0, H = 0, one, sum, b1, b2, c1, c2;
  const dot = new Float32Array(4);
  function size(w, h) {
    if (w === W && h === H) return;
    for (const t of [one, sum, b1, b2, c1, c2]) t?.dispose();
    W = w; H = h;
    renderer.setSize(w, h, false);
    one = target(w, h, THREE.HalfFloatType, true);
    sum = target(w, h, THREE.FloatType);
    b1 = target(w >> 2, h >> 2, THREE.HalfFloatType); b2 = b1.clone();
    c1 = target(w >> 4, h >> 4, THREE.HalfFloatType); c2 = c1.clone();
  }
  size(width, height);

  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2)), flat = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1), page = new THREE.Scene();
  quad.frustumCulled = false; page.add(quad);
  const shader = (fragmentShader, uniforms, extra = {}) => new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader, uniforms, depthTest: false, depthWrite: false, ...extra });
  const pass = (material, to) => { quad.material = material; renderer.setRenderTarget(to); renderer.render(page, flat); };

  const add = shader(`varying vec2 vUv; uniform sampler2D tex; uniform float share;
    void main() { vec3 c = texture2D( tex, vUv ).rgb; c = mix( vec3( 0.0 ), min( c, vec3( 24.0 ) ), vec3( greaterThanEqual( c, vec3( 0.0 ) ) ) ); gl_FragColor = vec4( c * share, 1.0 ); }`,
  { tex: { value: null }, share: { value: 1 } }, { blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendEquation: THREE.AddEquation, transparent: true });
  const bright = shader(`varying vec2 vUv; uniform sampler2D tex; uniform vec2 px;
    void main() { vec3 s = vec3( 0.0 ); for ( int i = -1; i <= 2; i ++ ) for ( int j = -1; j <= 2; j ++ ) s += min( texture2D( tex, vUv + ( vec2( i, j ) - 0.5 ) * px ).rgb, vec3( 9.0 ) );
      s /= 16.0; float l = max( s.r, max( s.g, s.b ) ); gl_FragColor = vec4( s * smoothstep( 0.9, 2.4, l ), 1.0 ); }`, { tex: { value: null }, px: { value: new THREE.Vector2() } });
  const blur = shader(`varying vec2 vUv; uniform sampler2D tex; uniform vec2 step_;
    void main() { vec3 s = vec3( 0.0 ); float w = 0.0; for ( int i = -9; i <= 9; i ++ ) { float g = exp( -0.5 * float( i * i ) / 14.0 ); s += g * texture2D( tex, vUv + float( i ) * step_ ).rgb; w += g; } gl_FragColor = vec4( s / w, 1.0 ); }`,
  { tex: { value: null }, step_: { value: new THREE.Vector2() } });

  // AgX: saturated light goes to white softly, so skin keeps its colour in the highlights
  const develop = shader(`varying vec2 vUv; uniform sampler2D tex, near_, wide; uniform float exposure, bloom, vignette, grain, seed, punch, saturation, fade; uniform vec3 tint; uniform vec2 size;
    vec3 curve( vec3 x ) { vec3 x2 = x * x, x4 = x2 * x2; return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232; }
    vec3 agx( vec3 c ) {
      c = mat3( 0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104 ) * c;
      c = curve( clamp( ( log2( max( c, 1e-10 ) ) + 12.47393 ) / 16.5, 0.0, 1.0 ) );
      c = pow( max( c, 0.0 ), vec3( punch ) ); float l = dot( c, vec3( 0.2126, 0.7152, 0.0722 ) ); c = l + saturation * ( c - l );
      return clamp( mat3( 1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417, -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116 ) * c, 0.0, 1.0 );
    }
    float hash( vec2 p ) { vec3 q = fract( vec3( p.xyx ) * 0.1031 ); q += dot( q, q.yzx + 33.33 ); return fract( ( q.x + q.y ) * q.z ); }
    void main() {
      vec3 c = texture2D( tex, vUv ).rgb; c += bloom * ( 0.65 * texture2D( near_, vUv ).rgb + 0.35 * texture2D( wide, vUv ).rgb );
      vec2 d = ( vUv - 0.5 ) * vec2( size.x / size.y, 1.0 ); c *= 1.0 - vignette * smoothstep( 0.35, 1.15, length( d ) );
      c = agx( c * exposure * tint ); vec2 g = vUv * size + seed * vec2( 71.7, 37.3 );
      float n = hash( floor( g ) ) + hash( floor( g ) + 19.1 ) - 1.0, l = dot( c, vec3( 0.3, 0.59, 0.11 ) );
      gl_FragColor = vec4( ( c + n * grain * ( 0.4 + 0.6 * smoothstep( 0.03, 0.3, l ) ) ) * fade, 1.0 );
    }`, { tex: { value: null }, near_: { value: null }, wide: { value: null }, exposure: { value: 1 }, bloom: { value: 0.16 }, vignette: { value: 0.28 }, grain: { value: 0.012 }, seed: { value: 0 }, punch: { value: 1.18 }, saturation: { value: 1.22 }, fade: { value: 1 }, tint: { value: new THREE.Vector3(1, 1, 1) }, size: { value: new THREE.Vector2() } });

  const eye = new THREE.PerspectiveCamera(), X = new THREE.Vector3(), Y = new THREE.Vector3();
  /**
   * One frame. The actors are posed at `moments` points of the shutter by `pose(k, moments)`, and each pose is seen `each`
   * times. Every one of those pictures has its own moment `shot(u)` of the camera (0..1 of the shutter), with `focus` (m) and
   * `lens` (radius of the aperture in m), so fast pans smear instead of doubling. `light(i, n)` moves the lights.
   */
  function render(scene, { moments = 1, each = 16, pose, shot, light, grade = {}, frame = 0 }) {
    const n = moments * each, lensStep = stride(11, n), lightStep = stride(7, n); // 28 samples in steps of 7 would be only 4 places of the light
    renderer.setRenderTarget(sum); renderer.setClearColor(0x000000, 0); renderer.clear();
    renderer.autoClear = true;
    for (let k = 0; k < moments; k++) {
      pose(k, moments);
      for (let j = 0; j < each; j++) {
        const { camera, focus, lens } = shot((k + (j + 0.5) / each) / moments);
        camera.updateMatrixWorld(true); X.setFromMatrixColumn(camera.matrixWorld, 0); Y.setFromMatrixColumn(camera.matrixWorld, 1);
        const i = k + j * moments; // neighbours in time are far apart on the lens
        const [lx, ly] = onDisc((i * lensStep) % n, n), dx = lx * lens, dy = ly * lens;
        const jx = ((i * 0.7548776662) % 1) - 0.5, jy = ((i * 0.5698402910) % 1) - 0.5;
        eye.copy(camera, false); eye.matrixAutoUpdate = true;
        eye.position.copy(camera.position).addScaledVector(X, dx).addScaledVector(Y, dy); eye.quaternion.copy(camera.quaternion); eye.scale.set(1, 1, 1);
        eye.updateMatrixWorld(true);
        const e = eye.projectionMatrix.copy(camera.projectionMatrix).elements;
        e[8] -= (e[0] * dx) / focus + (2 * jx) / W; e[9] -= (e[5] * dy) / focus + (2 * jy) / H;
        eye.projectionMatrixInverse.copy(eye.projectionMatrix).invert();
        light?.((i * lightStep + 3) % n, n);
        renderer.autoClear = true; renderer.setRenderTarget(one); renderer.render(scene, eye);
        renderer.autoClear = false; add.uniforms.tex.value = one.texture; add.uniforms.share.value = 1 / n; pass(add, sum);
        // a few samples at a time, and wait for them: macOS takes the graphics chip away from work that lasts too long, such as 32 samples of skin close up
        renderer.getContext().flush(); if (i % 4 === 3) renderer.readRenderTargetPixels(sum, 0, 0, 1, 1, dot);
      }
    }
    bright.uniforms.tex.value = sum.texture; bright.uniforms.px.value.set(1 / W, 1 / H); pass(bright, b1);
    const smear = (a, b) => { for (const [from, to, x, y] of [[a, b, 1 / a.width, 0], [b, a, 0, 1 / a.height]]) { blur.uniforms.tex.value = from.texture; blur.uniforms.step_.value.set(x, y); pass(blur, to); } };
    smear(b1, b2);
    blur.uniforms.tex.value = b1.texture; blur.uniforms.step_.value.set(2 / b1.width, 0); pass(blur, c1); smear(c1, c2);
    const u = develop.uniforms; u.tex.value = sum.texture; u.near_.value = b1.texture; u.wide.value = c1.texture; u.size.value.set(W, H); u.seed.value = (frame % 97) + 1;
    const { exposure = 1, bloom = 0.12, vignette = 0.30, grain = 0.011, punch = 1.18, saturation = 1.08, fade = 1, tint = [1, 1, 1] } = grade;
    Object.entries({ exposure, bloom, vignette, grain, punch, saturation, fade }).forEach(([k, v]) => { u[k].value = v; }); u.tint.value.set(...tint);
    pass(develop, null); renderer.autoClear = true;
  }
  return { renderer, render, size, get width() { return W; }, get height() { return H; } };
}
