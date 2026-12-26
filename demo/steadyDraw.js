// Draws a scene without ever waiting for the graphics driver to compile its shaders. All tabs of a browser share one graphics
// process, and DirectX can take very long over the skin: a page that waits for it there can freeze the whole browser.
import * as THREE from 'three';

/** `draw()` draws the scene and returns true, or returns false while shaders that it needs are being compiled in the background. */
export function steadyDraw(renderer, scene, camera, status = null) {
  // three replaces the soft type with this one at the first shadow, which would make every shader prepared before it the wrong one.
  if (renderer.shadowMap.type === THREE.PCFSoftShadowMap) renderer.shadowMap.type = THREE.PCFShadowMap;
  const ready = new WeakMap(); // material -> its state when its shader was ready
  // three draws see-through double-sided materials in two passes and raises their version each time, so theirs says nothing.
  const stateOf = (m) => (m.transparent && m.side === THREE.DoubleSide && !m.forceSinglePass ? 'two passes' : m.version);
  let waiting = false;
  const visible = (f) => scene.traverseVisible((o) => { if (o.material) f(o); });
  const materials = () => { const all = new Set(); visible((o) => { for (const m of [o.material].flat()) all.add(m); }); return all; };
  // Hidden parts are left out, for three's own compile takes them along.
  const shown = { traverse: visible, traverseVisible() {} };

  return function draw() {
    if (waiting) return false;
    const fresh = [...materials()].filter((m) => ready.get(m) !== stateOf(m)).map((m) => [m, stateOf(m)]);
    if (!fresh.length) { renderer.render(scene, camera); return true; }
    waiting = true;
    const text = 'Preparing the graphics… The first visit can take a while.';
    const notice = setTimeout(() => { if (status && !status.textContent) status.textContent = text; }, 300);
    renderer.compileAsync(shown, camera, scene).catch((e) => console.error(e)).then(() => {
      clearTimeout(notice); if (status?.textContent === text) status.textContent = '';
      for (const [m, state] of fresh) ready.set(m, state);
      waiting = false;
    });
    return false;
  };
}
