// The film: a large play button, jumps to an act, and a page that takes the colour of the act that is playing.
const film = document.querySelector('video'), play = document.querySelector('.play'), acts = [...document.querySelectorAll('.strip button')];

const start = () => film.play().catch(() => {}); // refused or no file to play: the controls stay
const show = () => {
  const now = acts.findLast((b) => film.currentTime >= Number(b.dataset.at) - 0.05) ?? acts[0];
  if (now.hasAttribute('aria-current')) return;
  for (const b of acts) b.toggleAttribute('aria-current', b === now);
  document.body.dataset.act = now.parentElement.dataset.act;
};

// A browser can accept a file and then fail to decode it. It does not try the next one by itself, so do that here.
film.addEventListener('error', () => {
  const failed = [...film.querySelectorAll('source')].find((s) => s.src === film.currentSrc), at = film.currentTime;
  if (!film.error || !failed) return;
  failed.remove(); film.load();
  if (at) film.currentTime = at;
  start();
});

film.controls = false; play.hidden = false;
play.addEventListener('click', () => { start(); film.focus(); });
film.addEventListener('play', () => { play.hidden = true; film.controls = true; show(); });
film.addEventListener('timeupdate', () => { if (play.hidden) show(); });
for (const b of document.querySelectorAll('[data-at]')) b.addEventListener('click', () => { film.currentTime = Number(b.dataset.at); start(); });
