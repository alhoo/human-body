# The film "Forty-Seven Genes"

73 seconds at 60 frames per second, seven acts, cut to the words of the song in `site/media/soundtrack.mp3`. Everything in the picture comes from the engine; `demo/showcase.html` plays it live.

| File | What it does |
| --- | --- |
| `lyrics.js` | when each word is sung, and the mouth that sings it |
| `render.js` | the film renderer: each frame is the average of 24–32 renders (lens, shutter, softbox, sky) |
| `between.js` | motion blur for the dance in act 6, which is solved only at the start and end of the shutter |
| `set.js` | paper, light and props |
| `cast.js` | a performer: pose, reach, look, face, lip sync |
| `titles.js` | the names of the features and other lettering |
| `acts/*.js` | one act each: its cast, its `shots` and its titles |

The fall in act 2 is [`demo/ragdoll.js`](../ragdoll.js): it starts from the running pose, and a ramp holds her toe. `lift` decides which part of the face lands first. Her wounds are not placed by hand: [`demo/impactWounds.js`](../impactWounds.js) puts them where the floor squeezed or dragged her skin, so they move when the fall changes.

## Make it again

```bash
node tools/film-sound.mjs          # song and sound effects -> out/film/mix.wav
node tools/record-showcase.mjs --film out/film/showcase-master.mp4   # all shots that are missing in out/film/shots, then the film (54 MB)
node tools/film-captions.mjs       # site/media/showcase.en.vtt
```

The site plays lighter copies. A browser takes the first one it can play: AV1, HEVC (Safari on computers and phones without AV1) or H.264 (everything else, at 720p):

```bash
in=out/film/showcase-master.mp4; common="-g 300 -color_primaries bt709 -color_trc bt709 -colorspace bt709 -c:a aac -b:a 128k -movflags +faststart"
ffmpeg -i $in -c:v libsvtav1 -preset 5 -crf 45 -pix_fmt yuv420p10le $common site/media/showcase-av1.mp4
ffmpeg -i $in -c:v libx265 -preset medium -crf 28 -tag:v hvc1 -pix_fmt yuv420p $common site/media/showcase-hevc.mp4
ffmpeg -i $in -vf scale=1280:-2:flags=lanczos -c:v libx264 -preset slow -crf 26.5 -profile:v high -pix_fmt yuv420p $common site/media/showcase.mp4
```

In a shot with `moments` above 1 every sample of a frame has its own moment of the shutter: the bones move on, while flesh and face are worked out once a frame. Shot names must be unique.

Needs Chrome and ffmpeg. A 1080p frame takes about two seconds and the film has 4380 of them, so it takes a few hours (`--workers 2` helps; `--fps 30` halves it, but then for every shot). The dance in act 6 needs `demo/dance/out` ([demo/dance](../dance/README.md)).

To change one shot, look at stills first, then shoot it anew and join the film:

```bash
node tools/record-showcase.mjs --at 33.9,34.2 --size 1280x720 --quality 0.6   # out/film/stills
node tools/record-showcase.mjs --twitches --shots mole --size 320x180            # bones that jump from one frame to the next; draws nothing
node tools/record-showcase.mjs --shots mole
node tools/record-showcase.mjs --assemble --film out/film/showcase-master.mp4   # then make the lighter copies again
```

Nothing may snap. Whatever a pose does on the beat goes through `pulse`, which swells into the beat instead of jumping on it; poses, fingers and looks are blended by a weight (`p.reach`, `p.hand` and `p.look` all take one). `--twitches` finds what slipped through. Fast natural movement, such as a running foot or a punch, is listed too: look for jumps that come back at even distances, or that no movement explains.

Simulated hair is walked from frame to frame in even steps of about 1/90 s (`evenly` in `cast.js`), and goes along with the head while the shutter is open. Before a shot it first settles on a head that keeps still (`rested`). The film was rendered before `createHairMotion` learned to damp short and uneven steps like normal ones (`loss`); `maxSubsteps: 1` in the finale kept long hair from bursting apart then, and is no longer needed. Stills do not show any of this: check hair in a shot recorded with `--quality 1`, at a small `--size` if need be.
