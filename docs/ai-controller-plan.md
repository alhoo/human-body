# Plan: an autonomous character controller

Status: milestones 0 to 2 built, the rest is a proposal. First written 25 December 2026, revised twice on 26 December 2026: around a movement language and a generic 1-second force, grip and pain-avoidance loop, and then to keep a route planner beside that loop, split milestone 2, budget speed from measurements and try the backflip early.

## Goal

Give every generated person a **simple, generic physical automation** that runs all the time — even when no command is running — and layer a small [movement language](motion-language.md) on top of it:

1. **Always-on physical automation.** At every step the controller looks **one second ahead**, estimates the 3D forces in the feet, hands and any other touching skin, keeps the body in balance, holds a firm load-sensitive grip on whatever it grasps, steers or cushions away from painful collisions, and moves smoothly within human joint speeds and muscle strength.
2. **Declarative intent on top.** A program in the movement language (or live joystick variables) states *what* to achieve — from walking and gripping to yoga, fighting, flips and break dance — as time-indexed wishes on that 1-second horizon. The automation works out *how*: where the feet and hands go, when weight shifts, how hard to push off or squeeze, and how to yield or guard when something gets in the way. Where the way to a position takes several seconds of ordered moves, a slower **route planner** works out the order in the background, and the live loop follows it.

"Approached with determinism" is read here as **with determination**: a firm, sustained move into a fence climbs it, a gentle one stops and rests a hand on it. The controller is also **deterministic**: the same program, world and inputs give the exact same bone rotations on replay.

## Recommendation

Build a **model-based predictive controller first** (a background route planner, and a live loop of 1-second receding-horizon centroidal physics, contact forces, pain cost and whole-body inverse kinematics), then add **learned priors** where motion looks stiff. Do not start with end-to-end reinforcement learning.

| | Model-based 1 s lookahead, then learned priors | Reinforcement learning from the start |
|---|---|---|
| Any of the generated bodies | Reads each body's segment masses, dimensions, joint ranges and tissue strengths directly | Must generalise over 47 genes, which has to be trained |
| Genericity | One 1-second cost loop handles standing, pushes, gripping, dodging and walking; one route planner finds the order of contacts for positions that need several moves | Separate reward shaping or policies per skill family |
| Runtime | Plain JS in the existing engine; the target is < 3 ms/frame, which today's solver does not meet (see Performance) | Needs a full rigid-body simulator and policy inference loop |
| New movement | Write a short program in the movement language | Retrain, or hope the policy generalises |
| Testing | Each physical rule has a measurable gate (mm, N, Pa, °/s) | Behaviour is checked statistically |
| Weak point | Can look mechanical without motion priors; unrecoverable blows hand off to `src/ragdoll.js` | Slow to get working, hard to steer deterministically |

Acrobatics is where pure model-based planning is weakest. Flight follows exact physics, but fast take-offs, landings and floor spins are where a low-dimensional planner can look robotic, and a small learned pose/trajectory prior trained on motion capture may be needed. The language and the underlying force/pain automation stay the same either way: a learned prior only supplies a better reference shape to the same 1-second solver.

## What the repo already has

| Piece | Where | Use in the controller |
|---|---|---|
| Walk, run, curved turns; planted feet slip at most 5 mm | `src/gait.js` | Reference locomotion on flat ground |
| Sole sampling (2 × 2 cm) and knee/ankle compliance | `src/footing.js` | Foot contact patches and leg give |
| Mass and inertia of each body part | `src/bodyMass.js` | Centroidal momentum, balance and flight |
| Joint limits by age and build, hamstring/abduction coupling | `src/limits.js`, `src/vendor/jointLimits.js` | Solver limits, passive joint-stop pain |
| Peak human joint speeds from CMU recordings (`552–1128 °/s`) | `src/humanPace.js` | Smooth angular rate and acceleration bounds |
| DNA-scaled max surviving forces (N) for skin, 21 bones, 16 tendons, 16 muscles | `src/tissueStrength.js` | Upper bound for torque and grip, once a voluntary share is set; injury hand-off; later, pain thresholds |
| Moving 3D colliders, soft-tissue contact compliance, `skin`/`cloth`/`shoe` friction, live ragdoll | `src/ragdoll.js`, `src/impactWounds.js` | Moving hazards, surface grip `μ`, predicted pain, overload fallback |
| Subsurface dermis, fat and cortical-bone depth (`bony`) | `src/damage.js` | Anatomical pain sensitivity (shin/skull vs heel/palm/glutes) |
| Arms kept out of the trunk and thighs | `src/armClearance.js` | Fast self-contact baseline |
| Six recorded salsa and shuffle loops, and a clip player | `model/clips/`, `createMotionClip` in `src/motion.js` | `follow clip` reference trajectories |
| Hand-coded dance stance and routines | `demo/dance/choreography.js` | What programs replace |
| Finger skeleton (15 joints/hand), skin-measured hand shape | `src/rig.js`, `src/handLook.js` | Opposing finger wrap and grip deformation |
| Flesh at bent joints | `src/correctives.js` | Final rendered skin |

## What is missing

- **Momentum, forces and 1-second lookahead.** Since milestone 2 the body carries its joint speeds from tick to tick, but it follows a path that was planned whole before it started: there is a pause, and nothing on the way can change it. It needs momentum and contact forces over a sliding 1-second horizon, and planning has to move off the main thread.
- **3D contact forces in feet, hands and resting skin.** Balance currently projects the balance point onto a 2D floor polygon at `y = 0`. It cannot feel shear, friction cones, slopes, walls, rails, hanging, pulling, or impending slip.
- **Per-joint finger wrapping and force-driven grip.** `setHand` currently takes one scalar `curl` per finger. Each phalanx must close onto arbitrary 3D geometry until opposing contacts lock, then modulate squeeze force against pull and slip.
- **A felt, moving world.** `src/controller/world.js` has static signed-distance solids, not yet felt by the solver. Solids need velocity, friction `μ` and compliance (matching `src/ragdoll.js` colliders) so the 1-second lookahead can anticipate moving hazards, moving supports and grabbable objects.
- **How strong a person is.** `src/tissueStrength.js` holds the forces at which tissue *fails*, not what a person can produce. Used as they are, a character would work right up to tearing a tendon. Refusals and torque limits need a voluntary share of them, set from published strength tables.
- **Pain-aware collision cost.** Nothing yet distinguishes resting a padded palm on a box from banging a bare shin or forehead into its corner.
- **Wider athletic range of motion.** Current limits allow 30° of back extension, 25° of hip extension and 50° of hip spread per side (at most 150° front-to-back and 100° sideways), ruling out splits and deep backbends. A `flexibility` trait on the person must widen these from published athlete ranges, with skin tested at those extremes.
- **Arbitrary rolling contacts.** Rolls, windmills and break dance bear weight smoothly across back, shoulders, forearms and head rather than discrete foot/palm pins.

## Architecture: a live 1-second loop, and a route planner beside it

Two parts, at two speeds:

```
program / live inputs               world (static & moving SDFs, friction μ, compliance)
   |  parse & compile                        |
   v                                         |
ROUTE PLANNER (background, 0.4–5 s) <--------+
  target posture by searching from several starts      |
  order of contacts and postures on the way            |  extrapolate over [t, t + 1.0 s]
   |  route: postures, contacts, rough times           |
   v                                                   v
wishes over [t, t + 1.0 s] ---> LIVE LOOKAHEAD (30 Hz, 7 non-uniform knots, warm-started)
                                  1. 3D contact forces in feet, hands & resting patches
                                  2. Balance & capture-point check -> auto step / reach / brace
                                  3. Grip slip check -> load-proportional squeeze or regrip
                                  4. Clearance, later pain -> steer clear, cushion, or shield head
                                  5. Minimum-jerk / bounded-acceleration trajectory
                                           |
                                           v  target at t + dt
                                WHOLE-BODY STEP (120 Hz) & FINGER WRAP
                                  persistent state (q, dq, c, dc, L, contacts, curls, squeeze)
                                           |
                                           v
                                skeleton -> correctives, hair, cloth
                                  (hands off to createImpactWorld only on unrecoverable trauma)
```

**The live loop is always on.** A movement program never turns balance, grip or avoidance off; it only adds soft or firm wishes (`pose`, `reach`, `walk`, `jump`, `strike`, `ideally`) into the horizon cost. When no program is playing, the same loop keeps the character standing, breathing, holding whatever is in its hands, stepping when shoved, and guarding against anything swung at it.

**The route planner only advises.** It supplies the next postures and contacts; the live loop decides every joint angle and may depart from the route to stay up.

### Why the live loop cannot find the way alone

Milestone 1 showed two things that a local one-second optimiser is unlikely to discover:

- **Order over several seconds.** Sitting down is stand, squat with the arms out, hands behind, seat down, legs open, back leg folded, front leg folded over it. With the arms going straight back a hand passed 5 cm through a calf, and with both legs folding at once the feet passed 5 cm through each other. Each was cured by changing or adding a position on the way, not by a better cost.
- **Search from several starts.** Set out from the standing body, warrior two settled with the front knee at 72° of the 90° asked. Other starts reached 88°.

Milestone 2 added a third:

- **Setting out in time.** With only the present position wanted, a joint that has to be somewhere is thrown there at the last moment, or blocked by the body's own legs. Three ways of steering from tick to tick alone were tried; they jumped or got stuck. Solving all moments of the way together cured it.

So the planner (`perform.js`, `stance.js`, `path.js`) stays: it gives the target posture, the order of contacts and one smooth path through them. It no longer draws the frames; the live body follows the path.

- **In the background.** The search runs in a worker, which `readBody` already allows because it gives plain arrays. Setting a held position right against the drawn skin needs the meshes, so that part stays on the main thread, a few skin updates of about 1.7 ms each.
- **Kept per body.** Postures of the library are searched once after loading and remembered.
- **While it searches,** the live loop holds the body in balance where it is. What needs no route, such as walking, turning, reaching and gripping, starts at once.
- **When the body leaves the route** (a push, a slip, a step it had to take), the loop regains balance first and then asks for a new route from where it is.

### 1. Anticipating the next second (`H = 1.0 s`)

One second is long enough to span a full stride (`~0.55 s`), a crouch-and-jump take-off (`~0.35 s` prep + flight), or spotting a fast obstacle and moving out of its path — yet short enough to update live. Anything longer, such as getting down to the floor, comes from the route.

- **Non-uniform horizon knots.** Sample `[0, 1.0 s]` at `K = 7` offsets: `0.03, 0.08, 0.16, 0.28, 0.45, 0.70, 1.00 s`. Fine spacing near `0 s` gives crisp immediate reflexes and smooth forces; coarser spacing out to `1.0 s` gives foresight without wasted work.
- **Warm-started receding window.** The lookahead runs at 30 Hz, every fourth `1/120 s` tick, and seeds each run with the previous solution shifted forward. About 97% of the window overlaps, so `1–2` damped Gauss–Newton sweeps should be enough; milestone 5 has to show it.
- **Emergent anticipation without special rules:**
  - *Weight transfer before lifting:* if a foot or hand must lift at `+0.35 s`, the force constraint at `+0.35 s` is zero on that limb, so the minimum-jerk centroidal path shifts weight onto the remaining supports *now*.
  - *Countermovement:* if `jump 0.55m` or a heavy `strike` sits at `+0.4 s`, producing the required impulse within leg/hip torque limits automatically lowers the hips and winds the arms back during `[0, 0.4 s]`.
  - *Early avoidance and bracing:* moving world solids and an opponent's limbs are rolled forward (`p(τ) = p + v τ + ½ a τ²`) across all 7 knots, so the body curves around an obstacle at `+0.7 s` instead of jerking at `+0.02 s`.

### 2. Balance from the forces in the feet and hands

Gravity pulls on the total mass `m` at the balance point `c`. The only external forces available to steer linear momentum `m c'` and angular momentum `L` are the 3D contact forces `f_i = f_{n,i} n_i + f_{t,i}` at skin patches currently touching the world — primarily the four corners of each sole (`heel`, `ballIn`, `ballOut`, `tip`) and the palm/finger pads of each hand, plus any seated or leaning body patch:

```
sum_i f_i               = m (c'' - g)
sum_i (p_i - c) x f_i   = L'
```

At every horizon knot, a tiny quadratic solver distributes `(f_{n,i}, f_{t,i})` across active contacts under three physical laws:

1. **Push, never glue-pull:** on an open surface `f_{n,i} >= 0`. Pull against a target is only possible when opposing contacts clamp around it (a grip; see below).
2. **Friction cone:** tangential shear obeys `|f_{t,i}| <= μ_i f_{n,i}`, where `μ_i` comes from the world surface and the patch cover (`shoe ≈ 0.75`, `skin ≈ 0.50`, `cloth ≈ 0.36`, matching `src/ragdoll.js`).
3. **Limb strength budget:** the joint torques `J_i^T f_i` implied by a contact force cannot exceed what the person can produce, scaled by current `effort`. The table gives a force and a lever arm per tissue (`maxForceN × momentArmM`, for example 178–236 Nm at the patellar tendon on the three test bodies), but those are the loads at which it fails. The voluntary share is one number per joint, to be set from published strength tables in milestone 5. Until then torques are shown, and nothing is refused for them.

**Three nested balance behaviours emerge automatically from the force residual:**

- **Continuous ankle, wrist and hip pressure reflex (every tick).** While the required wrench fits comfortably inside the current foot and hand friction cones, balance is held silently by shifting normal pressure between heel, ball and toes, pulling or pushing through gripped handholds, and making small hip/trunk angular-momentum adjustments.
- **Automatic protective step or hand brace (triggered by the 1 s forecast).** Track the 3D **capture point** `ξ = c + c' / sqrt(g / h)` (where the balance point is heading) and the horizon wrench residual. Whenever existing contacts cannot arrest `ξ` within `[0, 1.0 s]` without breaching a friction cone or torque limit, the horizon planner automatically inserts a new contact — with no `step` or `plant` statement needed:
  - **Step:** unload the lightest (or slipping) foot and swing it onto the nearest safe surface patch near `ξ`.
  - **Reach to brace or grab:** if a wall, rail, fence top or floor lies closer along the falling direction than a foot can step, send a free hand to plant on it (or wrap and grip an edge) so hand forces immediately join the stabilizing wrench.
- **Controlled crouch / roll / ragdoll hand-off.** If neither a step nor a hand reach can arrest momentum (for example, tripping at a sprint or being struck by a vehicle collider), the 1-second loop lowers `c` (`hips low`) and tucks vulnerable parts to minimise predicted pain, handing `(x, v, q, w)` seamlessly to `createImpactWorld` (`src/ragdoll.js`) if tissue-breaking forces are reached.

### 3. Firm grip from the forces in the hands and feet

Both hands and feet adapt how they hold a surface from the forces passing through them, rather than playing fixed animations.

#### Hands: opposition wrap and load-proportional squeeze

1. **Per-joint wrap onto geometry.** Fingers close by themselves, joint by joint, outside the whole-body solver, so its 46 unknowns stay 46. When a hand reaches a target (via `grip`, during `climb`, or in a balance reflex), the palm places within reach and the 5 fingers (15 phalanges in `src/rig.js`) close joint-by-joint against the world's signed distance field, with the thumb abducting and pronating into opposition.
2. **Opposing wrench lock.** A contact set forms a true **grip** (able to resist pull as well as push) whenever its contact normals oppose one another (`min_{i,j} (n_i · n_j) < -0.25`) — thumb against fingers around a bar or handle, fingers hooked over a ledge against palm/forearm or body weight, or two hands pressing opposite faces of a box.
3. **Reflexive squeeze from sensed load.** Let `F_load` be the external pull and tangential shear force demanded of the hand across the 1-second horizon, and let `σ = |f_t| / (μ f_n + ε)` be the local slip ratio. The automation commands an internal opposing squeeze force:
   ```
   f_squeeze = f_idle + (k_safety / μ) * |F_load|     (with k_safety ≈ 1.35)
   ```
   clamped by the voluntary share of the person's forearm flexor and wrist tendon limits (`left_forearm_muscles`, `left_wrist_tendons` in `src/tissueStrength.js`).
   - **At light load**, `f_squeeze` stays near `f_idle` (a relaxed, natural hold).
   - **Under heavy pull, swing or hang**, `f_squeeze` rises automatically: fingers press slightly deeper into soft-tissue compliance, wrist and elbow co-contraction stiffens, and friction capacity `μ sum f_n` grows to hold fast without slipping.
   - **Anticipating grip loss:** if the 1-second forecast sees `f_squeeze` hitting the person's forearm strength ceiling (or `σ -> 1` on a slick surface), the character anticipates the slip — recruiting the second hand, shifting more weight onto the feet, regripping higher, or letting go cleanly before a tendon is overloaded.

#### Feet: ground-reaction compliance and slip margin

- Each planted foot monitors normal force distribution across `heel`, `ballIn`, `ballOut`, `tip` and its slip ratio `σ = |f_t| / (μ f_n)`.
- When `σ` climbs (sprinting around a turn, pushing a heavy box, standing on a slope), the foot automation flattens the sole to engage all four patches, presses the toes (`toe` DOF), lowers the hips to improve the push angle and normal load, and routes propulsive shear preferentially through whichever foot currently carries the larger friction margin `μ f_n - |f_t|`.
- If a foot starts to skid (`σ >= 0.95`), weight shifts immediately to the firmer foot or a handhold while the skidding foot micro-steps to regain purchase.

### 4. Avoiding painful collisions (and cushioning unavoidable ones)

**Built in two stages.** Until things move in the world (milestone 8) the loop only keeps a clearance distance: 2–3 cm from solids for shins, knees, elbows and head, none for soles, palms and seat. The pain model below then replaces that distance.

**Its thresholds are assumptions.** The fractions `α_region` below have no source yet. They need published pressure-pain values, or tuning by eye and saying so, before a test relies on them.

The controller should never need handwritten tags saying *"shins hate coffee tables"*, *"land with bent knees"*, or *"protect your face"*. All three are one physical quantity: **predicted tissue pain** over the next second, computed directly from the anatomy and strength tables the repo already has (`src/tissueStrength.js`, `src/damage.js`, `src/impactWounds.js`).

For every body patch `p` approaching a world solid, the floor, or another person/limb within `[0, 1.0 s]`:

1. **Predict peak contact force and friction work.** From closing speed `v_n = max(0, -v_rel · n)`, tangential sliding speed `v_t`, effective segment mass `m_eff` along `n`, and combined soft-tissue + surface compliance `k_eff` (from `dermisM + fatM + muscle + cover` in `measureBody`), estimate peak impact force and scrape power:
   ```
   F_pred  = f_sustained + v_n * sqrt(k_eff * m_eff)
   W_scrape = |f_t| * v_t / area
   ```
2. **Score against anatomical pain thresholds.** Divide `F_pred` by a pain onset threshold `F_pain(p) = α_region * maxSkinForceN(p)` (and underlying `maxBoneForceN`), where `α_region` (~`0.06–0.18`, well below injury or bruising) reflects nociceptor sensitivity and shallow cortical bone (`bony` from `querySubsurfaceAt`):
   - **High sensitivity (`α` small, `bony` high, stiff `k_eff`):** head, face, nose, jaw, neck, shins, kneecaps, elbows, knuckles, clavicles. Even modest `v_n` spikes `F_pred / F_pain` sharply.
   - **Low sensitivity / built to bear load (`α` larger, thick fat/pad or `shoe`):** shod or calloused soles, heel pads, palms, padded glutes, outer forearms.
   - Add **joint and tendon discomfort** as any DOF approaches its passive stop (`personLimits`) or as muscle/tendon tension exceeds `~70%` of `maxForceN` (scaled up when `effort` is high).

**Four lifelike behaviours should fall out of minimising integrated pain over `[0, 1.0 s]`:**

- **Gentle, purposeful contacts cost zero pain.** Setting a foot, palm, knee or seat down at low closing speed (`v_n -> 0`) keeps `F_pred << F_pain`, so normal standing, sitting, grasping and climbing are never fought by the pain term.
- **Smooth early clearance (`0.3–1.0 s` ahead).** Walking past a low box or stepping over a rail, a straight swing path that would clip the bare shin at `+0.5 s` produces a high predicted pain spike; the 1-second trajectory smoothly lifts the foot higher or steers around it well beforehand.
- **Soft landings and compliant catches (`0.0–0.3 s` ahead).** Dropping from a jump, landing stiff-legged (`m_eff` large, stopping distance tiny) predicts painful heel, tibial and lumbar load. Extending toes/ankles early and flexing ankles, knees and hips through touchdown spreads the impulse over `0.15–0.25 s`, cutting peak force automatically.
- **Active shielding when impact is unavoidable.** If a fast moving object or an opponent's punch within `1.0 s` cannot be dodged completely by stepping or ducking, interposing the outer forearm or palm (lower sensitivity, compliant elbow/shoulder give) in front of the face, skull or ribs has a far lower pain cost than taking the blow on the head — so natural flinching and guarding emerge without bespoke combat scripts.

### 5. Smooth motion at human speed

Milestone 1 moved joints up to `40 cm` in a single `30 fps` frame because each frame solved a fresh static IK problem without velocity memory. Smoothness is enforced at three levels. The body state and the speed limits are built (milestone 2), on a path that changes joint speeds as little as it can; the jerk cost over the horizon and the force ramps come with the lookahead in milestone 5:

1. **Second-order body state `(q, dq)`.** Bone angles never teleport; the solver outputs bounded joint accelerations `ddq` integrated at `120 Hz`.
2. **Minimum-jerk horizon & `HUMAN_PEAK` speed bounds.** Across the 1-second window, joint acceleration and jerk (`||ddq||²`, `||dddq||²`) are penalised, and angular rates are hard-capped by `HUMAN_PEAK` (`src/humanPace.js`) and later by joint torque. Manner words in the movement language (`smooth`, `soft`, `sharp`, `heavy`) simply tune the ratio between tracking weight, jerk penalty and pain tolerance.
3. **Continuous contact-force ramping.** When a foot or hand touches down or prepares to lift, its maximum allowed normal force `f_n,max(t)` ramps smoothly over `~60–100 ms` rather than switching binary pins on and off. No limb ever yanks the torso at touchdown or release.

---

## Domain mechanics on top of the generic loop

### One rule for balance and flight

Standing, walking, pushing, jumping and flipping are all cases of the same centroidal force equation above. When nothing touches (`f_i = 0`), the balance point follows a gravity parabola and total angular momentum `L` stays constant, so pulling into a tuck (`I` drops) speeds rotation up by itself while the 1-second horizon prepares the limbs to spot and cushion the landing.

### What this body's mass says about flips

Measured with `weighBody` on a 25-year-old man, 1.78 m and 73 kg, each part moved rigidly with its bone. The last column is for a jump that raises the balance point 0.5 m (0.64 s in the air), with the whole turn in the air.

| Shape | Inertia about the hip-to-hip axis, kg·m² | Angular momentum for one turn, kg·m²/s |
|---|---|---|
| Tuck | 4.0 | 39 |
| Pike | 5.1 | 50 |
| Standing, arms down | 11.1 | 109 |
| Straight, arms overhead | 14.2 | 140 |

With the same angular momentum a tucked body turns about 3.5 times faster than a straight one. Whether a particular generated person can produce both the vertical take-off impulse and that angular momentum within a `~0.3 s` push-off depends on the voluntary share of their leg, hip, Achilles and patellar limits. The rough trial in milestone 3 reports the torque a flip would need and refuses nothing.

### Walking into things

Behind `walk $move effort $effort`. Heights are measured on each body; no world shape carries a `"fence"` or `"stairs"` label — only signed distance, normal, velocity and friction `μ`. `effort` (`0..1`) scales how much muscle force, grip squeeze and tolerable effort discomfort the 1-second planner may spend to keep moving forward:

| Geometry ahead | Low `effort` | High `effort` |
|---|---|---|
| Up to about shin height | Lift foot clear (pain-free clearance) and step on or over | Same, faster |
| Thin obstacle below hip/crotch | Slow smoothly to a stop, or step over carefully | Shift weight and step over |
| Up to about shoulder height, top graspable | Slow early, plant palms lightly on face to stop | Grip top edge, haul weight onto hands, vault/climb leg-by-leg |
| Taller, movable, or too high for this body's strength | Stop cleanly before collision, rest hands on surface | Plant feet back for shear margin `μ f_n`, lean in, brace and push |

A climb is a route like any other: from the measured top edge, depth and height the planner proposes hand and foot places, and the live loop carries them out and checks the forces. Until the balance point crosses the top, lowering `effort` or reversing `$move` backs cleanly down.

### Grasping

Behind `grip`, and reused automatically whenever a balance or climbing reflex grabs an edge. For any shape `world` measures signed distance to: open the hand during the approach window `[0, 0.3 s]` to clear the shape without finger-tip collision pain, place the palm where the arm has comfortable leverage, close each finger phalanx until skin touches, oppose the thumb, and hand control to the load-proportional `f_squeeze` reflex.

## Recorded motion and learning

Physics, pain avoidance and minimum-jerk smoothness prevent robotic snaps and unnatural impacts, while recorded human motion gives stylistic warmth — above all in dance and fighting. Three sources, in order:

1. **The six clips in the repo** (salsa and shuffle), tracked as soft reference trajectories inside the 1-second force/balance loop so feet never slide and pushes are still answered.
2. **More recordings.** Copies of the CMU database list backflips, cartwheels and breakdance ([KIT mirror](https://motion-database.humanoids.kit.edu/list/motions/?page=148)) and boxing ([index of an FBX conversion](https://huggingface.co/datasets/gbionics/cmu-fbx/blob/main/metadata.csv)). They need fetching, retargeting to these bodies, and licence verification before shipping any derived data.
3. **A small pose/naturalness prior trained offline with MLX** (shipped as compact weights + WASM, like `src/correctives.js`). It replaces the flat neutral-pose rest regulariser (`WEIGHT.rest`) with a learned human coordination prior so underspecified in-between poses look human without overriding contact forces, balance or pain avoidance.

## Who drives the controller

- **Nothing at all (autonomous idle):** stands in balance, holds objects placed in its hands, steps or braces when pushed, dodges or shields against incoming colliders.
- **Live player / game inputs:** updates `$move`, `$look`, `$effort`, `$left`, `$right` every frame into the 1-second horizon, with no wait. A new position that needs a route starts when the route is ready; the body stays balanced meanwhile.
- **A person or a language model writing `.move` programs:** *"do a backflip and land ready to fight"* becomes `backflip(); go guard`. Static and 1-second dry-run checking returns line-numbered physical refusal reasons (*"line 3: backflip needs 3.8 kN patellar tendon load, this 78-year-old body peaks at 2.6 kN"*), letting an offline LLM self-correct without ever driving joints at run time.

## Determinism

Fixed `120 Hz` internal tick (`STEP = 1 / 120`), warm-start state explicitly stored in the controller instance (never in global caches or wall-clock timers), and seeded tie-breaking. Replaying the same program, world collider trajectories and frame `dt` log reproduces identical bone rotations and contact forces on the same JavaScript engine.

A background worker finishes at a different moment each time, which would break this. So the tick at which a route is taken up is written into the replay log like any other input, and a replay takes the route up at that same tick, waiting for it if need be. The route itself depends only on the body, the program and the state it was asked from.

## Performance

Single runs in Node on this Mac, with other load not controlled. Solver and planning rows are CPU time on one body:

| Step | Time |
|---|---|
| Gait pose, per frame | 0.1 ms |
| Correctives without contact (`rounds: 0`) | 1.65 ms |
| Correctives at the default 16 rounds | 230–290 ms |
| Solving a gait for one new speed | 190–320 ms |
| One solver step in a held position | 0.46–1.23 ms |
| The same with a sixth of the skin samples | 0.35–0.58 ms |
| Milestone 1, one frame between positions | 20–47 ms |
| Milestone 1, planning the way to one position, without the skin correction | 0.4–5.3 s |

Live control runs `bendCharacter` with `rounds: 0`, reserving 16 rounds for offline film renders. The target for the controller is **under 3.0 ms per rendered frame** at 60 fps, which is two ticks:

| Part | How often | Budget per frame |
|---|---|---|
| Whole-body step, 46 unknowns, 2 solver steps of 0.3 ms per tick | 120 Hz | 1.2 ms |
| Contact forces and squeeze | 120 Hz | 0.4 ms |
| Distances to the world | 120 Hz | 0.2 ms |
| Lookahead, 7 knots | 30 Hz | 1.2 ms in the frames where it runs |
| **Total** | | **3.0 ms with a lookahead, 1.8 ms without** |

A solver step has to become 1.5 to 4 times faster for this. Fewer skin samples alone do not reach it, so milestone 4 also covers the solver's own code. If plain JavaScript falls short, the order of retreat is: one solver step per tick, then the whole-body step at 60 Hz, then WebAssembly, which the repo already uses for correctives and hair.

## Built so far (milestones 0 and 1)

`src/movement/` (parser, timeline, range check) and `src/controller/`:

| File | What it does |
|---|---|
| `read.js`, `measure.js` | Reads an actor as plain arrays and measures limb thickness profiles, floor contact patches, self-anchors and segment weights |
| `skeleton.js`, `solve.js` | 46 numbers for 22 bones; damped least squares with exact Jacobians over contacts, balance polygon, stated angles, coupled hip/knee ranges and limb-in-limb separation |
| `stance.js` | Translates movement-language statements into solver terms |
| `perform.js` | Milestone 1 planner: searches each posture from several starts, chains intermediate stances one limb at a time, leads CoM via `c - (h/g) c'' = p`, and solves each frame between adjacent stances |
| `index.js`, `world.js` | Fixed `120 Hz` stepper, deterministic replay, and a signed-distance world of a floor and simple solids (not yet felt by the solver) |

`demo/controller.html` runs it. All examples in [motion-language.md](motion-language.md) parse, and replay gives identical rotations (`test/controller-replay.test.mjs`, `test/controller-world.test.mjs`).

Milestone 1 is verified by `test/controller-poses.test.mjs`: sitting down and three yoga positions (warrior two, downward dog, tree) on three unlike barefoot bodies, measured on the drawn `bendCharacter` skin. All three pass at the held poses (contacts within 5 mm, floor penetration ≤ 5 mm, balance point over support, limb overlap ≤ 5 mm). Two allowances: seated, the test lets the balance point be 3 cm outside the floor skin, though all three bodies were inside it; and overlap is measured on the solver's simplified limb shapes, which leave out the flesh next to a joint.

**What is still rough** is the way between held positions, measured on one body with the solver's skin:

| Between positions (milestone 1 baseline) | Yoga flow | Sitting down and up | Likely cause | Dealt with in |
|---|---|---|---|---|
| Furthest a joint moves in one 30 fps frame | 40 cm | 35 cm | No memory of speed from frame to frame | 2 |
| Limbs into each other, worst | 29 mm | 7 mm | Frames solved separately; some routes lack a position on the way | 2 |
| Planted hand or foot off the floor or through it, worst | 26 mm | 25 mm | Contacts fade by hand-set weights, not by force | 2, then 5 |
| Centre of pressure > 10 cm outside support | 6% of frames | 6% of frames | The body lags behind the planned balance point, worst when stepping out of a deep lunge; no contact forces | 5 |
| Pause before motion starts, CPU time | about 5 s | over 5 s | Planned on the main thread, before the first frame | 4 |

The pause leaves out the correction against the drawn skin. On a heavily loaded machine planning has taken one to two minutes by the clock.

## Milestones

Each ends with something interactive in `demo/controller.html`, visual telemetry for forces/grip/pain/horizon, and deterministic gates in `test/`.

| # | Deliverable | Done when |
|---|---|---|
| 0 | Parser, timeline, checker shell, world, demo page *(built)* | Every example in `motion-language.md` parses; replay gives identical rotations |
| 1 | Poses and transitions: `pose`, `go`, `hold` *(built)* | Sitting down and 3 yoga poses on 3 bodies: held contacts ≤ 5 mm, in balance, limb overlap ≤ 5 mm |
| 2 | **Smooth motion.** The body keeps its joint speeds from tick to tick, within speed and acceleration limits, following milestone 1's routes *(built)* | Yoga flow and sitting down and up, on 3 bodies: furthest joint step at 30 fps < 8 cm (from 40), joint speeds within `HUMAN_PEAK`, planted contacts ≤ 10 mm (from 26), limb overlap ≤ 10 mm (from 29) |
| 3 | **Backflip trial, rough.** Take-off, tuck, opening and landing on the smooth state; no force limits yet | Angular momentum constant within 1% in the air; feet land within 10 cm; torque needed is reported. Then a decision, from watching it, on whether flips stay model-based or need a trained model |
| 4 | **Solver speed and background planning** | One solver step ≤ 0.3 ms of CPU in every held position; a frame between positions ≤ 3 ms (from 20–47); no main-thread pause over 10 ms when a program starts; a replay is identical although routes arrive at different times |
| 5 | **Contact forces, balance and automatic stepping.** The 1-second lookahead, friction cones, voluntary strength; steps and hand braces without being asked | Forces inside the friction cones on ≥ 99% of frames and planted contacts ≤ 6 mm in milestone 1's flows; recovers from pushes from 8 directions and a slick patch by ankle, step or hand on a nearby wall; whole frame ≤ 3 ms |
| 6 | **Firm grip** | Per-joint finger wrap on varied 3D shapes (thumb and 2+ fingers ≤ 3 mm); squeeze grows smoothly with pull and holds, regrips or lets go before it slips |
| 7 | **Walking, stepping over, pushing and climbing** | `walk` and `effort` over an unlabelled course (curbs, benches, rails, fences, heavy boxes) on 3 bodies: slip ≤ 5 mm, and each obstacle is crossed or pushed cleanly, or stopped at without contact on shins, knees or head |
| 8 | **Moving world, jumps, landings and pain** | Moving solids seen 1 s ahead and avoided; landings bend the legs by themselves and stay under pain onset; fast blows that cannot be avoided are met with forearm or palm; clean hand-off to `createImpactWorld`. Pain thresholds have a source or are marked as tuned |
| 9 | **Beats, dance and `follow clip`** | `together`, `alternating` and `follow clip` inside the live loop: steps land within 20 ms of the beat, planted feet slip ≤ 5 mm, all joints within `HUMAN_PEAK` |
| 10 | **Strikes, blocks and two-person sparring** | Two controllers feel each other as moving bodies; strikes arrive on time and in balance; no body passes through the other; a 1-minute spar replays identically |
| 11 | **Floor acrobatics, break dance and finished flips** | Weight on back, shoulders, forearms and head: forward roll, cartwheel, handspring, six-step, windmill; flips land within 3 cm of plan; 3 bodies. A `flexibility` trait allows splits and deep backbends, with the skin checked there |
| 12 | **Learned naturalness prior** (MLX → weights + WASM) | Trained offline on retargeted clips and added as a soft pose prior: side-by-side clips look better by eye, and no earlier gate gets worse. Comes earlier for flips if milestone 3 says so |

**A gate for every milestone from 2 on:** `test/controller-poses.test.mjs` still passes on all three bodies, and a replay still gives identical rotations.

Why this order:

- **Smooth motion first,** because it cures what is most visible and needs neither forces nor lookahead.
- **The backflip early,** because it is the cheapest way to learn whether a trained model is needed, and that could change much of what follows.
- **Speed before forces,** because the lookahead adds cost to a solver that is already too slow.
- **Pain after walking,** because a clearance distance is enough while nothing in the world moves.

## Planned file layout

```
src/movement/    parse.js  timeline.js  check.js  library/*.move
src/controller/  index.js     fixed-step runner, replay, live inputs, ragdoll hand-off
                 world.js     static & moving SDF solids, friction μ, compliance, 1 s extrapolation
                 read.js      actor rig, skin & shoe reader (built)
                 measure.js   limb profiles, contact patches, subsurface pain sensitivity
                 skeleton.js  46 body DOFs, exact rates (built)
                 forces.js    3D foot/hand/patch contact wrench solver, friction cones, capture point
                 grasp.js     per-joint finger SDF wrap, opposition detection, load-reflexive squeeze
                 pain.js      clearance distances, later 1 s predicted impact, scrape & joint-stop pain cost
                 perform.js   posture search and order of contacts (built; moves to a worker in milestone 4)
                 path.js      one smooth path through a route, all moments solved together (built)
                 motion.js    joint speeds and accelerations from tick to tick, following a path (built)
                 horizon.js   warm-started 7-knot 1-second lookahead (steps, braces, smoothness)
                 solve.js     damped-least-squares whole-body step (built; faster in milestone 4)
                 stance.js    translates movement-language wishes into horizon cost terms (built, adapted)
demo/controller.html, demo/controllerPage.js   (+ live force arrows, grip load, pain heat & 1 s ghost path)
test/movement-*.test.mjs, test/controller-*.test.mjs
```

Changes to existing files: per-joint phalanx rotations in `src/rig.js` (`setHand` accepting per-joint angles alongside `curl`), `flexibility` scaling in `src/limits.js`, an export entry in `package.json`, and a README section.

## Risks

| Risk | Response |
|---|---|
| The controller does not fit in 3 ms/frame | Only the balance point, forces, clearances and hand and foot paths are solved on the 7 knots; the 46 unknowns only for the next tick; fingers outside the solver. Milestone 4 measures it before the lookahead is built, with a set order of retreat (see Performance) |
| The live loop and the route disagree, and the body dithers between them | The route only sets wishes; after a departure the loop regains balance, then one new route is asked for from there |
| Speed limits make the body late or pull planted hands and feet off their places | Keeping planted hands and feet in place matters more than being on time, so the body arrives late, as in milestone 1. Contact error is a gate in milestone 2 |
| Characters use strength that would tear a tendon, or refuse what people can do | Voluntary share from published tables; until then torques are shown, not enforced |
| Pain avoidance (milestone 8) makes the character timid around intentional contacts (chairs, fences, sparring) | Purposeful contacts have low closing speed `v_n` on padded patches (`palm`, `sole`, `seat`) so `F_pred << F_pain`; `effort` scales tolerable discomfort when pushing, climbing or striking |
| Discrete contact switches (deciding *when* to step or grab) create local minima in gradient descent | Evaluate a small deterministic set of candidate contact placements (keep, step to capture point `ξ`, reach nearest surface within arm span) on the 1 s centroidal model and pick the lowest total force + pain cost |
| Flips and spins still look mechanical under pure model-based physics | The trial in milestone 3 decides early which aerial moves need a learned prior |
| Skin folds badly in deep athletic poses | Test widened `flexibility` poses against `bendCharacter`; add corrective training poses where needed |
| Language creeps in complexity | Add no language keywords for reflexes — balance, grip squeeze, pain avoidance, cushioning and protective stepping are 100% automatic underneath existing words |

## Assumptions to check

- The automation is always active: an idle actor with no program still balances, grips, avoids painful hits and recovers from pushes.
- A text language (plus live `$` input variables) remains the top-level interface so people, games and language models share one deterministic format.
- Everything runs live in the browser within `< 3 ms/frame` for one controlled hero character. This is a target, not yet a measurement. Background characters may look ahead less often.
- A short wait before a new floor position is acceptable the first time a body is asked for it, as long as the body keeps its balance meanwhile.
- Unrecoverable high-energy impacts hand state off to `createImpactWorld` (`src/ragdoll.js`) rather than faking rigid-body crashes inside the kinematic solver.
