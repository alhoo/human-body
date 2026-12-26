# The movement language

Status: draft, 26 December 2026. The parser, timeline and joint-range check exist (`src/movement/`); the controller so far moves smoothly into positions and holds them. How it is to run is in [ai-controller-plan.md](ai-controller-plan.md).

One language describes what the body does, from sitting down to a backflip. A program says **what** to achieve. The controller works out **how**: joint angles, balance, push-off, finger closing.

The text parses into a plain JSON timeline, which is what the controller runs and the tests compare. A person, a game or a language model can write it.

## Five ideas

| Idea | Says | Words |
|---|---|---|
| Support | what carries the weight | `on`, `plant`, `lift`, `step` |
| Shape | how the body is arranged | `hips low`, `knees bent 90`, `shape tuck` |
| Rotation | how the whole body turns | `flip`, `wheel`, `twist`, `spin` |
| Time | when and how long | `over`, `hold`, `at`, seconds or beats |
| Manner | how it is done | `sharp`, `smooth`, `soft`, `heavy`, `effort` |

The rotations are head over heels (`flip`), sideways like a cartwheel (`wheel`), about the body's own long axis (`twist`), and about the vertical while touching the floor (`spin`).

Rotation and support together give the acrobatics one rule:

- inside `jump`, nothing is touched: `flip back 1` is a backflip;
- `through` names what touches the floor, in order: `flip front 1 through hands, shoulders, seat, feet` is a forward roll, and `wheel left 1 through l_hand, r_hand, r_foot, l_foot` a cartwheel.

## Statements

| Statement | Meaning |
|---|---|
| `pose`, `shape`, `move`, `routine` | name a position, a body shape, an action, a piece |
| `go <pose>` | get there, finding the transitions; `stand` is built in |
| `on <parts>` | these carry the weight |
| `plant <part>`, `lift <part>`, `step <foot> <where>` | change what touches |
| `<part> <words>`, `shape <name>` | arrange the body |
| `reach <part> to <target>`, `grip`, `release` | hands and feet to things |
| `strike <part> at <target> with <parts>`, `block <height>` | fighting |
| `jump <height> <rotation> { }`, `land <parts>` | leave the ground and return |
| `flip`, `wheel`, `twist`, `spin`, with `through <parts>` | turn the body |
| `walk`, `run`, `push`, `climb`, `keep <distance> from`, `look` | get around |
| `hold`, `together { }`, `repeat N { }`, `repeat N alternating { }`, `mirror { }` | order and time |
| `when <event> { }`, `try { } else { }` | react, fall back |
| `follow clip <name>` | take the motion from a recording |
| `name()` | run a move |

Lines run one after another; `;` also separates them. `#` starts a comment. A modifier after a closing brace, as in `together { } over 1 beat`, applies to the whole block.

**Parts:** `head`, `chin`, `chest`, `spine`, `back`, `hips`, `seat`, `shoulders`, `arms`, `elbows`, `hands`, `fists`, `legs`, `knees`, `shins`, `feet`. One side of a pair is singular: `l_hand`, `r_knee`, and `lead_foot` or `rear_fist` in a stance.

**Targets:** a point (`$p`), a place on an object (`$fence.top`), on oneself (`l_knee`), or on someone else (`$opponent.head`).

**`ideally`** marks a wish that gives way first. Contacts come before balance, balance before joint ranges, and those before looks.

## Examples

### Sit down on the floor

```move
pose cross_legged {
  on seat
  legs crossed
  spine straight ideally
  hands to knees
}

routine sit_down {
  go cross_legged over 2.5s smooth       # the controller picks the way down
}

move sit_down_by_hand {                  # or spell the way out
  step r_foot back 0.3m
  hips low over 1s smooth
  plant r_hand behind right
  plant seat beside r_hand soft
  lift r_hand
  go cross_legged
}
```

### Yoga

```move
pose warrior_two(side = left) {
  on feet
  feet apart 1.2m
  $side.foot turned out 90 ideally
  $side.knee bent 90
  arms level straight
  look $side
}

pose downward_dog {
  on hands, feet
  hips high
  arms overhead straight
  spine straight
  knees straight ideally
}

pose tree {
  on l_foot
  reach r_foot to l_knee.inside
  r_knee turned out 70
  hands overhead together
}

routine flow {
  go warrior_two(left) over 3s smooth; hold 5 breaths
  go downward_dog over 4s smooth;      hold 5 breaths
  go tree over 3s smooth;              hold 5 breaths
}
```

### Punching and fighting

```move
pose guard {
  on feet
  lead_foot front 0.35m
  knees bent 20
  fists to chin
  elbows down
  look $opponent
}

move jab(target) {
  strike lead_fist at $target with hips over 0.18s sharp
  go guard over 0.2s
}

move cross_punch(target) {
  strike rear_fist at $target with rear_foot, hips, chest over 0.25s sharp heavy
  go guard over 0.25s
}

move front_kick(target) {
  strike rear_foot at $target with hips over 0.4s sharp
  go guard
}

routine spar {
  go guard
  together {
    keep 0.9m from $opponent
    when $opponent.strikes head { block high }
    when $opponent.open { jab($opponent.head); cross_punch($opponent.head) }
  }
}
```

### Jumps and flips

```move
shape tuck   { hips bent 115; knees bent 135; spine curled 45; reach hands to shins }
shape pike   { hips bent 95; knees straight; spine curled 45 }
shape layout { hips straight; knees straight; spine straight }
shape arch   { hips bent -20; spine arched 25 }

move jump_up {
  arms back; hips low 0.25m over 0.3s
  jump 0.35m { arms overhead }
  land feet soft
}

move backflip {
  arms back; hips low 0.3m over 0.3s
  jump 0.55m flip back 1 {
    arms overhead
    at 20% shape tuck
    at 70% shape layout
  }
  land feet soft
}

move front_flip {
  run 2.5m
  jump 0.55m flip front 1 { at 20% shape tuck; at 75% shape layout }
  land feet soft
}

move full_twist {
  back_handspring()                      # a straight body turns slowly, so it needs a run-up
  jump 0.9m flip back 1 twist left 1 { shape layout; arms to chest }
  land feet soft
}
```

The program states the result: height and turns. Turns are counted from upright before take-off to upright after landing, so part of each happens while still touching the floor. The controller works out the push-off that produces it, or refuses.

### Gymnastics

```move
move cartwheel {
  arms overhead
  wheel left 1 through l_hand, r_hand, r_foot, l_foot {
    legs apart 100
    arms overhead straight
  }
}

move forward_roll {
  hips low
  flip front 1 through hands, shoulders, seat, feet { shape tuck }
}

move back_handspring {
  hips low 0.3m
  jump 0.2m flip back 0.5 { shape arch }
  plant hands
  jump 0.2m flip back 0.5 { shape pike }
  land feet soft
}

pose handstand {
  on hands
  shape layout
  arms overhead straight
}

routine floor_pass {
  go handstand; hold 2s
  go stand
  cartwheel()
  back_handspring()
  backflip()
}
```

### Break dance

```move
move six_step {                          # an outline; a breaker would refine the footwork
  on hands, feet
  hips low
  plant r_foot across front
  lift l_hand;  plant l_foot left
  plant r_foot back
  plant l_hand; plant l_foot back
  lift r_hand;  plant r_foot right
  plant l_foot front; plant r_hand
}

move windmill(turns = 3) {
  spin left $turns through l_hand, shoulders, back, r_hand {
    legs apart 100 straight
    hips high ideally
  }
}

move headspin(turns = 4) {
  on head, hands
  legs apart 100
  lift hands
  spin left $turns through head
}

pose baby_freeze {
  on r_hand, head
  reach r_elbow to r_hip
  legs raised; knees bent 60
}

routine breaking at 100bpm {
  follow clip shuffle for 8 beats        # opening, a recording already in model/clips
  hips low over 1 beat
  repeat 2 { six_step() over 6 beats }
  windmill(3) over 6 beats
  go baby_freeze over 1 beat sharp; hold 2 beats
}
```

### Dancing

```move
routine groove at 112bpm {
  repeat 8 alternating {
    step l_foot left 0.35m over 1 beat
    together { step r_foot to l_foot; hips sway left 8cm; arms swing } over 1 beat
  }
}

routine salsa_with_partner {
  together {
    follow clip salsa
    keep 0.6m from $partner
    look $partner
  }
}
```

### Everyday control

The joystick case is a short program whose values change every frame:

```move
routine live {
  together {
    walk $move effort $effort            # steps over, climbs or pushes by itself
    look $look
    grip l_hand $left
    grip r_hand $right
  }
}
```

## Checking before moving

A program is checked against the body that will run it: can the joints reach this, is it in balance, can the floor give these forces (push, never pull, limited grip), is the body strong enough, does the turn fit in the time in the air. Only the first of these is checked so far. A failure names the line and the reason, for example *"wheel pose: the back bends 30° backwards at most, this needs more"*. A `try { } else { }` block or an `ideally` mark lets the program carry on.

The same message is what lets a language model that wrote the program correct it.

## What the language can say and what will look good

Saying a movement is much easier than performing it well.

| Activity | Hardest part | Expected difficulty |
|---|---|---|
| Sitting, standing poses | limbs passing through each other | low |
| Walking, stepping, pushing, grabbing | hand-overs between them | medium |
| Yoga | range of motion, skin at extreme bends | medium |
| Dancing | authored shapes look stiff without recordings | medium, high for polish |
| Jumps and flips | push-off and landing | high |
| Punching, fighting | timing, two bodies colliding | high |
| Cartwheels, handsprings | hands carrying the weight | high |
| Break dance | rolling and spinning on back, shoulders and head | highest |
