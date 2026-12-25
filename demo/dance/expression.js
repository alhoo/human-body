// Musical facial performance, occasional warm eye contact punctuated by bashful "shying-out"
// glances away, natural blink/saccade physiology, and coy eye-leads-head phrasing across the
// 15-second satin dance (`choreography.js`).
//
// Interplay of eye contact and bashful gaze aversion (periodic over [0, 15) s):
//   0.00 - 0.90 s  Warm opening eye contact, poised coy smile
//   0.90 - 2.22 s  Shy-out 1: flutter-blink, bashful glance down-right, chin tucked, closed-lip smile
//   2.22 - 3.74 s  Coy peek up through lashes -> bright mid-shimmy eye contact & Duchenne smile
//   3.74 - 5.28 s  Shy-out 2: demure glance down-left with asymmetric dimpled smirk into 1st hair-whip
//   5.28 - 7.38 s  Bold eye-contact return -> magnetic camera lock & eyebrow flash on 6.65 s freezePose
//   7.38 - 9.08 s  Shy-out 3: flustered double-blink after holding the freeze, bashful look-away down-right
//   9.08 - 10.48 s Quick warm check-in eye contact during running-man
//  10.48 - 12.80 s Carefree inward downward-smiling delight while spinning the satin dress
//  12.80 - 13.76 s Sparkling eye contact on finalPop
//  13.76 - 14.62 s Shy-out 4: demure post-dance blush & shy glance down-left, peeking back up by 15.0 s

const TAU = Math.PI * 2;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const smooth = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
const windowEnv = (t, t0, t1, fadeIn = 0.28, fadeOut = 0.30) =>
  smooth(t0 - fadeIn * 0.35, t0 + fadeIn * 0.65, t) * (1 - smooth(t1 - fadeOut * 0.65, t1 + fadeOut * 0.35, t));

const pulse = (t, center, width) => Math.exp(-0.5 * ((t - center) / width) ** 2);

/**
 * Asymmetric physiological blink curve (~165 ms: fast ~65 ms closing sweep, ~100 ms smooth opening).
 */
function blinkAt(t, t0, dur = 0.165, amp = 1.0) {
  const u = (t - t0) / dur;
  if (u <= 0 || u >= 1) return 0;
  if (u < 0.38) {
    const k = u / 0.38;
    return amp * (k * k * (3 - 2 * k));
  }
  const k = (u - 0.38) / 0.62;
  return amp * ((1 - k) ** 1.65);
}

// Blinks timed to gaze-break "cut-blinks" when shying away, peeking back up, hair-whips, and spins:
// includes a flustered double-flutter blink (7.36 s + 7.60 s) right as she shies out of the freezePose!
const BLINKS = [
  [0.88,  0.155, 0.96], // cut-blink breaking opening eye contact into Shy-out 1
  [2.16,  0.145, 0.90], // soft flutter-blink peeking back up to camera
  [3.72,  0.155, 0.96], // cut-blink breaking into Shy-out 2
  [4.56,  0.165, 1.00], // reflexive blink into 1st hair-whip head toss
  [5.66,  0.165, 1.00], // reflexive blink into 2nd hair-whip head toss
  [7.36,  0.145, 0.96], // flustered double-blink (1/2) breaking the long freezePose eye lock!
  [7.60,  0.150, 0.88], // flustered double-blink (2/2) settling into Shy-out 3
  [9.06,  0.145, 0.92], // blink peeking back up during running-man
  [10.88, 0.155, 0.98], // spotting blink into 1st quick turn
  [12.02, 0.155, 0.98], // spotting blink across reverse spin
  [13.74, 0.160, 0.97], // cut-blink shying away right after landing finalPop
  [14.58, 0.165, 0.94], // soft demure blink lifting eyes back to camera for 15s -> 0s loop
];

// Subtle micro-saccades during eye-contact holds [time, yawRad, pitchRad]
const SACCADES = [
  [0.00,  0.006,  0.004],
  [2.30, -0.010,  0.008],
  [3.05,  0.008,  0.005],
  [5.40, -0.006,  0.008],
  [6.62,  0.003,  0.006],
  [9.20,  0.010,  0.004],
  [12.90, 0.004,  0.008],
  [14.70, 0.006,  0.004],
];

function evalSaccade(t) {
  let yaw = SACCADES[0][1], pitch = SACCADES[0][2];
  for (let i = 1; i < SACCADES.length; i++) {
    const [ts, ty, tp] = SACCADES[i];
    const w = smooth(ts - 0.040, ts + 0.040, t);
    yaw += (ty - yaw) * w;
    pitch += (tp - pitch) * w;
  }
  return { yaw, pitch };
}

/**
 * Evaluate the shy gaze-aversion episodes:
 *   - `eyeShy`: fast eye-level aversion envelope (eyes dart away quickly and peek back ~0.28 s BEFORE the head!)
 *   - `headShy`: slightly lagging head/chin tuck envelope so when she peeks back up, she looks coyly
 *                through her lowered lashes while her chin is still gently dipped!
 */
function evalShyEpisodes(t) {
  // [tStart, tEnd, side (-1 = her right, +1 = her left), yawMag, pitchDownMag, shySmileTuck]
  const EPISODES = [
    [0.90,  2.22, -1, 0.255, 0.160, 0.85], // Shy-out 1: bashful down-right glance in early shimmy
    [3.74,  5.28,  1, 0.245, 0.148, 0.72], // Shy-out 2: coy down-left glance with dimpled smirk
    [7.38,  9.08, -1, 0.275, 0.172, 0.92], // Shy-out 3: flustered look-away right after holding freezePose!
    [10.52, 12.78, 1, 0.175, 0.125, 0.35], // Carefree inward downward gaze during groove spins
    [13.76, 14.64, 1, 0.235, 0.155, 0.88], // Shy-out 4: demure post-dance shy glance down-left
  ];

  let eyeShy = 0, headShy = 0;
  let shyYaw = 0, shyPitch = 0;
  let headShyYaw = 0, headShyPitch = 0, headShyRoll = 0;
  let smileTuck = 0, blush = 0;

  for (let i = 0; i < EPISODES.length; i++) {
    const [t0, t1, dir, yMag, pMag, tuck] = EPISODES[i];
    for (const tw of [t, t + 15]) {
      // Eyes break away briskly (~0.16 s) on the cut-blink, and peek back ~0.26 s before head untucks!
      const wEye = windowEnv(tw, t0, t1, 0.17, 0.20);
      const wHead = windowEnv(tw, t0 + 0.08, t1 + 0.24, 0.30, 0.32);
      const wBlush = windowEnv(tw, t0 + 0.05, t1 + 0.45, 0.32, 0.48);
      if (wEye + wHead + wBlush <= 0) continue;

      // Subtle organic drift within a shy glance so averted eyes stay alive, never frozen
      const drift = 0.022 * Math.sin((tw - t0) * 3.4 + i * 1.7);

      eyeShy = Math.max(eyeShy, wEye);
      headShy = Math.max(headShy, wHead);
      shyYaw += (dir * yMag + drift) * wEye;
      shyPitch += (-pMag + 0.015 * Math.cos((tw - t0) * 2.8)) * wEye;

      headShyYaw += (dir * 0.088) * wHead;
      headShyPitch += 0.056 * tuck * wHead; // +pitch tucks chin gently downward!
      headShyRoll += (-dir * 0.042) * wHead;
      smileTuck = Math.max(smileTuck, tuck * wEye);
      blush = Math.max(blush, tuck * wBlush);
    }
  }

  return {
    eyeContact: clamp(1 - eyeShy, 0, 1),
    shyAmount: clamp(eyeShy, 0, 1),
    headShy: clamp(headShy, 0, 1),
    shyYaw,
    shyPitch,
    headShyYaw,
    headShyPitch,
    headShyRoll,
    smileTuck,
    blush,
  };
}

/**
 * Evaluate the complete FACS expression weights, eye-contact / shy-aversion state, and head poise
 * at dance timestamp `t` (0 .. 15 seconds).
 */
export function danceExpressionAt(tRaw) {
  const END = 15.0;
  const t = ((tRaw % END) + END) % END;

  // Phrase envelopes matching choreography.js PARTS
  const wOpenStance = (1 - smooth(0.40, 0.78, t)) + smooth(13.68, 14.08, t);
  const wShimmy = windowEnv(t, 0.55, 3.85, 0.34, 0.32);
  const wHipWhip = windowEnv(t, 3.85, 6.65, 0.30, 0.22);
  const wFreeze = windowEnv(t, 6.65, 7.85, 0.18, 0.36);
  const wRunMan = windowEnv(t, 7.85, 10.45, 0.38, 0.38);
  const wGrooveSpin = windowEnv(t, 10.45, 13.15, 0.38, 0.26);
  const wFinalPop = windowEnv(t, 13.15, 13.74, 0.20, 0.22);

  // Musical beat pulses within each routine
  const shimmyBeat = 0.5 + 0.5 * Math.sin((t - 0.55) * TAU * 2.3 - 0.4);
  const shimmyHopPeak = windowEnv(t, 1.25, 3.35, 0.35, 0.35);
  const hipBeat = 0.5 + 0.5 * Math.sin((t - 3.85) * TAU * 2.45);
  const hipSide = Math.sin((t - 3.85) * TAU * 2.45);
  const runBeat = 0.5 + 0.5 * Math.sin((t - 7.85) * TAU * 2.15);
  const spinExhilaration = windowEnv(t, 10.75, 13.05, 0.35, 0.35);
  const freezeFlash = pulse(t, 6.84, 0.22); // bright eyebrow flash during the 6.65..7.38s eye lock!
  const popFlash = pulse(t, 13.38, 0.19);
  const postDanceBreath = windowEnv(t, 13.74, 14.55, 0.18, 0.40);

  const shy = evalShyEpisodes(t);

  // 1. SMILE & CHEEK DUCHENNE ARC:
  //    Beams openly when catching eye contact; softens slightly into an asymmetric bashful closed-lip
  //    half-smile when shying away!
  let smileL = 0.48 * wOpenStance
    + (0.70 + 0.12 * shimmyBeat * shimmyHopPeak) * wShimmy
    + (0.74 + 0.08 * hipBeat) * wHipWhip
    + 0.84 * wFreeze
    + (0.60 + 0.10 * runBeat) * wRunMan
    + (0.68 + 0.16 * spinExhilaration) * wGrooveSpin
    + 0.82 * wFinalPop;

  let smileR = 0.38 * wOpenStance
    + (0.64 + 0.12 * shimmyBeat * shimmyHopPeak) * wShimmy
    + (0.36 + 0.10 * Math.max(0, -hipSide)) * wHipWhip
    + 0.78 * wFreeze
    + (0.56 + 0.10 * runBeat) * wRunMan
    + (0.64 + 0.16 * spinExhilaration) * wGrooveSpin
    + 0.74 * wFinalPop;

  // Coy bashful asymmetry when shying away: the corner toward her shy glance tucks up slightly more
  // while the opposite corner softens into a sweet demure half-smile
  const shyBias = Math.sign(shy.shyYaw || 1);
  smileL *= 1 - 0.14 * shy.smileTuck + 0.08 * shyBias * shy.smileTuck;
  smileR *= 1 - 0.14 * shy.smileTuck - 0.08 * shyBias * shy.smileTuck;

  // 2. DUCHENNE CHEEK RAISE & ENGAGED SQUINCH
  const cheekRaiseL = clamp(
    0.34 * wOpenStance
    + (0.56 + 0.12 * shimmyHopPeak) * wShimmy
    + 0.54 * wHipWhip
    + 0.68 * wFreeze
    + 0.48 * wRunMan
    + (0.58 + 0.20 * spinExhilaration) * wGrooveSpin
    + 0.64 * wFinalPop
    + 0.08 * shy.blush,
    0, 1,
  );
  const cheekRaiseR = clamp(cheekRaiseL * (1 - 0.15 * wHipWhip), 0, 1);

  const lidTighten = clamp(
    0.16 * wOpenStance
    + 0.18 * wShimmy
    + 0.34 * wHipWhip
    + 0.20 * wFreeze
    + 0.22 * wRunMan
    + 0.20 * wGrooveSpin
    + 0.22 * wFinalPop
    + 0.10 * shy.shyAmount
    - 0.15 * freezeFlash,
    0, 0.85,
  );

  // 3. MOUTH OPENING & BASHFUL LIP TUCK:
  //    Open-lip tooth smile during bold eye contact (`2.3-3.7s`, `6.65-7.35s`, `12.8-13.7s`) and spins;
  //    gently tucks lips closed (`1 - 0.76 * shy.smileTuck`) with slight chinRaise & dimpler when shying away!
  const puckerAccent = 0.48 * pulse(t, 5.08, 0.25) + 0.36 * pulse(t, 11.02, 0.24);
  const openGate = 1 - 0.76 * shy.smileTuck;

  const jawOpen = clamp(
    (0.015 * wOpenStance
      + (0.085 + 0.085 * shimmyBeat * shimmyHopPeak) * wShimmy
      + (0.050 + 0.060 * hipBeat) * wHipWhip
      + (0.135 + 0.035 * freezeFlash) * wFreeze
      + (0.085 + 0.065 * runBeat) * wRunMan
      + (0.115 + 0.095 * spinExhilaration) * wGrooveSpin
      + 0.135 * wFinalPop
      + 0.050 * postDanceBreath) * openGate,
    0, 0.34,
  );

  const lipPart = clamp(
    (0.10 * wOpenStance
      + (0.36 + 0.14 * shimmyHopPeak) * wShimmy
      + 0.26 * wHipWhip
      + 0.46 * wFreeze
      + (0.32 + 0.14 * runBeat) * wRunMan
      + (0.38 + 0.16 * spinExhilaration) * wGrooveSpin
      + 0.44 * wFinalPop
      + 0.18 * postDanceBreath) * (1 - 0.72 * shy.smileTuck),
    0, 0.72,
  );

  const upperLipRaiseL = clamp((0.06 * wShimmy + 0.16 * wHipWhip + 0.10 * wFreeze + 0.14 * spinExhilaration + 0.12 * wFinalPop) * openGate, 0, 0.5);
  const upperLipRaiseR = clamp((0.06 * wShimmy + 0.04 * wHipWhip + 0.09 * wFreeze + 0.12 * spinExhilaration + 0.10 * wFinalPop) * openGate, 0, 0.5);
  const lowerLipDepress = clamp((0.08 * shimmyHopPeak * wShimmy + 0.12 * wFreeze + 0.15 * spinExhilaration + 0.10 * wFinalPop) * openGate, 0, 0.45);

  const dimplerL = clamp(0.14 * wOpenStance + 0.28 * wHipWhip + 0.18 * wFreeze + 0.22 * wFinalPop + 0.18 * shy.smileTuck * (shyBias > 0 ? 1 : 0.4), 0, 0.72);
  const dimplerR = clamp(0.06 * wOpenStance + 0.08 * wHipWhip + 0.14 * wFreeze + 0.16 * wFinalPop + 0.18 * shy.smileTuck * (shyBias < 0 ? 1 : 0.4), 0, 0.72);

  // 4. EXPRESSIVE EYEBROWS:
  //    During shy-outs, inner brows lift gently (+0.20) while outer brows relax (-0.14) for a sweet,
  //    endearing bashful look; during bold eye contact (freezeFlash, popFlash), outer brows arch brightly!
  const innerBrowL = clamp(
    0.16 * wOpenStance
    + (0.26 + 0.10 * shimmyBeat) * wShimmy
    + 0.08 * wHipWhip
    + (0.34 + 0.46 * freezeFlash) * wFreeze
    + (0.22 + 0.10 * runBeat) * wRunMan
    + (0.34 + 0.20 * spinExhilaration) * wGrooveSpin
    + (0.38 + 0.34 * popFlash) * wFinalPop
    + 0.22 * shy.smileTuck,
    -0.3, 1.0,
  );
  const innerBrowR = clamp(innerBrowL - 0.05 * wOpenStance - 0.06 * wHipWhip, -0.3, 1.0);

  const outerBrowL = clamp(
    0.28 * wOpenStance
    + (0.30 + 0.12 * shimmyBeat) * wShimmy
    + (0.46 + 0.12 * hipBeat) * wHipWhip
    + (0.40 + 0.48 * freezeFlash) * wFreeze
    + 0.24 * wRunMan
    + (0.36 + 0.22 * spinExhilaration) * wGrooveSpin
    + (0.44 + 0.36 * popFlash) * wFinalPop
    - 0.14 * shy.smileTuck,
    -0.3, 1.05,
  );
  const outerBrowR = clamp(
    0.12 * wOpenStance
    + (0.24 + 0.12 * shimmyBeat) * wShimmy
    + 0.08 * wHipWhip
    + (0.34 + 0.46 * freezeFlash) * wFreeze
    + 0.22 * wRunMan
    + (0.34 + 0.22 * spinExhilaration) * wGrooveSpin
    + (0.40 + 0.34 * popFlash) * wFinalPop
    - 0.14 * shy.smileTuck,
    -0.3, 1.05,
  );

  const browLowerL = clamp((0.24 * wHipWhip + 0.10 * wRunMan) * (1 - 0.65 * shy.smileTuck), 0, 0.8);
  const browLowerR = clamp((0.38 * wHipWhip + 0.12 * wRunMan) * (1 - 0.65 * shy.smileTuck), 0, 0.8);

  // 5. PLAYFUL NOSE CRINKLE & NOSTRIL BREATH FLARE
  const noseWrinkle = clamp(
    0.12 * shimmyHopPeak * wShimmy * openGate
    + 0.16 * pulse(t, 6.15, 0.32)
    + 0.16 * wFreeze * openGate
    + 0.28 * spinExhilaration * wGrooveSpin
    + 0.20 * wFinalPop,
    0, 0.75,
  );
  const nostrilFlare = clamp(
    0.15 * shimmyBeat * wShimmy
    + 0.22 * hipBeat * wHipWhip
    + 0.26 * runBeat * wRunMan
    + 0.28 * spinExhilaration
    + 0.30 * postDanceBreath,
    0, 0.8,
  );

  // 6. BLINKS, DEMURE SHY UPPER-LID VEIL & BRIGHT EYE ACCENTS
  let blink = 0;
  for (let i = 0; i < BLINKS.length; i++) {
    const [bt, bd, ba] = BLINKS[i];
    blink = Math.max(blink, blinkAt(t, bt, bd, ba));
  }
  // Demure upper-lid veil (-0.15) during shy glances so 3D lashes drape softly over lowered eyes
  const lidOpen = clamp(
    0.26 * freezeFlash + 0.20 * popFlash + 0.08 * spinExhilaration - 0.15 * shy.shyAmount,
    -0.25,
    0.55,
  ) * (1 - blink);

  const blinkL = blink;
  const blinkR = clamp(blink + 0.05 * pulse(t, 5.10, 0.22) * (1 - blink), 0, 1);

  // 7. HEAD POISE + BASHFUL CHIN TUCK & SLIGHT HEAD TURN AWAY WHEN SHYING OUT
  const headRoll = -0.054 * wOpenStance
    + (-0.036 + 0.030 * Math.sin((t - 0.55) * TAU * 1.15)) * wShimmy
    + (0.054 * Math.tanh(1.3 * hipSide)) * wHipWhip
    + (-0.072 - 0.022 * freezeFlash) * wFreeze
    + (0.028 * Math.sin((t - 7.85) * TAU * 1.075)) * wRunMan
    + (-0.040 * Math.sin((t - 10.45) * TAU * 0.8)) * wGrooveSpin
    + (-0.064) * wFinalPop
    + shy.headShyRoll;

  const headPitch = 0.022 * wOpenStance
    + 0.034 * wShimmy
    + 0.028 * wHipWhip
    + (0.022 - 0.016 * freezeFlash) * wFreeze
    + 0.038 * wRunMan
    + 0.032 * wGrooveSpin
    + 0.024 * wFinalPop
    + shy.headShyPitch;

  const headYaw = -0.024 * wOpenStance
    + 0.030 * wHipWhip * (1 - shy.headShy)
    - 0.030 * wFreeze * (1 - shy.headShy)
    - 0.022 * wFinalPop
    + shy.headShyYaw;

  const sac = evalSaccade(t);

  return {
    smileL: smileL * (1 - 0.35 * puckerAccent),
    smileR: smileR * (1 - 0.35 * puckerAccent),
    cheekRaiseL,
    cheekRaiseR,
    lidTightenL: lidTighten,
    lidTightenR: lidTighten + 0.05 * wHipWhip,
    blinkL,
    blinkR,
    lidOpenL: lidOpen,
    lidOpenR: lidOpen,
    jawOpen: jawOpen * (1 - 0.25 * puckerAccent),
    jawSide: 0.12 * hipSide * wHipWhip * (1 - 0.5 * shy.smileTuck),
    lipPart: Math.max(lipPart, 0.34 * puckerAccent),
    upperLipRaiseL,
    upperLipRaiseR,
    lowerLipDepressL: lowerLipDepress,
    lowerLipDepressR: lowerLipDepress,
    lipPucker: puckerAccent,
    dimplerL,
    dimplerR,
    chinRaise: 0.18 * puckerAccent + 0.10 * wHipWhip + 0.24 * shy.smileTuck,
    noseWrinkle,
    nostrilFlare,
    blush: shy.blush,
    innerBrowL,
    innerBrowR,
    outerBrowL,
    outerBrowR,
    browLowerL,
    browLowerR,
    headRoll,
    headPitch,
    headYaw,
    eyeContact: shy.eyeContact,
    shyAmount: shy.shyAmount,
    shyYaw: shy.shyYaw,
    shyPitch: shy.shyPitch,
    saccadeYaw: sac.yaw,
    saccadePitch: sac.pitch,
  };
}
