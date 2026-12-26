// The movement language (docs/motion-language.md): text to a tree of plain objects.
// Strict: every word has to be one the grammar expects there, and an error says where and why.

export class MovementError extends Error {
  constructor(reason, line, col) {
    super(line ? `line ${line}${col ? `:${col}` : ''}: ${reason}` : reason);
    Object.assign(this, { name: 'MovementError', reason, line, col });
  }
}

const DECLARATIONS = new Set(['pose', 'shape', 'move', 'routine']);
const PAIRED = { shoulders: 'shoulder', arms: 'arm', elbows: 'elbow', hands: 'hand', fists: 'fist', legs: 'leg', knees: 'knee', shins: 'shin', feet: 'foot', toes: 'toe' };
const SINGLE = new Set(['head', 'chin', 'chest', 'spine', 'back', 'hips', 'seat']);
const SIDED = new Set([...Object.values(PAIRED), 'hip']);
const SIDES = new Set(['l', 'r', 'lead', 'rear']);
const QUALITY = new Set(['sharp', 'smooth', 'soft', 'snap', 'heavy', 'light']);
const DIRECTIONS = new Set(['front', 'back', 'left', 'right', 'forward', 'behind', 'across', 'up', 'down']);
const ROTATIONS = { flip: ['front', 'back'], wheel: ['left', 'right'], twist: ['left', 'right'], spin: ['left', 'right'] };

/** 'hands' | 'r_knee' | 'hips' -> { name, side }, or null. side: 'l' | 'r' | 'lead' | 'rear' | 'both' | null (only one of it). */
export function partOf(word) {
  if (PAIRED[word]) return { name: PAIRED[word], side: 'both' };
  if (SINGLE.has(word)) return { name: word, side: null };
  const at = word.indexOf('_'), side = word.slice(0, at), name = word.slice(at + 1);
  return at > 0 && SIDES.has(side) && SIDED.has(name) ? { name, side } : null;
}

const TOKEN = /([ \t\r]+)|(#[^\n]*)|(\n)|([{}(),;=])|(-?(?:\d+(?:\.\d+)?|\.\d+)(?:bpm|cm|m|s|%)?(?![\w.]))|(\$[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)|([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)/y;

function lex(source, firstLine) {
  const out = [];
  let i = 0, line = firstLine, start = 0;
  while (i < source.length) {
    TOKEN.lastIndex = i;
    const m = TOKEN.exec(source), col = i - start + 1;
    if (!m) throw new MovementError(`cannot read '${source.slice(i).match(/^\S{0,12}/)[0]}'`, line, col);
    const text = m[0], token = { text, line, col, pos: i };
    if (m[3]) { out.push({ ...token, type: 'sep' }); line++; start = TOKEN.lastIndex; }
    else if (m[4]) out.push({ ...token, type: text === ';' ? 'sep' : text });
    else if (m[5]) {
      const unit = text.match(/[a-z%]*$/)[0], value = parseFloat(text);
      out.push({ ...token, type: 'num', value: unit === 'cm' ? value / 100 : value, unit: unit === 'cm' ? 'm' : unit });
    } else if (m[6]) {
      const [name, ...path] = text.slice(1).split('.');
      out.push({ ...token, type: 'var', name, path });
    } else if (m[7]) out.push({ ...token, type: 'word' });
    i = TOKEN.lastIndex;
  }
  out.push({ type: 'eof', text: 'the end', line, col: i - start + 1, pos: i });
  return out;
}

/** -> { declarations: [{ kind, name, params, tempo, body, line, source }] } */
export function parse(source, { firstLine = 1 } = {}) {
  const tokens = lex(source, firstLine);
  let p = 0, depth = 0;
  const peek = (k = 0) => tokens[Math.min(p + k, tokens.length - 1)];
  const next = () => tokens[Math.min(p++, tokens.length - 1)];
  const fail = (reason, at = peek()) => { throw new MovementError(reason, at.line, at.col); };
  const said = (t) => (t.type === 'sep' && t.text === '\n' ? 'the end of the line' : t.type === 'eof' ? 'the end' : `'${t.text}'`);
  const skip = () => { while (peek().type === 'sep') p++; };
  const atEnd = () => ['sep', '{', '}', 'eof'].includes(peek().type);
  const expect = (type) => { const t = next(); if (t.type !== type) fail(`expected '${type}', found ${said(t)}`, t); return t; };
  const word = (what) => { const t = next(); if (t.type !== 'word') fail(`expected ${what}, found ${said(t)}`, t); return t.text; };
  const keyword = (w) => { const t = next(); if (t.text !== w) fail(`expected '${w}', found ${said(t)}`, t); };
  const isModifier = (t) => ['over', 'for', 'every', 'ideally', 'effort'].includes(t.text) || QUALITY.has(t.text);

  const value = () => {
    const t = next();
    if (t.type === 'num') return t.unit === '' ? { num: t.value } : { num: t.value, unit: t.unit };
    if (t.type === 'var') return { var: t.name, path: t.path };
    if (t.type === 'word') return { word: t.text };
    return fail(`expected a value, found ${said(t)}`, t);
  };
  // a plain number (an angle in degrees, a count), or a $value that fills it in
  const number = (what) => {
    const t = next();
    if (t.type === 'var') return { var: t.name, path: t.path };
    if (t.type !== 'num' || t.unit !== '') fail(`expected ${what}, found ${said(t)}`, t);
    return t.value;
  };
  const length = () => {
    const t = next();
    if (t.type === 'var') return { var: t.name, path: t.path };
    if (t.type !== 'num' || t.unit !== 'm') fail(`expected a length such as 0.3m or 8cm, found ${said(t)}`, t);
    return t.value;
  };
  const isLength = () => peek().type === 'num' && peek().unit === 'm';
  const duration = () => {
    const t = next();
    if (t.type === 'var') return { var: t.name, path: t.path };
    if (t.type === 'num' && t.unit === 's') return { s: t.value };
    if (t.type === 'num' && t.unit === '' && /^beats?$/.test(peek().text)) { next(); return { beats: t.value }; }
    if (t.type === 'num' && t.unit === '' && /^breaths?$/.test(peek().text)) { next(); return { breaths: t.value }; }
    return fail(`expected a time such as 0.3s, 2 beats or 5 breaths, found ${said(t)}`, t);
  };

  const part = () => {
    const t = next();
    if (t.type === 'var') {
      const name = t.path.at(-1);
      if (t.path.length !== 1 || !SIDED.has(name)) fail(`expected a body part such as $side.foot, found '${t.text}'`, t);
      return { name, side: { var: t.name } };
    }
    const found = t.type === 'word' && partOf(t.text);
    if (found) return found;
    if (SIDED.has(t.text)) fail(`say which ${t.text}: l_${t.text} or r_${t.text}`, t);
    return fail(`expected a body part, found ${said(t)}`, t);
  };
  const parts = () => {
    const list = [part()];
    while (peek().type === ',') { next(); list.push(part()); }
    return list;
  };
  const target = () => {
    const t = next();
    if (t.type === 'var') return { var: t.name, path: t.path };
    if (t.type === 'word') {
      const [base, place, ...more] = t.text.split('.'), found = partOf(base);
      if (found && !more.length) return place ? { part: found, place } : { part: found };
      if (DIRECTIONS.has(t.text)) return { dir: t.text };
    }
    return fail(`expected a target, found ${said(t)}`, t);
  };
  const direction = (allowed, verb) => {
    const t = next();
    if (t.type === 'var') return { var: t.name, path: t.path };
    if (!allowed.includes(t.text)) fail(`${verb} goes ${allowed.slice(0, -1).join(', ')} or ${allowed.at(-1)}, not ${said(t)}`, t);
    return t.text;
  };
  const rotation = (axis) => ({ axis, dir: direction(ROTATIONS[axis], axis), turns: number('a number of turns') });

  // what one body part is asked to be
  const description = () => {
    const t = next();
    switch (t.text) {
      case 'bent': case 'curled': case 'arched': return { is: t.text, angle: number('an angle in degrees') };
      case 'straight': case 'crossed': case 'level': case 'raised': case 'together': case 'swing':
      case 'overhead': case 'down': case 'back': case 'side': case 'forward': return { is: t.text };
      case 'front': case 'low': case 'high': return isLength() ? { is: t.text, length: length() } : { is: t.text };
      case 'turned': return { is: 'turned', dir: direction(['out', 'in'], 'turned'), angle: number('an angle in degrees') };
      case 'twisted': return { is: 'twisted', dir: direction(['left', 'right'], 'twisted'), angle: number('an angle in degrees') };
      case 'sway': return { is: 'sway', dir: direction(['left', 'right'], 'sway'), length: length() };
      case 'apart': return isLength() ? { is: 'apart', length: length() } : { is: 'apart', angle: number('a length or an angle') };
      case 'to': return { is: 'to', target: target() };
      default: return fail(`${said(t)} is not something a body part can do`, t);
    }
  };

  const VERBS = {
    on: (s) => { s.parts = parts(); },
    lift: (s) => { s.parts = parts(); },
    release: (s) => { s.parts = parts(); },
    land: (s) => { s.parts = parts(); },
    plant: (s) => {
      s.part = part();
      s.place = [];
      while (!atEnd() && !isModifier(peek())) {
        const t = peek();
        if (t.text === 'beside') { next(); s.place.push({ beside: part() }); }
        else if (DIRECTIONS.has(t.text)) { next(); s.place.push({ dir: t.text }); }
        else if (isLength()) s.place.push({ length: length() });
        else if (t.type === 'var') s.place.push(target());
        else fail(`${said(t)} does not say where to put it`);
      }
    },
    step: (s) => {
      s.part = part();
      if (peek().text === 'to') { next(); s.to = target(); return; }
      s.dir = direction(['front', 'back', 'left', 'right', 'forward', 'behind', 'across'], 'step');
      if (isLength()) s.length = length();
    },
    reach: (s) => { s.part = part(); keyword('to'); s.target = target(); },
    grip: (s) => { s.part = part(); s.target = target(); },
    look: (s) => { s.target = target(); },
    go: (s) => {
      s.pose = word('the name of a pose');
      s.args = peek().type === '(' ? args() : [];
    },
    hold: (s) => { s.time = duration(); },
    strike: (s) => {
      s.part = part(); keyword('at'); s.target = target();
      if (peek().text === 'with') { next(); s.with = parts(); }
    },
    block: (s) => { s.height = direction(['high', 'middle', 'low'], 'block'); },
    keep: (s) => { s.distance = length(); keyword('from'); s.target = target(); },
    walk: (s) => travel(s),
    run: (s) => travel(s),
    push: (s) => { s.target = target(); },
    climb: (s) => { s.target = target(); },
    jump: (s) => {
      s.height = length();
      s.rotations = [];
      while (ROTATIONS[peek().text]) s.rotations.push(rotation(next().text));
    },
    flip: (s) => turning(s, 'flip'), wheel: (s) => turning(s, 'wheel'), twist: (s) => turning(s, 'twist'), spin: (s) => turning(s, 'spin'),
    follow: (s) => { keyword('clip'); s.clip = word('the name of a clip'); },
    when: (s) => {
      const t = next();
      if (t.type === 'var') s.event = { var: t.name, path: t.path };
      else if (t.type === 'word') s.event = { word: t.text };
      else fail(`expected an event, found ${said(t)}`, t);
      if (!atEnd()) s.part = part();
    },
    together: () => {},
    mirror: () => {},
    try: () => {},
    repeat: (s) => {
      s.count = number('how many times');
      if (peek().text === 'alternating') { next(); s.alternating = true; }
    },
  };
  function travel(s) {
    if (atEnd() || isModifier(peek())) return;
    if (isLength()) s.distance = length();
    else s.target = target();
  }
  function turning(s, axis) {
    Object.assign(s, rotation(axis));
    if (peek().text === 'through') { next(); s.through = parts(); }
  }
  const NEEDS_BLOCK = new Set(['together', 'mirror', 'try', 'repeat', 'when']);
  const MAY_BLOCK = new Set(['jump', 'flip', 'wheel', 'twist', 'spin']);

  function args() {
    expect('(');
    const list = [];
    while (peek().type !== ')') {
      list.push(value());
      if (peek().type !== ',') break;
      next();
    }
    expect(')');
    return list;
  }

  function modifiers(s) {
    while (!atEnd()) {
      const t = next();
      if (t.text === 'over' || t.text === 'for' || t.text === 'every') s.mods[t.text] = duration();
      else if (t.text === 'ideally') s.mods.ideally = true;
      else if (QUALITY.has(t.text)) (s.mods.quality ??= []).push(t.text);
      else if (t.text === 'effort') s.mods.effort = number('an effort from 0 to 1');
      else fail(`${said(t)} does not fit here`, t);
    }
  }

  function statement() {
    const head = peek(), s = { do: head.text, line: head.line, col: head.col, mods: {} };
    if (head.text === 'at') {
      next();
      const t = next();
      if (t.type !== 'num' || t.unit !== '%' || t.value < 0 || t.value > 100) fail(`expected a share of the time such as 20%, found ${said(t)}`, t);
      s.share = t.value / 100;
      s.body = [statement()];
      return s;
    }
    if (head.type === 'word' && peek(1).type === '(') {
      next();
      Object.assign(s, { do: 'call', move: head.text, args: args() });
    } else if (VERBS[head.text]) {
      next();
      VERBS[head.text](s);
    } else if (head.text === 'shape') {
      next();
      s.shape = word('the name of a shape');
    } else if (head.type === 'var' || partOf(head.text) || SIDED.has(head.text)) {
      s.do = 'part';
      s.part = part();
      s.is = [];
      while (!atEnd() && !isModifier(peek())) s.is.push(description());
      if (!s.is.length) fail(`say what the ${s.part.name} should do`);
    } else fail(head.type === 'word' ? `unknown word '${head.text}'` : `expected a statement, found ${said(head)}`);

    if (NEEDS_BLOCK.has(s.do) || (MAY_BLOCK.has(s.do) && (modifiers(s), peek().type === '{'))) {
      if (!MAY_BLOCK.has(s.do) && peek().type !== '{') fail(`expected '{' after ${s.do}, found ${said(peek())}`);
      s.body = block();
      if (s.do === 'try') {
        const back = p;
        skip();
        if (peek().text === 'else') { next(); s.else = block(); }
        else p = back;
      }
    }
    modifiers(s);
    if (peek().type === '{') fail(`${s.do} takes no block`);
    return s;
  }

  function block() {
    const open = expect('{');
    if (++depth > 64) fail('blocks are nested too deeply', open);
    const list = [];
    skip();
    while (peek().type !== '}') {
      if (peek().type === 'eof') fail("a '{' is never closed", open);
      list.push(statement());
      skip();
    }
    next();
    depth--;
    return list;
  }

  function declaration() {
    const first = next();
    if (!DECLARATIONS.has(first.text)) fail(`expected pose, shape, move or routine, found ${said(first)}`, first);
    const d = { kind: first.text, name: word('a name'), params: [], line: first.line };
    if (peek().type === '(') {
      next();
      while (peek().type !== ')') {
        const param = { name: word('the name of a value') };
        if (peek().type === '=') { next(); param.default = value(); }
        d.params.push(param);
        if (peek().type !== ',') break;
        next();
      }
      expect(')');
    }
    if (peek().text === 'at') {
      next();
      const t = next();
      if (t.type !== 'num' || t.unit !== 'bpm' || !(t.value > 0)) fail(`expected a tempo such as 100bpm, found ${said(t)}`, t);
      d.tempo = t.value;
    }
    skip();
    d.body = block();
    d.source = source.slice(first.pos, tokens[p - 1].pos + 1);
    return d;
  }

  const declarations = [];
  skip();
  while (peek().type !== 'eof') { declarations.push(declaration()); skip(); }
  return { declarations };
}

/** The ```move blocks of a Markdown file, each with the line it starts on. */
export function movementBlocks(markdown) {
  const out = [], lines = markdown.split('\n');
  for (let i = 0; i < lines.length; i++) {
    if (lines[i].trim() !== '```move') continue;
    let j = i + 1;
    while (j < lines.length && lines[j].trim() !== '```') j++;
    out.push({ source: lines.slice(i + 1, j).join('\n'), firstLine: i + 2 });
    i = j;
  }
  return out;
}
