// The movement language: parse, compile to a timeline, check against a body. See docs/motion-language.md.

export { MovementError, movementBlocks, parse, partOf } from './parse.js';
export { compile, createLibrary } from './timeline.js';
export { check, checkEvents, UNCHECKED } from './check.js';
