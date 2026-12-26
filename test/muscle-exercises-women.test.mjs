// Lunges, curls and push-ups of women (see exercises.mjs).
import { checkExercises } from './exercises.mjs';
import { made } from './muscleWork.mjs';

checkExercises(made(0)); checkExercises(made(2), { strong: false }); // a heavy body asks more of the legs and arms than they have
