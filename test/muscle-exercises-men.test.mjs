// Lunges, curls and push-ups of men (see exercises.mjs).
import { checkExercises } from './exercises.mjs';
import { made } from './muscleWork.mjs';

checkExercises(made(1)); checkExercises(made(3), { strong: false }); // at 80 the strength for a full push-up is gone
