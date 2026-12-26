// The bodies the controller is held to: unlike in sex, age, height and weight, barefoot and lightly dressed so that skin meets floor.
const outfit = () => ({ top: { type: 'tank', color: '#35506b' }, bottom: { type: 'briefs', color: '#2b2b30' }, shoes: { type: 'none' } });

export const BODIES = {
  woman: { kind: 'woman', age: 28, height: 1.68, bmi: 22, seed: 3, outfit: outfit() },
  man: { kind: 'man', age: 45, height: 1.86, bmi: 27, seed: 5, outfit: outfit() },
  older: { kind: 'woman', age: 62, height: 1.57, bmi: 31, seed: 11, outfit: outfit() },
};
