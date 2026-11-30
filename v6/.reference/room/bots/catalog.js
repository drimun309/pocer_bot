import { chooseAction } from './strategy.js';
import { chooseMonteCarloAction } from './monte-carlo.js';
import { chooseRockAction, choosePressureAction } from './personalities.js';

export const STRATEGIES = { baseline: chooseAction, 'monte-carlo': chooseMonteCarloAction, rock: chooseRockAction, pressure: choosePressureAction };
export const SYSTEM_BOTS = [
  { id: 'house-baseline', name: 'Baseline', strategy: 'baseline', description: 'Простая эвристическая стратегия.', samples: null },
  { id: 'house-monte-carlo', name: 'Monte Carlo', strategy: 'monte-carlo', description: '256 симуляций и оценка шансов банка.', samples: 256 },
  { id: 'house-rock', name: 'Rock', strategy: 'rock', description: 'Тайтовый стиль: осторожные коллы и ставки с сильной рукой.', samples: 128 },
  { id: 'house-pressure', name: 'Pressure', strategy: 'pressure', description: 'Агрессивный стиль: частые ставки и полублефы.', samples: 128 },
];
