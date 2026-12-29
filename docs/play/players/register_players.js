/**
 * Central player registry setup. Add new AI engines here without touching UI code.
 */

import { PlayerRegistry } from "../core/player_interface.js";
import {
  az5x5Descriptor,
  az7x7Descriptor,
  createCustomAzDescriptor,
} from "./alphazero_player.js";
import { humanPlayerDescriptor } from "./human_player.js";
import { kataGoDescriptor } from "./katago_player.js";
import { pureMctsDescriptor } from "./pure_mcts_player.js";
import { randomDescriptor } from "./random_player.js";

export function createDefaultRegistry(getCustomModel) {
  const registry = new PlayerRegistry();
  registry
    .register(humanPlayerDescriptor)
    .register(az5x5Descriptor)
    .register(az7x7Descriptor)
    .register(kataGoDescriptor)
    .register(pureMctsDescriptor)
    .register(randomDescriptor)
    .register(createCustomAzDescriptor(getCustomModel));
  return registry;
}

export const QUICK_PRESETS = [
  {
    id: "human-vs-az7",
    label: "You vs Mini-AZ 7×7",
    boardSize: 7,
    komi: 7.5,
    black: { id: "human", config: {} },
    white: { id: "az-7x7", config: { sims: 64, temperature: 0.0 } },
  },
  {
    id: "human-vs-katago9",
    label: "You vs KataGo 9×9",
    boardSize: 9,
    komi: 7.5,
    black: { id: "human", config: {} },
    white: { id: "katago-online", config: { sims: 16, precision: "fp16", temperature: 0.0 } },
  },
  {
    id: "az7-vs-katago7",
    label: "Mini-AZ vs KataGo 7×7",
    boardSize: 7,
    komi: 7.5,
    black: { id: "az-7x7", config: { sims: 64, temperature: 0.05 } },
    white: { id: "katago-online", config: { sims: 16, precision: "fp16", temperature: 0.0 } },
  },
  {
    id: "az5-vs-mcts",
    label: "Mini-AZ vs Pure MCTS 5×5",
    boardSize: 5,
    komi: 2.5,
    black: { id: "az-5x5", config: { sims: 64, temperature: 0.05 } },
    white: { id: "pure-mcts", config: { sims: 150 } },
  },
];
