# StarCraft II Player Prediction Challenge Dataset

## Dataset Source
- **URL**: https://www.kaggle.com/c/the-insa-starcraft-2-player-prediction-challenge/data
- **Publisher**: INSA (Institut National des Sciences Appliquées)
- **Licensing**: Educational / Research competition usage terms

## Purpose in Proposed MARL Research
- Analyze temporal burstiness and distribution of agent action frequencies.
- Model multi-agent decision delay intervals under varying cognitive/operational loads.
- Extract empirical action transition patterns for baseline non-learning and stochastic agents.

## Schema Specification
- `PlayerID`: Identifier for player/agent.
- `Timestamp`: Time offset within match replay.
- `ActionType`: High-level command category (Move, Attack, Build, Ability, Hotkey).
- `TargetCoordinates`: Spatial coordinates $(x, y)$ of the command destination.
- `HotKeyFrequency`: Measure of rapid coordination activity.

## Preprocessing Pipeline
The `preprocess.py` script parses raw player action sequences, computes action distribution profiles, and outputs a normalized probability vector and inter-action delay distributions used by the simulation's dynamic load generator.

