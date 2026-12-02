# Traffic Prediction Dataset

## Dataset Source
- **URL**: https://www.kaggle.com/datasets/fedesoriano/traffic-prediction-dataset
- **Author**: fedesoriano
- **License**: Open Database License (ODbL) / CC BY 4.0

## Purpose in Proposed MARL Research
- Provide dynamic obstacle density curves for the 2D cooperative environment.
- Simulate changing congestion profiles over simulated time horizons (peak vs. off-peak hours).
- Test whether the communication gate adapts its transmission rate when obstacle density surges.

## Schema Specification
- `DateTime`: Hourly timestamp string (`YYYY-MM-DD HH:MM:SS`).
- `Junction`: Junction ID (`1`, `2`, `3`, `4`).
- `Vehicles`: Count of vehicles passing junction per hour.
- `ID`: Unique integer identifier.

## Preprocessing Pipeline
`preprocess.py` extracts normalized diurnal congestion multipliers $[0.2, 1.0]$ across junctions and outputs a serialized JSON curve used by the dynamic obstacle manager in the simulation layer.

