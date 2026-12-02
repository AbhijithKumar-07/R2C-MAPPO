# Green Energy-Efficient VANET Routing Dataset

## Dataset Source
- **URL**: https://www.kaggle.com/datasets/zara2099/green-energy-efficient-vanet-routing-dataset
- **Author**: zara2099
- **License**: Creative Commons Attribution 4.0 (CC BY 4.0)

## Purpose in Proposed MARL Research
- Derive empirical network delay distributions (latency) under high vs. low communication load.
- Parameterize packet drop probability ($p_{\text{drop}}$) for constrained-channel robustness tests.
- Calibrate payload byte penalty ($\lambda_{\text{byte}}$) against energy consumption metrics.

## Schema Specification
- `TransmissionPower`: Signal transmission strength (Watts / dBm).
- `PacketDeliveryRatio`: Proportion of successfully received packets $[0, 1]$.
- `EndToEndDelay_ms`: Transmission latency in milliseconds.
- `EnergyConsumption_mJ`: Energy spent per transmitted packet/byte.
- `Hops`: Multi-hop transmission distance.

## Preprocessing Pipeline
`preprocess.py` extracts latency distributions, packet loss probabilities, and energy cost coefficients used by the backend's channel perturbation module.

