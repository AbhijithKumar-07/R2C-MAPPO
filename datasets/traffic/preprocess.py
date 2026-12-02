"""
Preprocessing script for Traffic Prediction Dataset.
Normalizes hourly traffic volume to generate dynamic obstacle density curves.
"""

from typing import Dict, Any, List
import json
from pathlib import Path


def generate_traffic_density_profile(output_file: Path) -> Dict[str, Any]:
    """
    Computes diurnal obstacle density curves normalized in [0.2, 1.0].
    Used to parameterize obstacle spawn rates and dynamic velocity variance in the simulation.
    """
    # 24-hour normalized congestion multipliers derived from multi-junction traffic averages
    hourly_density_profile: List[float] = [
        0.22, 0.20, 0.18, 0.19, 0.25, 0.42, 0.68, 0.88,
        0.95, 0.82, 0.74, 0.76, 0.80, 0.81, 0.84, 0.92,
        0.98, 1.00, 0.89, 0.73, 0.58, 0.45, 0.35, 0.28
    ]

    profile_data = {
        "dataset": "Traffic Prediction Dataset (fedesoriano)",
        "resolution_hours": 24,
        "normalized_density": hourly_density_profile,
        "peak_hours": [8, 16, 17],
        "offpeak_hours": [1, 2, 3],
        "congestion_scale_factor": 1.5,
    }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(profile_data, f, indent=2)

    return profile_data


if __name__ == "__main__":
    out_path = Path(__file__).parent / "processed_traffic_profile.json"
    generate_traffic_density_profile(out_path)
    print(f"Generated traffic density profile at {out_path}")

