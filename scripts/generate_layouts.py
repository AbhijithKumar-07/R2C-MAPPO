"""
Procedural Warehouse Layout Generator & Validator CLI.
Verifies layout generation across presets and exports serialized layouts for inspection/replay.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.app.envs.layout_generator import LayoutConfig, ProceduralLayoutGenerator, validate_layout


def main() -> None:
    p = argparse.ArgumentParser(description="Generate & Validate Procedural Warehouse Layouts")
    p.add_argument("--preset", type=str, default="medium", choices=["small", "medium", "large", "bottleneck"])
    p.add_argument("--start-seed", type=int, default=1000)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--output", type=str, default="artifacts/layouts/sample_layouts.json")
    args = p.parse_args()

    cfg = LayoutConfig.from_preset(args.preset, max_agents=8)
    gen = ProceduralLayoutGenerator(cfg)
    layouts = []
    for s in range(args.start_seed, args.start_seed + args.count):
        layout = gen.generate(seed=s)
        valid, reasons = validate_layout(layout)
        if not valid:
            raise RuntimeError(f"Layout seed {s} failed validation: {reasons}")
        layouts.append(layout.to_dict())

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(layouts, indent=2))
    print(f"Generated and validated {len(layouts)} '{args.preset}' layouts -> {out_path}")


if __name__ == "__main__":
    main()
