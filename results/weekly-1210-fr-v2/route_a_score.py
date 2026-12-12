"""Score a rendered Route A panel with the exact frozen A7 evaluator."""
import json
from math import isclose
from pathlib import Path
import sys

from route_a_render import DEV_RATES, DEV_SOURCES, HOLDOUT_RATES, HOLDOUT_SOURCES, SCHEDULES


def main():
    a7 = Path(sys.argv.pop(1)).resolve()
    population = sys.argv.pop(1)
    if population not in {"dev", "holdout"}:
        raise SystemExit("Usage: route_a_score.py A7_ROOT dev|holdout [frozen score.py options]")
    sys.path.insert(0, str(a7 / "evaluation"))
    import pilot
    import score

    from itertools import product
    pilot.SOURCES, pilot.RATES = (HOLDOUT_SOURCES, HOLDOUT_RATES) if population == "holdout" else (DEV_SOURCES, DEV_RATES)
    pilot.KEYS = tuple(product(pilot.SOURCES, pilot.STYLES, pilot.RATES))
    frozen_assets = score.assets
    fields = ("content", "style", "alpha", "transition", "neutral_steps", "gamma")
    wire = ("input_sha256", "first_use_sha256", "theta_sha256", "content_frame_sha256",
            "style_sha256", "installed_bytes", "first_use_bytes", "max_abs_error")

    def assets(manifest, image_root, reference_root):
        rows = frozen_assets(manifest, image_root, reference_root)
        for row in rows:
            receipt = json.loads((image_root / row["receipt"]).read_bytes())
            if any(receipt[k] != row[k] for k in ("source", "tag", "style", "scheme")):
                raise ValueError(f"Receipt identity mismatch: {row['id']}")
            actual = [receipt["schedule"][k] for k in fields]
            expected = SCHEDULES[row["scheme"]]
            if (any(tuple(a) != b for a, b in zip(actual[:4], expected[:4]))
                    or actual[4:] != [expected[4], 1] or receipt["seed"] != 42
                    or receipt["denoise_steps"] != 30 or receipt["cfg"] != 4
                    or receipt["native_sigmas"] != receipt["used_sigmas"]):
                raise ValueError(f"Unexpected diffusion settings: {row['id']}")
            row.update({k: receipt[k] for k in wire})
            if row["max_abs_error"] != 0 or any(not isclose(float(row[k + "_bpp"]), row[k + "_bytes"] * 8 / 393216,
                                                          rel_tol=0, abs_tol=1e-12)
                                               for k in ("installed", "first_use")):
                raise ValueError(f"Incorrect wire accounting: {row['id']}")
        return rows

    score.assets = assets
    score.main()


if __name__ == "__main__":
    main()
