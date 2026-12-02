"""Compare each preference head against other rendered styles at the same source and rate."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    grid = json.loads((HERE / "main/rows.json").read_bytes())
    assert len(grid) == 210
    with (HERE / "style_topiq_scored.csv").open(encoding="utf-8-sig", newline="") as stream:
        predictions = {r["style_topiq_image_sha256"]: r for r in csv.DictReader(stream)}
    by_block = defaultdict(dict)
    for row in grid:
        pred = predictions[row["image_sha256"]]
        assert pred["style"] == row["style"]
        by_block[row["source"], row["tag"]][row["style"]] = pred
    styles = sorted({row["style"] for row in grid})
    assert len(by_block) == 21 and all(set(block) == set(styles) for block in by_block.values())
    results = []
    for mode in ("nr", "fr"):
        for target in styles:
            field = f"style_topiq_{mode}_{target}"
            correct, distractors, wins = [], [], []
            for block in by_block.values():
                pos = float(block[target][field])
                negatives = [float(r[field]) for style, r in block.items() if style != target]
                correct.append(pos)
                distractors.extend(negatives)
                wins.extend((pos > neg) + 0.5 * (pos == neg) for neg in negatives)
            results.append(dict(mode=mode, target_style=target, source_rate_blocks=len(correct),
                                pair_count=len(wins), intended_mean=statistics.mean(correct),
                                other_styles_mean=statistics.mean(distractors),
                                mean_gap=statistics.mean(correct)-statistics.mean(distractors),
                                matched_pair_win_rate=statistics.mean(wins)))
    with (HERE / "style_selectivity.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
