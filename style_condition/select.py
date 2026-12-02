"""Read VAA generation logs, filter content, and select user candidates."""

import json
import math
import re
from pathlib import Path

import numpy as np

from .vaa_bridge import _write_json_files


def parse_generation_file(name, known_eids):
    """Parse using known source IDs; reject filenames with multiple matches.

    Return {tag, eid, edit_id, seed}. ``known_eids`` is required because
    underscores are legal in all three ID components.
    """
    name = Path(name).name
    match = re.fullmatch(r"(.+)_seed(-?\d+)\.png", name)
    if match is None:
        raise ValueError(f"generation file: invalid filename {name!r}")
    stem, seed = match.groups()
    matches = []
    for eid in sorted(set(known_eids)):
        if not isinstance(eid, str) or not eid:
            raise ValueError("known_eids: expected nonempty source IDs")
        for occurrence in re.finditer(r"(?=" + re.escape(eid + "_") + r")", stem):
            start = occurrence.start()
            if start and stem[start - 1] != "_":
                continue
            edit_id = stem[start + len(eid) + 1:]
            if edit_id:
                matches.append({"tag": stem[:start - 1] if start else "",
                                "eid": eid, "edit_id": edit_id, "seed": int(seed)})
    if len(matches) != 1:
        raise ValueError(f"generation file: expected one known eid match, got {len(matches)} in {name!r}")
    return matches[0]


def select_candidates(generations_dirs, source_images, user_ids, scorer,
                      content_fn, content_threshold, out_dir):
    """Write selected/rejection lists and return them as a dictionary.

    All source x user pairs receive a selection or a no_candidate rejection.
    Candidate rejection records use reason=content_below_threshold. Scores
    and paths must be valid; malformed logs or nonfinite scores fail loudly.
    """
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(out_dir)
    if not math.isfinite(content_threshold):
        raise ValueError("content_threshold: expected a finite number")
    user_ids = list(user_ids)
    if len(user_ids) != len(set(user_ids)):
        raise ValueError("user_ids: duplicate user ID")
    groups = {(eid, uid): [] for eid in source_images for uid in user_ids}
    seen_files = set()
    for directory in generations_dirs:
        directory = Path(directory)
        log = directory / "generations.jsonl"
        with log.open(encoding="utf-8") as stream:
            for lineno, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    filename = record["file"]
                    parsed = parse_generation_file(filename, source_images)
                    if parsed["edit_id"] not in user_ids:
                        continue
                    file = (directory / filename).resolve()
                    if not file.is_file():
                        raise ValueError(f"candidate file does not exist: {file}")
                    if not isinstance(record.get("setting"), dict):
                        raise ValueError("setting: expected an object")
                    if file in seen_files:
                        continue
                    seen_files.add(file)
                    groups[(parsed["eid"], parsed["edit_id"])].append(
                        {"file": str(file), "setting": record["setting"]})
                except (ValueError, TypeError, KeyError) as exc:
                    raise ValueError(f"{log}:{lineno}: {exc}") from exc
    selected, rejections = [], []
    for (eid, uid), candidates in groups.items():
        accepted = []
        for candidate in candidates:
            score = float(content_fn(candidate["file"], source_images[eid]))
            if not math.isfinite(score):
                raise ValueError(f"content_fn: nonfinite score for {candidate['file']}")
            candidate = {"eid": eid, "user_id": uid, **candidate, "content_score": score}
            if score < content_threshold:
                rejections.append({**candidate, "reason": "content_below_threshold"})
            else:
                accepted.append(candidate)
        if not accepted:
            rejections.append({"eid": eid, "user_id": uid, "reason": "no_candidate"})
            continue
        scores = np.asarray(scorer.preference([c["file"] for c in accepted], uid), dtype=float)
        if scores.shape != (len(accepted),) or not np.isfinite(scores).all():
            raise ValueError("scorer.preference: expected one finite score per candidate")
        best = min(range(len(accepted)), key=lambda i: (-scores[i], Path(accepted[i]["file"]).name, accepted[i]["file"]))
        selected.append({**accepted[best], "preference": float(scores[best])})
    out_dir.mkdir(parents=True, exist_ok=False)
    try:
        _write_json_files([(out_dir / "selected.json", selected),
                           (out_dir / "rejections.json", rejections)])
    except BaseException:
        # The exclusive directory belongs to this call; preserve any unexpected files.
        if not any(out_dir.iterdir()):
            out_dir.rmdir()
        raise
    return {"selected": selected, "rejections": rejections}
