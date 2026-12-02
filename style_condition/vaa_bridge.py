"""Validated, data-driven style instructions for VAA manifests."""

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from string import Formatter

import numpy as np


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: cannot read JSON: {exc}") from exc


def _string(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field}: expected a nonempty string")
    return value


def _object(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field}: expected an object")
    return value


def _template(template):
    _string(template, "template")
    try:
        fields = []
        for _, field, spec, conversion in Formatter().parse(template):
            if field is not None:
                if field not in {"caption", "phrase"} or spec or conversion:
                    raise ValueError("only plain {caption} and {phrase} are supported")
                fields.append(field)
        if set(fields) != {"caption", "phrase"}:
            raise ValueError("both {caption} and {phrase} are required")
    except ValueError as exc:
        raise ValueError(f"template: {exc}") from exc


def _prototypes(bank, bank_path):
    path = Path(bank_path).parent / bank["prototypes_file"]
    try:
        values = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"prototypes_file: cannot read {path}: {exc}") from exc
    if not isinstance(values, np.ndarray):
        values.close()
        raise ValueError("prototypes_file: expected a .npy array")
    if values.dtype != np.dtype("float32"):
        raise ValueError("prototypes_file: dtype must be float32")
    if values.ndim != 2 or values.shape[0] != len(bank["styles"]) or values.shape[1] == 0:
        raise ValueError("prototypes_file: expected K x D, K=len(styles), D>0")
    if not np.isfinite(values).all():
        raise ValueError("prototypes_file: all values must be finite")
    if np.any(np.linalg.norm(values.astype(np.float64), axis=1) == 0):
        raise ValueError("prototypes_file: zero prototype vectors are invalid")
    return values


def load_style_bank(path):
    """Load and validate the bank, including its referenced float32 prototypes."""
    bank = _object(_read_json(path), "style_bank")
    for key in ("version", "generic_phrase", "prototypes_file"):
        _string(bank.get(key), key)
    _template(bank.get("template"))
    encoder = _object(bank.get("encoder"), "encoder")
    for key in ("name", "weights_sha256"):
        _string(encoder.get(key), f"encoder.{key}")
    proto_path = bank["prototypes_file"]
    if Path(proto_path).is_absolute() or PureWindowsPath(proto_path).anchor:
        raise ValueError("prototypes_file: must be relative to style_bank.json")
    styles = bank.get("styles")
    if not isinstance(styles, list) or not styles:
        raise ValueError("styles: expected a nonempty array")
    ids, indices = set(), set()
    for i, style in enumerate(styles):
        field = f"styles[{i}]"
        _object(style, field)
        for key in ("id", "name_zh", "phrase", "cues_zh"):
            _string(style.get(key), f"{field}.{key}")
        if style["id"] in ids:
            raise ValueError(f"{field}.id: duplicate {style['id']!r}")
        ids.add(style["id"])
        if style.get("status") not in ("validated", "experimental"):
            raise ValueError(f"{field}.status: expected validated or experimental")
        index = style.get("prototype_index")
        if type(index) is not int or not 0 <= index < len(styles) or index in indices:
            raise ValueError(f"{field}.prototype_index: must uniquely cover 0..K-1")
        indices.add(index)
    _prototypes(bank, path)
    return bank


def load_personas(path, style_bank):
    """Load users and verify all style references and primary-style weights."""
    personas = _object(_read_json(path), "personas")
    _string(personas.get("version"), "version")
    users = personas.get("users")
    if not isinstance(users, list):
        raise ValueError("users: expected an array")
    style_ids = {s["id"] for s in style_bank["styles"]}
    ids = set()
    for i, user in enumerate(users):
        field = f"users[{i}]"
        _object(user, field)
        for key in ("id", "name_zh", "primary_style", "description_zh"):
            _string(user.get(key), f"{field}.{key}")
        if user["id"] in ids:
            raise ValueError(f"{field}.id: duplicate {user['id']!r}")
        ids.add(user["id"])
        if user["primary_style"] not in style_ids:
            raise ValueError(f"{field}.primary_style: unknown style {user['primary_style']!r}")
        weights = _object(user.get("weights"), f"{field}.weights")
        for key, value in weights.items():
            if key not in style_ids:
                raise ValueError(f"{field}.weights.{key}: unknown style")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{field}.weights.{key}: expected a finite number")
        if weights.get(user["primary_style"], 0) <= 0:
            raise ValueError(f"{field}.weights: primary_style weight must be > 0")
    return personas


def edit_text(caption, phrase, template):
    """Apply the template after stripping trailing caption whitespace only."""
    _string(caption, "caption")
    _string(phrase, "phrase")
    _template(template)
    return template.format(caption=caption.rstrip(), phrase=phrase)


def _write_json_files(items):
    """Create outputs exclusively; roll back only files created by this call."""
    created = []
    try:
        for path, value in items:
            with Path(path).open("x", encoding="utf-8") as stream:
                created.append(Path(path))
                json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
    except BaseException:
        for path in reversed(created):
            path.unlink()
        raise


def build_vaa_tasks(manifest_path, style_bank_path, personas_path, user_ids,
                    out_path, include_generic=True):
    """Preserve existing edits and append user instructions plus a control."""
    out_path = Path(out_path)
    meta_path = Path(str(out_path) + ".meta.json")
    for path in (out_path, meta_path):
        if path.exists():
            raise FileExistsError(path)
    bank = load_style_bank(style_bank_path)
    personas = load_personas(personas_path, bank)
    users = {u["id"]: u for u in personas["users"]}
    styles = {s["id"]: s for s in bank["styles"]}
    user_ids = list(user_ids)
    for uid in user_ids:
        _string(uid, "user_ids")
        if uid not in users:
            raise ValueError(f"user_ids: unknown user {uid!r}")
    if len(set(user_ids)) != len(user_ids):
        raise ValueError("user_ids: duplicate user ID")
    manifest = _read_json(manifest_path)
    if not isinstance(manifest, list):
        raise ValueError("manifest: expected an array")
    entry_ids = set()
    for i, entry in enumerate(manifest):
        field = f"manifest[{i}]"
        _object(entry, field)
        for key in ("id", "image", "caption"):
            _string(entry.get(key), f"{field}.{key}")
        if entry["id"] in entry_ids:
            raise ValueError(f"{field}.id: duplicate source ID")
        entry_ids.add(entry["id"])
        edits = entry.get("edits", [])
        if not isinstance(edits, list):
            raise ValueError(f"{field}.edits: expected an array")
        edits = list(edits)
        for uid in user_ids:
            style = styles[users[uid]["primary_style"]]
            edits.append({"id": uid, "text": edit_text(entry["caption"], style["phrase"], bank["template"])})
        if include_generic:
            edits.append({"id": "generic", "text": edit_text(entry["caption"], bank["generic_phrase"], bank["template"])})
        seen = set()
        for j, edit in enumerate(edits):
            ef = f"{field}.edits[{j}]"
            _object(edit, ef)
            eid = _string(edit.get("id"), f"{ef}.id")
            _string(edit.get("text"), f"{ef}.text")
            if eid == "original" or eid in seen:
                raise ValueError(f"{ef}.id: reserved or duplicate edit_id {eid!r}")
            seen.add(eid)
        entry["edits"] = edits
    meta = {
        "inputs": {key: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                   for key, path in (("manifest", manifest_path), ("style_bank", style_bank_path), ("personas", personas_path))},
        "user_ids": user_ids,
        "experimental_users": [uid for uid in user_ids if styles[users[uid]["primary_style"]]["status"] == "experimental"],
        "created": datetime.now(timezone.utc).isoformat(),
    }
    _write_json_files([(out_path, manifest), (meta_path, meta)])
    return out_path
