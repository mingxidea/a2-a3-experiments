#!/usr/bin/env python3
"""A6 ultra-low-rate acceptance gates (``< 0.015 bpp`` phase).

Evaluates a delivery directory against the ten hard gates of
``docs/executor_handoff_a6_ultralow_under_015.md`` §4 and writes one
``PASS`` / ``FAIL`` / ``PENDING`` line per gate, a ``SUMMARY`` line, and an
``ARTIFACTS`` section carrying the SHA-256 of every file it read.

Invocation contract::

    python verify_a6.py \
        --delivery /root/repo/results/A6/ultralow-under-015 \
        --log      /root/repo/results/A6/ultralow-under-015/verification.log

Exit codes
----------
0  every gate PASS
1  at least one FAIL (also any PENDING when ``--strict`` is given)
2  PENDING gates and no FAIL (partially populated delivery today)
3  usage error, missing delivery directory, or unwritable log

Only the standard library is used for the core gates; numpy is needed by the
``--deep`` rANS re-verification and the ``--self-test`` fixture builder, and
Pillow is needed to decode the gate-9 PNGs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

try:  # optional, required by --deep and by the self-test fixtures
    import numpy as np
except Exception:  # pragma: no cover - numpy is present on the target box
    np = None

try:  # optional, required by gate 9
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

HAVE_NUMPY = np is not None
HAVE_PIL = Image is not None

# The verifier must never write into the tree it audits: importing the delivery codec
# or the CompressAI extension must not drop __pycache__ next to the sources.
sys.dont_write_bytecode = True

# --------------------------------------------------------------------------- constants
PASS, FAIL, PENDING = "PASS", "FAIL", "PENDING"

TAGS = ("R_text", "R005", "R0075", "R010")
CONTENT_TAGS = ("R005", "R0075", "R010")
PIXELS = 393216
ENVELOPE_BYTES = 11
BPP_TOLERANCE = 1e-12

AUDIT_NAME = "packet_audit_a3r4.csv"
POINTS_NAME = "a3_ultralow_points.csv"
SUMMARY_NAME = "summary_12rate_full_spectrum.csv"
PAIRED_NAME = "paired_gains_ultralow.csv"
FRONTIERS_NAME = "benchmark_005_to_220_frontiers.csv"
RECEIPT_NAME = "official_nr_receipt.json"
REFRAME_NAME = "phase0_reframe_check.csv"
LOG_NAME = "verification.log"

AUDIT_REQUIRED = (
    "source", "tag", "frame_bytes", "installed_bytes", "installed_bpp", "header_bytes",
    "caption_bytes", "cdf_bytes", "rans_payload_bytes", "crc32_bytes",
    "nonzero_coefficients", "max_abs_error", "caption_lossless", "a3r4_sha256", "offset",
)

BUDGETS = {
    "R005": (245, 32),
    "R0075": (368, 100),
    "R010": (491, 200),
}

POINTS_METRICS = (
    "dino_cls", "dino_patch4x4_mean", "dino_patch_p20", "dino_mix", "lpips_cpu",
    "official_topiq_nr_cpu", "liqe_cpu", "clip_i_cpu", "csd_cpu", "csd_top1",
    "nr_r03_target_style_score", "nr_r03_selectivity",
)

SUMMARY_TAGS = ("R_text", "R005", "R0075", "R010", "R015", "R020", "R035", "R055",
                "R080", "R120", "R160", "R220")

CONTRASTS = (
    ("R005", "R_TEXT"),
    ("R0075", "R005"),
    ("R010", "R0075"),
    ("R010", "R015"),
)

FROZEN_SHA256 = {
    "official_topiq_nr": "9a73138beb3748dd6a83365610ac88fa1cd53225342c77fc9ed44a3be461354c",
    "nr_r03_style": "ed434f0fe1d28ed260f9eedb78c5a23e0184b2996571430fedb179a98d9e431b",
}

REFRAME_SOURCES = ("kodim03", "kodim13", "kodim23")
REFRAME_SAVED_RANGE = (200, 260)
REFRAME_FLAGS = ("payload_identical", "cdf_identical", "caption_identical", "metadata_identical")

FIGURES = (
    "fig_ultralow_005_to_220_pareto.png",
    "fig_ultralow_005_to_220_pareto.pdf",
    "fig_kodim03_kodim23_005_vs_baselines.png",
)
FIGURE_MIN_BYTES = 50 * 1024
FIGURE_MIN_SIZE = (1200, 900)

INVENTORY = (AUDIT_NAME, POINTS_NAME, SUMMARY_NAME, PAIRED_NAME, FRONTIERS_NAME,
             "README.md", LOG_NAME)
SCRIPTS = ("codec_a3r4.py", "run_ultralow.py", "evaluate_ultralow.py")

MAGIC = b"A3R4"
PROFILE_ID = 1
CRC_BYTES = 4
CAPTION_FLAG_DEFLATE = 0x01
CAPTION_FLAG_RESERVED = 0xFE
HEADER_VARIANTS = (("<4sBHHdbbB", 20), ("<4sBHHfbbB", 16))
COEFFICIENTS = 32768
SHA256_RE = re.compile(r"[0-9a-f]{64}")
CONTRAST_TOKEN_RE = re.compile(r"R_TEXT|RTEXT|R\d{2,4}")

HEADER_LINES = ("A6 ULTRALOW ACCEPTANCE VERIFICATION", "DELIVERY {delivery}",
                "OPTIONS strict={strict} deep={deep}")


# ----------------------------------------------------------------------------- errors
class CheckError(Exception):
    """A recoverable data problem: reported as FAIL, never raised out of a gate."""


class Problems:
    """Bounded list of gate problems with a deterministic rendering."""

    def __init__(self, limit=6):
        self.items = []
        self.limit = limit

    def add(self, message):
        self.items.append(str(message))

    def __bool__(self):
        return bool(self.items)

    def render(self):
        if not self.items:
            return ""
        head = "; ".join(self.items[: self.limit])
        extra = len(self.items) - self.limit
        if extra > 0:
            head += f" (+{extra} more)"
        return head


# --------------------------------------------------------------------- parsing helpers
def _norm(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def as_float(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def as_int(value):
    number = as_float(value)
    if number is None:
        return None
    if number != int(number):
        return None
    return int(number)


def as_bool(value):
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "y", "t"):
        return True
    if text in ("false", "0", "no", "n", "f"):
        return False
    return None


def is_blank(value):
    return value is None or str(value).strip() == ""


def read_csv(name, data):
    """Parse CSV bytes; raise CheckError (never a raw exception) on bad input."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CheckError(f"{name}: not valid UTF-8 ({exc})") from exc
    try:
        reader = csv.DictReader(io.StringIO(text, newline=""))
        fields = [str(field).strip() for field in (reader.fieldnames or [])]
        rows = []
        for raw in reader:
            if None in raw:
                raise CheckError(f"{name}: row {reader.line_num} has more fields than the header")
            rows.append({(key.strip() if key else key): (value if isinstance(value, str) else "")
                         for key, value in raw.items()})
    except csv.Error as exc:
        raise CheckError(f"{name}: CSV parse failed ({exc})") from exc
    if not fields:
        raise CheckError(f"{name}: no header row")
    return fields, rows


def parse_porcelain_z(data):
    """Parse ``git status --porcelain=v1 -z`` into ``(XY, path)`` entries."""
    entries = []
    tokens = data.split(b"\0")
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not token:
            index += 1
            continue
        text = token.decode("utf-8", "surrogateescape")
        if len(text) < 4:
            index += 1
            continue
        status, path = text[:2], text[3:]
        entries.append((status, path))
        if status[0] in "RC" or status[1] in "RC":
            index += 1  # skip the original path of a rename/copy entry
        index += 1
    return entries


def _contrast_tokens(value):
    text = str(value).upper()
    for dash in ("\u2212", "\u2013", "\u2014", "\u2192", "\u2190"):
        text = text.replace(dash, "-")
    text = text.replace("MINUS", "-")
    return tuple(CONTRAST_TOKEN_RE.findall(text))


def encode_caption(text):
    raw = text.encode("utf-8")
    engine = zlib.compressobj(9, zlib.DEFLATED, -15)
    compressed = engine.compress(raw) + engine.flush()
    if len(compressed) < len(raw):
        return compressed, CAPTION_FLAG_DEFLATE
    return raw, 0


def parse_frame(blob):
    """Parse an A3R4 frame header/layout without touching rANS.

    The delivered codec stores ``scale`` as a float64 (20 B header) and documents the
    deviation from the handoff's 4 B float32 (16 B header).  Both variants are accepted
    and disambiguated by the CRC32 trailer, so the checker also works if a later
    implementation follows the handoff table literally.
    """
    if len(blob) < 24:
        raise CheckError(f"frame too short ({len(blob)} B)")
    if blob[:4] != MAGIC:
        raise CheckError(f"bad magic {blob[:4]!r} (expected b'A3R4')")
    last_error = None
    for fmt, size in HEADER_VARIANTS:
        struct_type = struct.Struct(fmt)
        if len(blob) < size + CRC_BYTES:
            continue
        magic, profile, width, height, scale, sym_offset, flags, caption_len = struct_type.unpack_from(blob)
        if profile != PROFILE_ID:
            raise CheckError(f"unknown profile id {profile}")
        end = len(blob) - CRC_BYTES
        if size + caption_len > end:
            raise CheckError("caption overruns the frame")
        stored_crc = struct.unpack_from("<I", blob, end)[0]
        if stored_crc != (zlib.crc32(blob[:end]) & 0xFFFFFFFF):
            last_error = f"CRC32 mismatch with a {size} B header"
            continue
        entries = 0 if sym_offset == 0 else -2 * sym_offset + 1
        cdf_bytes = 2 * entries
        if size + caption_len + cdf_bytes > end:
            raise CheckError("CDF overruns the frame")
        return dict(header_bytes=size, profile=profile, width=width, height=height,
                    scale=float(scale), offset=int(sym_offset), flags=flags,
                    caption_len=caption_len, cdf_bytes=cdf_bytes,
                    rans_bytes=end - size - caption_len - cdf_bytes,
                    caption_body=blob[size:size + caption_len])
    raise CheckError(last_error or "unparsable A3R4 frame")


def canonical_caption(info):
    """Decode the caption and prove it is the canonical min(raw, DEFLATE) encoding."""
    flags = info["flags"]
    if flags & CAPTION_FLAG_RESERVED:
        raise CheckError(f"reserved caption flag bits set (0x{flags:02x})")
    body = info["caption_body"]
    if flags & CAPTION_FLAG_DEFLATE:
        try:
            raw = zlib.decompress(body, -15)
        except zlib.error as exc:
            raise CheckError(f"caption DEFLATE failed ({exc})") from exc
    else:
        raw = body
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CheckError(f"caption is not valid UTF-8 ({exc})") from exc
    want_body, want_flags = encode_caption(text)
    if want_body != body or want_flags != flags:
        raise CheckError("caption is not the canonical min(raw, deflate) encoding")
    return text


# ------------------------------------------------------------------------------ context
class Ctx:
    """Delivery view: cached bytes, cached CSV parses, and the artifact SHA-256 table."""

    def __init__(self, delivery, repo, deep=False, git_allow=(), log_path=None):
        self.delivery = Path(delivery)
        self.repo = Path(repo) if repo is not None else None
        self.deep = bool(deep)
        self.git_allow = list(git_allow)
        self.log_path = Path(log_path) if log_path is not None else None
        self.artifacts = {}
        self._blobs = {}
        self._csv_cache = {}

    def path(self, name):
        return self.delivery / name

    def _label(self, path):
        path = Path(path)
        try:
            return path.resolve().relative_to(self.delivery.resolve()).as_posix()
        except (ValueError, OSError):
            return path.as_posix()

    def blob(self, path):
        label = self._label(path)
        if label in self._blobs:
            return self._blobs[label]
        try:
            data = Path(path).read_bytes()
        except OSError as exc:
            raise CheckError(f"{label}: cannot read ({exc})") from exc
        self._blobs[label] = data
        self.artifacts[label] = hashlib.sha256(data).hexdigest()
        return data

    def sha(self, path):
        self.blob(path)
        return self.artifacts[self._label(path)]

    def csv(self, name):
        if name not in self._csv_cache:
            path = self.path(name)
            if not path.is_file():
                self._csv_cache[name] = None
            else:
                try:
                    self._csv_cache[name] = read_csv(name, self.blob(path))
                except CheckError as exc:
                    self._csv_cache[name] = exc
        value = self._csv_cache[name]
        if isinstance(value, CheckError):
            raise value
        return value


_CODEC_CACHE = {}


def load_codec(ctx):
    """Import the delivery's A3R4 codec (only used by --deep)."""
    path = ctx.path("codec_a3r4.py")
    key = str(path)
    if key in _CODEC_CACHE:
        return _CODEC_CACHE[key]
    if not HAVE_NUMPY:
        raise CheckError("numpy is unavailable; cannot decode frames")
    if not path.is_file():
        raise CheckError("codec_a3r4.py is missing; cannot rANS-decode frames")
    ctx.blob(path)
    spec = importlib.util.spec_from_file_location("a6_delivery_codec", path)
    if spec is None or spec.loader is None:
        raise CheckError("cannot build an import spec for codec_a3r4.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - a broken codec must FAIL the gate
        raise CheckError(f"importing codec_a3r4.py failed: {type(exc).__name__}: {exc}") from exc
    try:
        module.initialize()
    except Exception as exc:  # noqa: BLE001
        raise CheckError(f"codec rANS backend unavailable: {type(exc).__name__}: {exc}") from exc
    _CODEC_CACHE[key] = module
    return module


def resolve_packet(ctx, source, tag, raw_path):
    """Resolve one packet file: explicit packet_path first, then conventional layouts."""
    stem = f"{source}-{tag}"
    candidates = []
    if raw_path:
        candidate = Path(raw_path)
        if candidate.is_absolute():
            candidates.append(candidate)
        else:
            candidates.extend((ctx.delivery / candidate, ctx.delivery / "assets" / candidate,
                               ctx.repo / candidate if ctx.repo else None,
                               candidate))
    candidates.extend((
        ctx.delivery / "packets" / f"{stem}.a3r4",
        ctx.delivery / "packets" / f"{stem}.bin",
        ctx.delivery / "fit" / stem / "content.bin",
        ctx.delivery / "assets" / "fit" / stem / "content.bin",
        ctx.delivery / stem / "content.bin",
        ctx.delivery / "packets" / stem / "content.bin",
    ))
    if ctx.repo is not None:
        root = ctx.repo / "results" / "A6" / "ultralow-under-015"
        candidates.extend((root / "packets" / f"{stem}.a3r4", root / "fit" / stem / "content.bin",
                           root / "packets" / stem / "content.bin"))
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            if Path(candidate).is_file():
                return Path(candidate)
        except OSError:
            continue
    return None


# ------------------------------------------------------------------------------- gates
def gate_01(ctx):
    """packet_audit_a3r4.csv completeness + codec byte accounting (+ --deep rANS decode)."""
    parsed = ctx.csv(AUDIT_NAME)
    if parsed is None:
        return PENDING, f"{AUDIT_NAME} missing"
    fields, rows = parsed
    missing = [name for name in AUDIT_REQUIRED if name not in fields]
    if missing:
        return FAIL, _missing_columns(AUDIT_NAME, missing, fields)

    problems = Problems()
    if len(rows) != 96:
        problems.add(f"expected 96 packets, found {len(rows)}")
    keys = [(str(row.get("source", "")).strip(), str(row.get("tag", "")).strip()) for row in rows]
    unique = set(keys)
    if len(unique) != len(keys):
        problems.add(f"duplicate (source,tag): {len(keys) - len(unique)} of {len(keys)}")
    sources = {source for source, _ in unique}
    tags = {tag for _, tag in unique}
    if len(sources) != 24:
        problems.add(f"expected 24 distinct sources, found {len(sources)}")
    if tags != set(TAGS):
        problems.add(f"tag set {sorted(tags)} != {sorted(TAGS)}")

    good = 0
    lossless = 0
    for index, (row, (source, tag)) in enumerate(zip(rows, keys), start=2):
        label = f"{source}/{tag} row{index}"
        before = len(problems.items)
        frame = as_int(row.get("frame_bytes"))
        installed = as_int(row.get("installed_bytes"))
        bpp = as_float(row.get("installed_bpp"))
        rans = as_int(row.get("rans_payload_bytes"))
        nonzero = as_int(row.get("nonzero_coefficients"))
        error = as_float(row.get("max_abs_error"))
        caption = as_bool(row.get("caption_lossless"))
        sym_offset = as_int(row.get("offset"))
        digest = str(row.get("a3r4_sha256") or "").strip().lower()
        if digest.startswith("sha256:"):
            digest = digest[len("sha256:"):]
        if not SHA256_RE.fullmatch(digest):
            problems.add(f"{label}: a3r4_sha256={row.get('a3r4_sha256')!r} is not a 64-hex SHA-256")
        for name, value in (("frame_bytes", frame), ("installed_bytes", installed),
                            ("installed_bpp", bpp), ("rans_payload_bytes", rans),
                            ("nonzero_coefficients", nonzero), ("max_abs_error", error),
                            ("offset", sym_offset)):
            if value is None:
                problems.add(f"{label}: {name}={row.get(name)!r} is not a finite number")
        if caption is None:
            problems.add(f"{label}: caption_lossless={row.get('caption_lossless')!r} is not a boolean")
        elif caption:
            lossless += 1
        else:
            problems.add(f"{label}: caption_lossless is false")
        if frame is not None and installed is not None and installed != frame + ENVELOPE_BYTES:
            problems.add(f"{label}: installed_bytes {installed} != frame_bytes {frame} + {ENVELOPE_BYTES}")
        if installed is not None and bpp is not None:
            want = 8 * installed / PIXELS
            if abs(bpp - want) > BPP_TOLERANCE:
                problems.add(f"{label}: installed_bpp {bpp!r} != 8*{installed}/{PIXELS} ({want!r})")
        if error is not None and error != 0.0:
            problems.add(f"{label}: max_abs_error {error!r} != 0")
        if tag == "R_text":
            if sym_offset is not None and sym_offset != 0:
                problems.add(f"{label}: R_text offset {sym_offset} != 0")
            if rans is not None and rans != 0:
                problems.add(f"{label}: R_text rans_payload_bytes {rans} != 0")
        elif tag in CONTENT_TAGS and rans is not None and rans <= 0:
            problems.add(f"{label}: rans_payload_bytes {rans} <= 0 for content tag {tag}")
        if len(problems.items) == before:
            good += 1

    deep_note = ""
    if ctx.deep:
        deep_note = _deep_audit(ctx, fields, rows, problems)
    if problems:
        detail = problems.render()
        if deep_note:
            detail += " " + deep_note
        return FAIL, detail
    detail = (f"{good}/96 packets {len(sources)} sources x {len(tags)} tags "
              f"max_abs_error=0.0 caption_lossless={lossless}/96 "
              f"installed_bytes=frame_bytes+{ENVELOPE_BYTES} installed_bpp=8*B/{PIXELS}")
    if deep_note:
        detail += " " + deep_note
    return PASS, detail


def _deep_audit(ctx, fields, rows, problems):
    """Independent re-verification from the packet files themselves."""
    has_column = "packet_path" in fields
    found = 0
    decoded = 0
    references = 0
    for row in rows:
        source = str(row.get("source", "")).strip()
        tag = str(row.get("tag", "")).strip()
        label = f"{source}/{tag}"
        raw = str(row.get("packet_path") or "").strip() if has_column else ""
        path = resolve_packet(ctx, source, tag, raw)
        if path is None:
            if has_column:
                problems.add(f"{label}: packet file not found ({raw or 'empty packet_path'})")
            continue
        try:
            info = _verify_frame(ctx, row, path, problems, label)
        except CheckError as exc:
            problems.add(f"{label}: {exc}")
            continue
        except Exception as exc:  # noqa: BLE001
            problems.add(f"{label}: decode failed: {type(exc).__name__}: {exc}")
            continue
        found += 1
        decoded += 1 if info["decoded"] else 0
        references += 1 if info["reference"] else 0
    if has_column:
        scope = "packet_path"
    elif found:
        scope = "conventional-paths"
    else:
        return "deep=skipped(no packet_path column and no conventional packet files)"
    return f"deep={found}/96 frames decoded={decoded} reference_checked={references} scope={scope}"


def _verify_frame(ctx, row, path, problems, label):
    blob = ctx.blob(path)
    digest = ctx.sha(path)
    stored = str(row.get("a3r4_sha256") or "").strip().lower()
    if not stored:
        problems.add(f"{label}: a3r4_sha256 is empty")
    elif not SHA256_RE.fullmatch(stored):
        problems.add(f"{label}: a3r4_sha256 is not 64 lowercase hex characters")
    elif stored != digest:
        problems.add(f"{label}: a3r4_sha256 {stored[:12]}... != file SHA-256 {digest[:12]}...")

    info = parse_frame(blob)
    expected = {
        "frame_bytes": len(blob),
        "header_bytes": info["header_bytes"],
        "caption_bytes": info["caption_len"],
        "cdf_bytes": info["cdf_bytes"],
        "rans_payload_bytes": info["rans_bytes"],
        "crc32_bytes": CRC_BYTES,
        "installed_bytes": len(blob) + ENVELOPE_BYTES,
        "offset": info["offset"],
    }
    for name, want in expected.items():
        got = as_int(row.get(name))
        if got is not None and got != want:
            problems.add(f"{label}: {name} {got} != frame {want}")
    if info["offset"] == 0 and info["scale"] != 0.0:
        problems.add(f"{label}: text-only frame carries scale={info['scale']!r}")
    if info["offset"] != 0 and not (info["scale"] > 0.0 and math.isfinite(info["scale"])):
        problems.add(f"{label}: invalid scale {info['scale']!r}")
    text = canonical_caption(info)

    vector = None
    reference_checked = False
    decoded = False
    if info["offset"] == 0:
        if info["rans_bytes"] != 0:
            problems.add(f"{label}: offset=0 frame still carries {info['rans_bytes']} payload bytes")
        vector = np.zeros(COEFFICIENTS, dtype="<f4") if HAVE_NUMPY else None
    else:
        codec = load_codec(ctx)
        meta, vector = codec.decode(blob)
        decoded = True
        if int(meta.get("offset", 0)) != info["offset"]:
            problems.add(f"{label}: codec offset {meta.get('offset')} != frame {info['offset']}")
        if float(meta.get("scale", 0.0)) != info["scale"]:
            problems.add(f"{label}: codec scale differs from the frame header")
        if str(meta.get("caption", "")) != text:
            problems.add(f"{label}: codec caption differs from the frame caption")
        if (int(meta.get("width", 0)), int(meta.get("height", 0))) != (info["width"], info["height"]):
            problems.add(f"{label}: codec geometry differs from the frame header")

    if vector is not None:
        vector = np.asarray(vector)
        if vector.shape != (COEFFICIENTS,):
            problems.add(f"{label}: decoded vector shape {vector.shape} != ({COEFFICIENTS},)")
        else:
            count = int(np.count_nonzero(vector))
            got = as_int(row.get("nonzero_coefficients"))
            if got is not None and got != count:
                problems.add(f"{label}: nonzero_coefficients {got} != decoded {count}")
            if not np.all(np.isfinite(vector)):
                problems.add(f"{label}: decoded vector contains non-finite values")
        reference_path = Path(path).parent / "reference.npy"
        if reference_path.is_file():
            ctx.blob(reference_path)
            try:
                reference = np.load(reference_path, allow_pickle=False)
            except Exception as exc:  # noqa: BLE001
                problems.add(f"{label}: reference.npy unreadable: {type(exc).__name__}: {exc}")
            else:
                if reference.shape != vector.shape or not np.array_equal(reference, vector):
                    problems.add(f"{label}: decoded vector != reference.npy")
                reference_checked = True
    return {"decoded": decoded, "reference": reference_checked}


def _missing_columns(name, missing, fields):
    """Describe missing required columns, plus near-miss names to speed up a fix."""
    detail = f"{name}: missing required columns: " + ", ".join(missing)
    near = []
    for needed in missing:
        for field in fields:
            if needed in _norm(field) and field not in near:
                near.append(field)
    if near:
        detail += "; similar columns present: " + ", ".join(near[:6])
    return detail


def gate_02(ctx):
    """Budget caps and anti-degeneracy floors (handoff §2)."""
    parsed = ctx.csv(AUDIT_NAME)
    if parsed is None:
        return PENDING, f"{AUDIT_NAME} missing"
    fields, rows = parsed
    needed = ("source", "tag", "installed_bytes", "nonzero_coefficients", "offset",
              "rans_payload_bytes")
    missing = [name for name in needed if name not in fields]
    if missing:
        return FAIL, "missing required columns: " + ", ".join(missing)

    by_tag = {tag: [] for tag in TAGS}
    for row in rows:
        tag = str(row.get("tag", "")).strip()
        by_tag.setdefault(tag, []).append(row)

    problems = Problems()
    parts = []
    for tag, (cap, floor) in BUDGETS.items():
        group = by_tag.get(tag, [])
        if len(group) != 24:
            problems.add(f"{tag}: {len(group)}/24 sources")
        bad = 0
        highest = lowest = None
        for row in group:
            installed = as_int(row.get("installed_bytes"))
            nonzero = as_int(row.get("nonzero_coefficients"))
            if installed is None or nonzero is None:
                bad += 1
                continue
            highest = installed if highest is None else max(highest, installed)
            lowest = nonzero if lowest is None else min(lowest, nonzero)
            if installed > cap or nonzero < floor:
                bad += 1
        if bad:
            problems.add(f"{tag}: {bad}/{len(group)} violate <= {cap} B and >= {floor} nonzero")
        parts.append(f"{tag} {len(group) - bad}/{len(group)} <= {cap}B >= {floor}nz "
                     f"(max {highest}B, min {lowest}nz)")

    text_rows = by_tag.get("R_text", [])
    if len(text_rows) != 24:
        problems.add(f"R_text: {len(text_rows)}/24 sources")
    text_bad = 0
    for row in text_rows:
        sym_offset = as_int(row.get("offset"))
        rans = as_int(row.get("rans_payload_bytes"))
        if sym_offset != 0 or rans != 0:
            text_bad += 1
    if text_bad:
        problems.add(f"R_text: {text_bad}/{len(text_rows)} do not have offset==0 and rans_payload_bytes==0")
    parts.append(f"R_text {len(text_rows) - text_bad}/{len(text_rows)} offset=0 rans_payload_bytes=0")

    if problems:
        return FAIL, problems.render()
    return PASS, "; ".join(parts)


def gate_03(ctx):
    """a3_ultralow_points.csv: 960 rows, no missing metrics, full design coverage."""
    parsed = ctx.csv(POINTS_NAME)
    if parsed is None:
        return PENDING, f"{POINTS_NAME} missing"
    fields, rows = parsed
    needed = ("source", "style", "tag") + POINTS_METRICS
    missing = [name for name in needed if name not in fields]
    if missing:
        return FAIL, "missing required columns: " + ", ".join(missing)

    problems = Problems()
    if len(rows) != 960:
        problems.add(f"expected 960 rows, found {len(rows)}")
    missing_values = 0
    invalid_values = 0
    for index, row in enumerate(rows, start=2):
        for name in needed:
            raw = row.get(name, "")
            if is_blank(raw):
                missing_values += 1
                continue
            if name in ("source", "style", "tag"):
                continue
            if str(raw).strip().lower() in ("nan", "none", "null", "-", "na"):
                missing_values += 1
            elif as_float(raw) is None:
                invalid_values += 1
    if missing_values:
        problems.add(f"{missing_values} missing metric value(s)")
    if invalid_values:
        problems.add(f"{invalid_values} non-numeric/unbounded metric value(s)")

    keys = [(str(row.get("source", "")).strip(), str(row.get("style", "")).strip(),
             str(row.get("tag", "")).strip()) for row in rows]
    unique = set(keys)
    if len(unique) != len(keys):
        problems.add(f"duplicate (source,style,tag): {len(keys) - len(unique)} of {len(keys)}")
    sources = {source for source, _, _ in unique}
    styles = {style for _, style, _ in unique}
    tags = {tag for _, _, tag in unique}
    if len(sources) != 24:
        problems.add(f"expected 24 distinct sources, found {len(sources)}")
    if len(styles) != 10:
        problems.add(f"expected 10 distinct styles, found {len(styles)}")
    if tags != set(TAGS):
        problems.add(f"tag set {sorted(tags)} != {sorted(TAGS)}")

    if problems:
        return FAIL, problems.render()
    return PASS, (f"960/960 rows 0 missing values ({len(POINTS_METRICS)} metric columns) "
                  f"{len(sources)} sources x {len(styles)} styles x {len(tags)} tags "
                  f"{len(unique)} unique (source,style,tag)")


def gate_04(ctx):
    """Frozen official NR receipt: frozen/distinct_pids true and the two weight hashes."""
    path = ctx.path(RECEIPT_NAME)
    if not path.is_file():
        return PENDING, f"{RECEIPT_NAME} missing"
    try:
        text = ctx.blob(path).decode("utf-8")
    except UnicodeDecodeError as exc:
        return FAIL, f"{RECEIPT_NAME} is not valid UTF-8 ({exc})"
    except CheckError as exc:
        return FAIL, str(exc)
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        return FAIL, f"{RECEIPT_NAME} is not valid JSON ({exc})"

    problems = Problems()
    flags = [(path_tuple, _norm(path_tuple[-1]), value)
             for path_tuple, value in _walk_json(document)
             if isinstance(value, bool) and _norm(path_tuple[-1]) in ("frozen", "distinct_pids")]
    lowered = text.lower()
    scopes = []
    for model, alias in (("topiq_nr", "topiq"), ("liqe", "liqe")):
        scoped = [entry for entry in flags
                  if any(alias in _norm(part) for part in entry[0][:-1])]
        for key in ("frozen", "distinct_pids"):
            values = [value for _, name, value in scoped if name == key]
            scope = "scoped"
            if not values:
                values = [value for _, name, value in flags if name == key]
                scope = "global"
            if not values:
                problems.add(f"{model}: no {key} flag anywhere in the receipt")
            elif not any(values):
                problems.add(f"{model}: {key} is false (scope={scope})")
            elif scope == "global" and alias not in lowered:
                problems.add(f"{model}: only a global {key}=true and the receipt never names {alias}")
            elif scope == "scoped":
                scopes.append(scope)
    matched = 0
    for name, digest in FROZEN_SHA256.items():
        if digest in lowered:
            matched += 1
        else:
            problems.add(f"{name}: weight sha256 {digest} not found anywhere in the receipt")

    if problems:
        return FAIL, problems.render()
    scope = "scoped" if len(scopes) == 4 else "mixed"
    return PASS, (f"frozen=true distinct_pids=true for topiq_nr, liqe; "
                  f"weights {matched}/{len(FROZEN_SHA256)} sha256 matched; scope={scope}")


def _walk_json(node, path=()):
    if isinstance(node, dict):
        for key, value in node.items():
            child = path + (str(key),)
            yield child, value
            yield from _walk_json(value, child)
    elif isinstance(node, (list, tuple)):
        for index, value in enumerate(node):
            child = path + (str(index),)
            yield child, value
            yield from _walk_json(value, child)


def gate_05(ctx):
    """same-content A3R3 -> A3R4 reframe on the three smoke sources."""
    parsed = ctx.csv(REFRAME_NAME)
    if parsed is None:
        return PENDING, f"{REFRAME_NAME} missing"
    fields, rows = parsed
    needed = ("source", "tag", "max_abs_error", "saved_bytes") + REFRAME_FLAGS
    missing = [name for name in needed if name not in fields]
    if missing:
        return FAIL, "missing required columns: " + ", ".join(missing)

    problems = Problems()
    if len(rows) < 3:
        problems.add(f"expected >= 3 rows, found {len(rows)}")
    sources = {str(row.get("source", "")).strip() for row in rows}
    missing_sources = [source for source in REFRAME_SOURCES if source not in sources]
    if missing_sources:
        problems.add("missing smoke source(s): " + ", ".join(missing_sources))
    saved = []
    identical = 0
    for index, row in enumerate(rows, start=2):
        label = f"{row.get('source', '')}/{row.get('tag', '')} row{index}"
        tag = str(row.get("tag", "")).strip()
        if tag != "R015":
            problems.add(f"{label}: tag {tag!r} != 'R015'")
        error = as_float(row.get("max_abs_error"))
        if error is None or error != 0.0:
            problems.add(f"{label}: max_abs_error {row.get('max_abs_error')!r} != 0")
        flags_ok = True
        for name in REFRAME_FLAGS:
            value = as_bool(row.get(name))
            if value is None:
                problems.add(f"{label}: {name}={row.get(name)!r} is not a boolean")
                flags_ok = False
            elif not value:
                problems.add(f"{label}: {name} is false")
                flags_ok = False
        identical += 1 if flags_ok else 0
        value = as_int(row.get("saved_bytes"))
        low, high = REFRAME_SAVED_RANGE
        if value is None:
            problems.add(f"{label}: saved_bytes {row.get('saved_bytes')!r} is not an integer")
        elif not low <= value <= high:
            problems.add(f"{label}: saved_bytes {value} outside [{low}, {high}]")
        else:
            saved.append(value)

    if problems:
        return FAIL, problems.render()
    return PASS, (f"{len(rows)}/3+ rows tag=R015 sources={','.join(sorted(sources))} "
                  f"max_abs_error=0 identical={identical}/{len(rows)} "
                  f"saved_bytes={min(saved)}..{max(saved)}")


def gate_06(ctx):
    """Historical read-only protection: git status clean outside results/A6/."""
    repo = ctx.repo
    if repo is None or not (Path(repo) / ".git").exists():
        return PENDING, f"git checkout not found at {repo}"
    try:
        process = subprocess.run(["git", "-C", str(repo), "status", "--porcelain=v1", "-z"],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    except OSError as exc:
        return FAIL, f"cannot run git status ({exc})"
    if process.returncode != 0:
        detail = process.stderr.decode("utf-8", "replace").strip()
        return FAIL, f"git status failed (exit {process.returncode}): {detail[:200]}"

    allow = _git_allow(ctx)
    entries = parse_porcelain_z(process.stdout)
    if _needs_untracked_expansion(entries, allow):
        expanded = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain=v1", "-z", "--untracked-files=all"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if expanded.returncode == 0:
            entries = parse_porcelain_z(expanded.stdout)
    offenders = []
    allowed = 0
    for status, path in entries:
        if _git_allowed(path, allow):
            allowed += 1
        else:
            offenders.append((status, path))
    if offenders:
        shown = "; ".join(f"{path} ({status})" for status, path in offenders[:4])
        extra = len(offenders) - 4
        if extra > 0:
            shown += f" (+{extra} more)"
        return FAIL, f"{len(offenders)} change(s) outside {allow[0]}: {shown}"
    return PASS, f"0 changes outside results/A6/ ({allowed} allowed path(s))"


def _needs_untracked_expansion(entries, allow):
    """True when git collapsed an untracked ancestor of an allowed prefix.

    ``git status`` reports a fully untracked directory as one entry (``?? results/``).
    If that directory is an ancestor of an allow-listed prefix, re-run with
    ``--untracked-files=all`` so the decision is made per file instead of per tree.
    """
    for status, path in entries:
        if not status.startswith("??"):
            continue
        candidate = str(path).replace("\\", "/")
        for prefix in allow:
            if prefix.endswith("/") and prefix != candidate and prefix.startswith(candidate):
                return True
    return False


def _git_allow(ctx):
    allow = ["results/A6/"]
    for entry in ctx.git_allow:
        text = str(entry).strip().replace("\\", "/")
        while text.startswith("./"):
            text = text[2:]
        if text and text not in allow:
            allow.append(text)
    return allow


def _git_allowed(path, allow):
    candidate = str(path).replace("\\", "/")
    while candidate.startswith("./"):
        candidate = candidate[2:]
    for prefix in allow:
        if prefix.endswith("/"):
            if candidate.startswith(prefix):
                return True
        elif candidate == prefix or candidate.startswith(prefix + "/"):
            return True
    return False


def gate_07(ctx):
    """12-rate summary sanity: 12 rows, 240 images each, monotone bpp, exact tag set."""
    parsed = ctx.csv(SUMMARY_NAME)
    if parsed is None:
        return PENDING, f"{SUMMARY_NAME} missing"
    fields, rows = parsed
    missing = [name for name in ("tag", "images", "installed_bpp_mean") if name not in fields]
    if missing:
        return FAIL, "missing required columns: " + ", ".join(missing)

    problems = Problems()
    if len(rows) != 12:
        problems.add(f"expected 12 rows, found {len(rows)}")
    tags = [str(row.get("tag", "")).strip() for row in rows]
    if set(tags) != set(SUMMARY_TAGS) or len(set(tags)) != len(tags):
        problems.add(f"tag set {sorted(set(tags))} != the 12 required tags")
    images_bad = sum(1 for row in rows if as_int(row.get("images")) != 240)
    if images_bad:
        problems.add(f"images != 240 on {images_bad}/{len(rows)} rows")

    ladder = {tag: index for index, tag in enumerate(SUMMARY_TAGS)}
    ordered = sorted((row for row in rows if str(row.get("tag", "")).strip() in ladder),
                     key=lambda row: ladder[str(row.get("tag", "")).strip()])
    values = []
    for row in ordered:
        value = as_float(row.get("installed_bpp_mean"))
        if value is None:
            problems.add(f"{row.get('tag')}: installed_bpp_mean is not a finite number")
        else:
            values.append(value)
    for index in range(1, len(values)):
        if values[index] < values[index - 1]:
            problems.add(f"installed_bpp_mean decreases at ladder position {index} "
                         f"({values[index - 1]:.6f} -> {values[index]:.6f})")

    if problems:
        return FAIL, problems.render()
    return PASS, (f"12 rows images=240 tags={len(set(tags))} "
                  f"installed_bpp_mean monotone {min(values):.6f}..{max(values):.6f}")


def gate_08(ctx):
    """Paired gains: four required dino_mix contrasts, finite CI containment, n_pairs=240."""
    parsed = ctx.csv(PAIRED_NAME)
    if parsed is None:
        return PENDING, f"{PAIRED_NAME} missing"
    fields, rows = parsed
    columns = {
        "contrast": _find_col(fields, ("contrast", "contrasts", "comparison", "pair", "contrast_name")),
        "metric": _find_col(fields, ("metric", "metric_name", "measure")),
        "delta": _find_col(fields, ("delta", "mean_delta", "gain", "mean_gain", "diff")),
        "low": _find_col(fields, ("ci95_low", "ci_low", "ci_low95", "ci95low", "low95")),
        "high": _find_col(fields, ("ci95_high", "ci_high", "ci_high95", "ci95high", "high95")),
        "n_pairs": _find_col(fields, ("n_pairs", "npairs", "pairs", "n_pair")),
    }
    missing = [role for role, column in columns.items() if column is None]
    if missing:
        return FAIL, "missing required columns (by role): " + ", ".join(missing)

    problems = Problems()
    matched = 0
    covered = []
    for wanted in CONTRASTS:
        candidates = [row for row in rows
                      if _contrast_tokens(row.get(columns["contrast"], "")) == wanted
                      and _is_dino_mix(row.get(columns["metric"], ""))]
        if not candidates:
            problems.add(f"missing contrast {wanted[0]}-{wanted[1]} for metric dino_mix")
            continue
        matched += 1
        for row in candidates:
            delta = as_float(row.get(columns["delta"]))
            low = as_float(row.get(columns["low"]))
            high = as_float(row.get(columns["high"]))
            pairs = as_int(row.get(columns["n_pairs"]))
            tag = f"{wanted[0]}-{wanted[1]}"
            if delta is None or low is None or high is None:
                problems.add(f"{tag}: delta/ci95 bounds are not finite numbers")
                continue
            if low > delta or delta > high:
                problems.add(f"{tag}: ci95_low {low!r} <= delta {delta!r} <= ci95_high {high!r} violated")
            if pairs != 240:
                problems.add(f"{tag}: n_pairs {row.get(columns['n_pairs'])!r} != 240")
        covered.append(f"{wanted[0]}-{wanted[1]}")

    if problems:
        return FAIL, problems.render()
    return PASS, f"{matched}/4 contrasts dino_mix n_pairs=240 ci containment 4/4 ({', '.join(covered)})"


def _find_col(fields, aliases):
    index = {_norm(field): field for field in fields}
    for alias in aliases:
        if alias in index:
            return index[alias]
    return None


def _is_dino_mix(value):
    text = _norm(value)
    return text == "dino_mix" or text.startswith("dino_mix_")


def gate_09(ctx):
    """Figures exist, exceed 50 KiB, and the PNGs decode at >= 1200x900."""
    missing = [name for name in FIGURES if not ctx.path(name).is_file()]
    if missing:
        return PENDING, "missing figure(s): " + ", ".join(missing)
    problems = Problems()
    png_sizes = []
    pdf_bytes = []
    for name in FIGURES:
        data = ctx.blob(ctx.path(name))
        size = len(data)
        if size <= FIGURE_MIN_BYTES:
            problems.add(f"{name} is {size} B (must exceed {FIGURE_MIN_BYTES} B)")
        if name.lower().endswith(".png"):
            if not HAVE_PIL:
                problems.add("Pillow is not available to decode the PNG figures")
                continue
            try:
                with Image.open(io.BytesIO(data)) as image:
                    image.load()
                    fmt, dims = image.format, image.size
            except Exception as exc:  # noqa: BLE001
                problems.add(f"{name}: PNG decode failed: {type(exc).__name__}: {exc}")
                continue
            if fmt != "PNG":
                problems.add(f"{name}: format {fmt!r} != PNG")
            if dims[0] < FIGURE_MIN_SIZE[0] or dims[1] < FIGURE_MIN_SIZE[1]:
                problems.add(f"{name}: {dims[0]}x{dims[1]} below {FIGURE_MIN_SIZE[0]}x{FIGURE_MIN_SIZE[1]}")
            else:
                png_sizes.append(f"{dims[0]}x{dims[1]}")
        else:
            pdf_bytes.append(size)

    if problems:
        return FAIL, problems.render()
    return PASS, (f"{len(FIGURES)}/{len(FIGURES)} figures > {FIGURE_MIN_BYTES} B; "
                  f"png {'/'.join(png_sizes)}; pdf {max(pdf_bytes)} B")


def gate_10(ctx):
    """Deliverable inventory: seven files plus three scripts, all non-empty."""
    total = len(INVENTORY) + len(SCRIPTS)
    present = 0
    missing = []
    empty = []
    for name in INVENTORY:
        path = ctx.path(name)
        if not path.is_file():
            if name == LOG_NAME and ctx.log_path is not None:
                try:
                    same = Path(ctx.log_path).resolve() == path.resolve()
                except OSError:
                    same = False
                if same:
                    present += 1
                    continue
            missing.append(name)
            continue
        try:
            size = path.stat().st_size if name == LOG_NAME else len(ctx.blob(path))
        except OSError as exc:
            empty.append(f"{name} (cannot stat: {exc})")
            continue
        if size <= 0:
            empty.append(name)
        else:
            present += 1
    for name in SCRIPTS:
        path = ctx.path(name)
        if not path.is_file():
            missing.append(name)
            continue
        try:
            size = len(ctx.blob(path))
        except CheckError as exc:
            empty.append(f"{name} ({exc})")
            continue
        if size <= 0:
            empty.append(name)
        else:
            present += 1

    if missing:
        return PENDING, (f"{present}/{total} present; missing: " + ", ".join(missing))
    if empty:
        return FAIL, f"{present}/{total} non-empty; empty or unreadable: " + ", ".join(empty)
    return PASS, f"{present}/{total} required files present and non-empty"


GATES = (
    (1, "packet_audit_a3r4.csv", gate_01),
    (2, "budget", gate_02),
    (3, "a3_ultralow_points.csv", gate_03),
    (4, "official_nr_receipt.json", gate_04),
    (5, "phase0_reframe_check.csv", gate_05),
    (6, "git-history", gate_06),
    (7, "summary_12rate_full_spectrum.csv", gate_07),
    (8, "paired_gains_ultralow.csv", gate_08),
    (9, "figures", gate_09),
    (10, "inventory", gate_10),
)


# ------------------------------------------------------------------------------- runner
def evaluate(ctx):
    results = []
    for number, name, function in GATES:
        try:
            status, detail = function(ctx)
        except CheckError as exc:
            status, detail = FAIL, str(exc)
        except Exception as exc:  # noqa: BLE001 - malformed data must never escape
            status, detail = FAIL, f"internal error: {type(exc).__name__}: {exc}"
        if status not in (PASS, FAIL, PENDING):
            status, detail = FAIL, f"invalid status {status!r}"
        results.append((number, name, status, str(detail)))
    return results


def exit_code(results, strict):
    failures = sum(1 for _, _, status, _ in results if status == FAIL)
    pending = sum(1 for _, _, status, _ in results if status == PENDING)
    if failures:
        return 1
    if pending:
        return 1 if strict else 2
    return 0


def render(ctx, results, strict):
    lines = ["A6 ULTRALOW ACCEPTANCE VERIFICATION",
             f"DELIVERY {ctx.delivery.name}",
             f"OPTIONS strict={int(bool(strict))} deep={int(bool(ctx.deep))}"]
    for number, name, status, detail in results:
        line = f"{status} gate-{number} {name}"
        if detail:
            line += " " + detail
        lines.append(line.rstrip())
    failures = sum(1 for _, _, status, _ in results if status == FAIL)
    pending = sum(1 for _, _, status, _ in results if status == PENDING)
    passed = sum(1 for _, _, status, _ in results if status == PASS)
    lines.append(f"SUMMARY pass={passed} fail={failures} pending={pending}")
    lines.append("ARTIFACTS")
    for label in sorted(ctx.artifacts):
        lines.append(f"{ctx.artifacts[label]}  {label}")
    return "\n".join(lines) + "\n"


def prewrite_log(ctx, strict):
    """Write the fixed header first so gate 10 can see verification.log exists."""
    if ctx.log_path is None:
        return
    text = "\n".join(line.format(delivery=ctx.delivery.name, strict=int(bool(strict)),
                                 deep=int(bool(ctx.deep))) for line in HEADER_LINES) + "\n"
    try:
        ctx.log_path.write_text(text, encoding="utf-8")
    except OSError:
        try:
            print(f"warning: cannot pre-write {ctx.log_path}", file=sys.stderr)
        except OSError:
            pass


def run_delivery(args):
    delivery = Path(args.delivery)
    if not delivery.is_dir():
        print(f"error: delivery directory {delivery} does not exist", file=sys.stderr)
        return 3
    log_path = Path(args.log) if args.log else delivery / LOG_NAME
    ctx = Ctx(delivery=delivery, repo=Path(args.repo) if args.repo else None,
              deep=args.deep, git_allow=args.git_allow, log_path=log_path)
    prewrite_log(ctx, args.strict)
    results = evaluate(ctx)
    text = render(ctx, results, args.strict)
    try:
        log_path.write_text(text, encoding="utf-8")
    except OSError as exc:
        print(f"error: cannot write log {log_path}: {exc}", file=sys.stderr)
        sys.stdout.write(text)
        return 3
    sys.stdout.write(text)
    return exit_code(results, args.strict)


# ----------------------------------------------------------------------------- self-test
SOURCES = tuple(f"kodim{index:02d}" for index in range(1, 25))
STYLES = ("Vector", "Pop_Art", "LEGO", "Line", "Poly", "Origami", "Oil_Painting",
          "3D_Chibi", "Rick_Morty", "Ghibli")
AUDIT_LAYOUT = {
    "R_text": dict(caption=74, cdf=0, rans=0, offset=0, nonzero=0, scale=0.0),
    "R005": dict(caption=78, cdf=6, rans=118, offset=-1, nonzero=40, scale=0.021),
    "R0075": dict(caption=80, cdf=6, rans=245, offset=-1, nonzero=120, scale=0.011),
    "R010": dict(caption=84, cdf=6, rans=358, offset=-1, nonzero=240, scale=0.0075),
}
SUMMARY_BPP = (0.00226, 0.00480, 0.00735, 0.00989, 0.01493, 0.01999,
               0.03490, 0.05490, 0.07990, 0.11990, 0.15990, 0.21990)
CONTRAST_LABELS = {
    ("R005", "R_TEXT"): "R005-R_text",
    ("R0075", "R005"): "R0075-R005",
    ("R010", "R0075"): "R010-R0075",
    ("R010", "R015"): "R010(A3R4)-R015(A3R3)",
}


def audit_row(source, tag):
    layout = AUDIT_LAYOUT[tag]
    frame = 20 + layout["caption"] + layout["cdf"] + layout["rans"] + 4
    installed = frame + ENVELOPE_BYTES
    return {
        "source": source, "tag": tag,
        "frame_bytes": frame, "installed_bytes": installed,
        "installed_bpp": 8 * installed / PIXELS,
        "header_bytes": 20, "caption_bytes": layout["caption"], "cdf_bytes": layout["cdf"],
        "rans_payload_bytes": layout["rans"], "crc32_bytes": 4,
        "nonzero_coefficients": layout["nonzero"], "max_abs_error": 0.0,
        "caption_lossless": "true", "a3r4_sha256": "0" * 64, "offset": layout["offset"],
    }


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fields})


def _png_bytes(width, height, seed=7):
    rng = np.random.default_rng(seed)
    array = rng.integers(0, 256, size=(height, width, 3), dtype="uint8")
    buffer = io.BytesIO()
    Image.fromarray(array, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def build_good_delivery(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    audit_rows = [audit_row(source, tag) for source in SOURCES for tag in TAGS]
    write_csv(root / AUDIT_NAME, AUDIT_REQUIRED, audit_rows)

    point_fields = ("id", "source", "style", "tag") + POINTS_METRICS
    point_rows = []
    counter = 0
    for source in SOURCES:
        for tag in TAGS:
            for style in STYLES:
                counter += 1
                row = {"id": f"{source}-{tag}/{style}", "source": source, "style": style, "tag": tag}
                for index, metric in enumerate(POINTS_METRICS):
                    row[metric] = round(0.05 + 0.001 * (counter % 900) + 0.01 * index, 6)
                point_rows.append(row)
    write_csv(root / POINTS_NAME, point_fields, point_rows)

    receipt = {
        "phase": "A6",
        "frozen": True,
        "distinct_pids": True,
        "models": {
            "official_topiq_nr": {
                "frozen": True,
                "distinct_pids": True,
                "backbone_sha256": FROZEN_SHA256["official_topiq_nr"],
                "pid": 111,
            },
            "official_liqe": {
                "frozen": True,
                "distinct_pids": True,
                "weight_sha256": "a" * 64,
                "pid": 222,
            },
            "nr_r03_style": {
                "frozen": True,
                "weight_sha256": FROZEN_SHA256["nr_r03_style"],
            },
        },
    }
    (root / RECEIPT_NAME).write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    reframe_fields = ("source", "tag", "max_abs_error", "saved_bytes") + REFRAME_FLAGS
    reframe_rows = [{"source": source, "tag": "R015", "max_abs_error": 0.0,
                     "saved_bytes": 228 + index, "payload_identical": "true",
                     "cdf_identical": "true", "caption_identical": "true",
                     "metadata_identical": "true"}
                    for index, source in enumerate(REFRAME_SOURCES)]
    write_csv(root / REFRAME_NAME, reframe_fields, reframe_rows)

    summary_rows = [{"tag": tag, "budget": index, "images": 240,
                     "installed_bpp_mean": value} for index, (tag, value)
                    in enumerate(zip(SUMMARY_TAGS, SUMMARY_BPP))]
    write_csv(root / SUMMARY_NAME, ("tag", "budget", "images", "installed_bpp_mean"), summary_rows)

    paired_fields = ("contrast", "metric", "delta", "ci95_low", "ci95_high", "n_pairs")
    paired_rows = []
    for index, wanted in enumerate(CONTRASTS):
        delta = 0.02 + 0.003 * index
        paired_rows.append({"contrast": CONTRAST_LABELS[wanted], "metric": "dino_mix",
                            "delta": delta, "ci95_low": delta - 0.004,
                            "ci95_high": delta + 0.004, "n_pairs": 240})
    write_csv(root / PAIRED_NAME, paired_fields, paired_rows)

    frontier_fields = ("codec", "setting", "metric", "mean_bpp", "mean", "ci95_low", "ci95_high")
    frontier_rows = [{"codec": "A3R4", "setting": tag, "metric": "dino_mix",
                      "mean_bpp": value, "mean": 0.4, "ci95_low": 0.38, "ci95_high": 0.42}
                     for tag, value in zip(SUMMARY_TAGS, SUMMARY_BPP)]
    write_csv(root / FRONTIERS_NAME, frontier_fields, frontier_rows)

    (root / FIGURES[0]).write_bytes(_png_bytes(1300, 1000, seed=11))
    (root / FIGURES[1]).write_bytes(b"%PDF-1.4\n%" + b"0" * 60000 + b"\n%%EOF\n")
    (root / FIGURES[2]).write_bytes(_png_bytes(1300, 1000, seed=12))

    (root / "README.md").write_text("# A6 ultralow delivery\n\nSynthetic self-test fixture.\n",
                                    encoding="utf-8")
    (root / "codec_a3r4.py").write_text("MAGIC = b'A3R4'\n", encoding="utf-8")
    (root / "run_ultralow.py").write_text("print('run')\n", encoding="utf-8")
    (root / "evaluate_ultralow.py").write_text("print('evaluate')\n", encoding="utf-8")


def build_repo(path, dirty=False):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    (path / "docs").mkdir(exist_ok=True)
    (path / "docs" / "plan.md").write_text("phase plan\n", encoding="utf-8")
    (path / "results" / "A6" / "ultralow-under-015").mkdir(parents=True, exist_ok=True)
    (path / "results" / "A6" / "ultralow-under-015" / "note.txt").write_text("delivery\n",
                                                                            encoding="utf-8")

    def run(*arguments):
        process = subprocess.run(["git", "-C", str(path), *arguments],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if process.returncode != 0:
            raise RuntimeError(f"git {' '.join(arguments)} failed: "
                               f"{process.stderr.decode('utf-8', 'replace')[:300]}")

    run("init", "-q")
    run("add", "docs/plan.md")
    run("-c", "user.name=a6-selftest", "-c", "user.email=a6@example.invalid",
        "commit", "-q", "-m", "fixture")
    if dirty:
        with (path / "docs" / "plan.md").open("a", encoding="utf-8") as handle:
            handle.write("dirty edit outside results/A6\n")
    return path


def _edit_csv(path, mutate):
    path = Path(path)
    fields, rows = read_csv(path.name, path.read_bytes())
    mutate(fields, rows)
    write_csv(path, fields, rows)


def _text_frame(caption, width=768, height=512):
    body, flags = encode_caption(caption)
    head = struct.pack("<4sBHHdbbB", MAGIC, PROFILE_ID, width, height, 0.0, 0, flags, len(body))
    data = head + body
    return data + struct.pack("<I", zlib.crc32(data) & 0xFFFFFFFF), body, flags


def mutate_gate1(root):
    def mutate(fields, rows):
        for row in rows:
            if row["tag"] == "R005":
                row["installed_bpp"] = float(row["installed_bpp"]) + 1e-9
                return
        raise RuntimeError("no R005 row to corrupt")
    _edit_csv(Path(root) / AUDIT_NAME, mutate)


def mutate_gate2(root):
    def mutate(fields, rows):
        for row in rows:
            if row["tag"] == "R005":
                row["nonzero_coefficients"] = 5
                return
        raise RuntimeError("no R005 row to corrupt")
    _edit_csv(Path(root) / AUDIT_NAME, mutate)


def mutate_gate3(root):
    def mutate(fields, rows):
        rows.pop()
    _edit_csv(Path(root) / POINTS_NAME, mutate)


def mutate_gate4(root):
    path = Path(root) / RECEIPT_NAME
    document = json.loads(path.read_text(encoding="utf-8"))
    document["models"]["official_topiq_nr"]["frozen"] = False
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")


def mutate_gate5(root):
    def mutate(fields, rows):
        rows[0]["saved_bytes"] = 400
    _edit_csv(Path(root) / REFRAME_NAME, mutate)


def mutate_gate7(root):
    def mutate(fields, rows):
        rows[0]["images"] = 239
    _edit_csv(Path(root) / SUMMARY_NAME, mutate)


def mutate_gate8(root):
    def mutate(fields, rows):
        rows[0]["n_pairs"] = 100
    _edit_csv(Path(root) / PAIRED_NAME, mutate)


def mutate_gate9(root):
    buffer = io.BytesIO()
    Image.fromarray(np.zeros((100, 100, 3), dtype="uint8"), mode="RGB").save(buffer, format="PNG")
    (Path(root) / FIGURES[0]).write_bytes(buffer.getvalue())


def mutate_gate10(root):
    (Path(root) / "README.md").write_bytes(b"")


def build_deep_mismatch_fixture(root):
    """Audit says content packets, but the files on disk are text-only frames."""
    root = Path(root)
    build_good_delivery(root)
    packets = root / "packets"
    packets.mkdir(exist_ok=True)
    paths = {}
    for source in SOURCES:
        for tag in TAGS:
            frame, _, _ = _text_frame(f"caption for {source} {tag}")
            path = packets / f"{source}-{tag}.a3r4"
            path.write_bytes(frame)
            paths[(source, tag)] = f"packets/{source}-{tag}.a3r4"

    def mutate(fields, rows):
        for row in rows:
            row["packet_path"] = paths[(row["source"], row["tag"])]
    _edit_csv(root / AUDIT_NAME, mutate)


def build_deep_real_fixture(root, codec_path):
    """Build 96 real rANS frames with the delivered codec and a matching audit."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(codec_path, root / "codec_a3r4.py")
    spec = importlib.util.spec_from_file_location("a6_selftest_codec", root / "codec_a3r4.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.initialize()
    rng = np.random.default_rng(20261208)
    codes = np.zeros(COEFFICIENTS, dtype="int64")
    chosen = rng.choice(COEFFICIENTS, size=48, replace=False)
    codes[chosen] = rng.integers(-1, 2, size=48)
    pmf = np.abs(rng.normal(0, 0.35, 4)) + 1e-3
    pmf = pmf / pmf.sum()
    cdf = module.CXX.pmf_to_quantized_cdf(pmf.tolist(), 16)
    scale = 0.0123456789012345
    offset = -1
    rows = []
    for source in SOURCES:
        for tag in TAGS:
            folder = root / "fit" / f"{source}-{tag}"
            folder.mkdir(parents=True, exist_ok=True)
            caption = f"{source} {tag} synthetic caption for deep verification."
            meta = dict(module.PROFILES[1], size=COEFFICIENTS, bits=32, width=768, height=512,
                        source_width=768, source_height=512, scale=scale, offset=offset,
                        caption=caption)
            if tag == "R_text":
                frame = module.pack_text(meta)
                reference = np.zeros(COEFFICIENTS, dtype="<f4")
            else:
                frame = module.pack(meta, codes, scale, cdf, offset)
                reference = (codes.astype("float64") * scale).astype("<f4")
            (folder / "content.bin").write_bytes(frame)
            np.save(folder / "reference.npy", reference, allow_pickle=False)
            parts = module.segments(frame)
            rows.append({
                "source": source, "tag": tag, "frame_bytes": parts["frame_bytes"],
                "installed_bytes": parts["installed_bytes"],
                "installed_bpp": 8 * parts["installed_bytes"] / PIXELS,
                "header_bytes": parts["header_bytes"], "caption_bytes": parts["caption_bytes"],
                "cdf_bytes": parts["cdf_bytes"], "rans_payload_bytes": parts["rans_payload_bytes"],
                "crc32_bytes": parts["crc32_bytes"],
                "nonzero_coefficients": int(np.count_nonzero(reference)),
                "max_abs_error": 0.0, "caption_lossless": "true",
                "a3r4_sha256": hashlib.sha256(frame).hexdigest(), "offset": parts["offset"],
            })
    write_csv(root / AUDIT_NAME, AUDIT_REQUIRED, rows)


def _run_checker(delivery, log, repo, extra=()):
    command = [sys.executable, str(Path(__file__).resolve()), "--delivery", str(delivery),
               "--log", str(log), "--repo", str(repo), *extra]
    process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, check=False)
    log_text = ""
    if Path(log).is_file():
        log_text = Path(log).read_text(encoding="utf-8")
    return process.returncode, process.stdout, process.stderr, log_text


GATE_LINE_RE = re.compile(r"^(PASS|FAIL|PENDING) gate-(\d+) (\S+)(?: (.*))?$")


def parse_log(text):
    gates = {}
    for line in text.splitlines():
        match = GATE_LINE_RE.match(line)
        if match:
            gates[int(match.group(2))] = (match.group(1), match.group(4) or "")
    return gates


def _describe(gates):
    return " ".join(f"g{number}={status}" for number, (status, _) in sorted(gates.items()))


class SelfTest:
    def __init__(self):
        self.cases = 0
        self.failures = 0

    def check(self, name, condition, detail):
        self.cases += 1
        status = "ok  " if condition else "FAIL"
        print(f"SELFTEST {status} case={name} {detail}")
        if not condition:
            self.failures += 1
        return condition


def run_self_test(root, repo_hint=Path("/root/repo")):
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    suite = SelfTest()
    if not HAVE_NUMPY:
        print("SELFTEST FAIL case=bootstrap reason=numpy is required to build fixtures")
        return 1
    if not HAVE_PIL:
        print("SELFTEST FAIL case=bootstrap reason=Pillow is required to build PNG fixtures")
        return 1

    repo = build_repo(root / "repo")
    dirty_repo = build_repo(root / "repo-dirty", dirty=True)
    good = root / "good"
    build_good_delivery(good)

    code, _, stderr, log = _run_checker(good, good / LOG_NAME, repo)
    gates = parse_log(log)
    passed = (code == 0 and len(gates) == 10 and all(status == PASS for status, _ in gates.values())
              and "SUMMARY pass=10 fail=0 pending=0" in log)
    suite.check("good", passed, f"exit={code} {_describe(gates)}")
    first_log = log.encode("utf-8")

    code2, _, _, log2 = _run_checker(good, good / LOG_NAME, repo)
    deterministic = (log2.encode("utf-8") == first_log)
    suite.check("deterministic", deterministic and code2 == 0,
                f"sha256={hashlib.sha256(first_log).hexdigest()[:16]} "
                f"repeat_sha256={hashlib.sha256(log2.encode('utf-8')).hexdigest()[:16]}")
    artifacts = [line for line in log.splitlines() if re.match(r"^[0-9a-f]{64}  ", line)]
    suite.check("artifacts", len(artifacts) >= 8, f"{len(artifacts)} sha256 artifact lines")

    mutations = (
        ("gate1-bad-bpp", mutate_gate1, 1),
        ("gate2-degenerate", mutate_gate2, 2),
        ("gate3-row-count", mutate_gate3, 3),
        ("gate4-unfrozen", mutate_gate4, 4),
        ("gate5-bad-savings", mutate_gate5, 5),
        ("gate7-wrong-images", mutate_gate7, 7),
        ("gate8-bad-pairs", mutate_gate8, 8),
        ("gate9-small-png", mutate_gate9, 9),
        ("gate10-missing-readme", mutate_gate10, 10),
    )
    for name, mutate, target in mutations:
        directory = root / f"broken-{target}"
        shutil.copytree(good, directory)
        mutate(directory)
        code, _, _, text = _run_checker(directory, directory / LOG_NAME, repo)
        gates = parse_log(text)
        statuses = {number: status for number, (status, _) in gates.items()}
        others = [number for number in statuses if number != target]
        good_target = statuses.get(target) == FAIL
        others_pass = all(statuses[number] == PASS for number in others)
        detail = _describe(gates)
        suite.check(name, good_target and others_pass and code == 1,
                    f"exit={code} target=g{target}:{statuses.get(target)} {detail}")

    dirty = root / "broken-6"
    shutil.copytree(good, dirty)
    code, _, _, text = _run_checker(dirty, dirty / LOG_NAME, dirty_repo)
    gates = parse_log(text)
    statuses = {number: status for number, (status, _) in gates.items()}
    suite.check("gate6-dirty-history",
                statuses.get(6) == FAIL and code == 1
                and all(status == PASS for number, status in statuses.items() if number != 6),
                f"exit={code} {_describe(gates)}")

    pending_dir = root / "pending"
    pending_dir.mkdir()
    code, _, _, text = _run_checker(pending_dir, pending_dir / LOG_NAME, repo)
    gates = parse_log(text)
    statuses = {number: status for number, (status, _) in gates.items()}
    suite.check("pending-partial",
                code == 2 and statuses.get(6) == PASS
                and sum(1 for status in statuses.values() if status == PENDING) == 9,
                f"exit={code} {_describe(gates)}")

    code, _, _, text = _run_checker(pending_dir, pending_dir / LOG_NAME, repo, ("--strict",))
    gates = parse_log(text)
    suite.check("strict-pending", code == 1 and "fail=0" in text,
                f"exit={code} pending={sum(1 for status, _ in gates.values() if status == PENDING)}")

    deep_bad = root / "deep-mismatch"
    build_deep_mismatch_fixture(deep_bad)
    code, _, _, text = _run_checker(deep_bad, deep_bad / LOG_NAME, repo, ("--deep",))
    gates = parse_log(text)
    detail = gates.get(1, ("", ""))[1]
    suite.check("deep-mismatch",
                gates.get(1, ("", ""))[0] == FAIL and "deep=" in detail and "!= frame" in detail,
                f"exit={code} g1={gates.get(1, ('missing', ''))[0]} detail={detail[:110]}")

    codec_path = Path(repo_hint) / "results" / "A6" / "ultralow-under-015" / "codec_a3r4.py"
    if codec_path.is_file():
        real = root / "deep-real"
        try:
            build_deep_real_fixture(real, codec_path)
        except Exception as exc:  # noqa: BLE001 - backend may be absent off-box
            suite.check("deep-real", False,
                        f"fixture build failed: {type(exc).__name__}: {exc}")
        else:
            code, _, _, text = _run_checker(real, real / LOG_NAME, repo, ("--deep",))
            gates = parse_log(text)
            status, detail = gates.get(1, ("missing", ""))
            suite.check("deep-real", status == PASS and "deep=96/96" in detail,
                        f"exit={code} g1={status} detail={detail[:110]}")
            suite.check("no-bytecode-writes", not (real / "__pycache__").exists(),
                        "checker import left no __pycache__ in the delivery")
    else:
        print("SELFTEST skip case=deep-real reason=delivery codec_a3r4.py not present in the repo")

    print(f"SELFTEST SUMMARY cases={suite.cases} failed={suite.failures}")
    return 0 if suite.failures == 0 else 1


# ---------------------------------------------------------------------------------- CLI
def build_parser():
    parser = argparse.ArgumentParser(
        prog="verify_a6.py",
        description="A6 ultra-low-rate acceptance-gate verifier (CPU only).",
    )
    parser.add_argument("--delivery", type=Path,
                        help="delivery directory, e.g. results/A6/ultralow-under-015")
    parser.add_argument("--log", type=Path,
                        help="verification.log path (default: <delivery>/verification.log)")
    parser.add_argument("--repo", type=Path, default=Path("/root/repo"),
                        help="git checkout used by gate 6 (default: /root/repo)")
    parser.add_argument("--strict", action="store_true",
                        help="treat PENDING like FAIL for the exit code")
    parser.add_argument("--deep", action="store_true",
                        help="re-verify every packet from its file with the delivered codec")
    parser.add_argument("--git-allow", action="append", default=[], metavar="PREFIX",
                        help="extra repo-relative prefix gate 6 may treat as read-only noise "
                             "(repeatable; results/A6/ is always allowed)")
    parser.add_argument("--self-test", action="store_true",
                        help="build synthetic deliveries under /tmp and prove each gate fails")
    parser.add_argument("--self-test-root", type=Path, default=Path("/tmp/a6_selftest"),
                        help="scratch directory for --self-test (default: /tmp/a6_selftest)")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test(args.self_test_root, args.repo)
    if args.delivery is None:
        parser.error("--delivery is required unless --self-test is used")
    return run_delivery(args)


if __name__ == "__main__":
    sys.exit(main())
