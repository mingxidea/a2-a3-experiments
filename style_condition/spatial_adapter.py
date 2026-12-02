"""A versioned spatial image decoder with sender-fitted Q8 coefficients.

The transmitted content anchor is a conventional WebP image. At the sender,
a ridge fit estimates a residual from an aligned target using the reconstructed
anchor. At the receiver, the same spatial basis maps the received coefficients
to a residual. This decoder has no Qwen or UniLoRA dependency.
"""

from dataclasses import dataclass
import hashlib
import io
import math
import os
from pathlib import Path
import struct

import cv2
import numpy as np
from PIL import Image


MAGIC = b"SA1\0"
HEADER = struct.Struct("<4sIII")
CHECKSUM_BYTES = 32
MAX_PIXELS = 8_388_608
MAX_ANCHOR_BYTES = 16 * 1024 * 1024
Q8_STEP = 1 / 64
_LUMA_KNOTS = (0.18, 0.35, 0.5, 0.67, 0.83)
_SMOOTH_RADII = (1.2, 3.5, 9.0)
_BLOCK_SIZES = (2, 4, 8, 12, 16)
_TRIANGLE_SIZES = (18, 24, 32)
_DOT_RADII = (1.0, 1.8, 2.4, 2.9)
_THRESHOLDS = (0.2, 0.35, 0.5, 0.65, 0.8)
_HUE_BINS = 12
FEATURE_COUNT = (
    4 + len(_LUMA_KNOTS) + len(_THRESHOLDS) + 6
    + 3 + _HUE_BINS + 2
    + 4 * len(_SMOOTH_RADII) + 12
    + 3 * len(_BLOCK_SIZES) + 6 + 3 * len(_TRIANGLE_SIZES)
    + 3 * len(_DOT_RADII) + 16
)
VECTOR_BYTES = 3 * FEATURE_COUNT
PACKET_OVERHEAD = HEADER.size + CHECKSUM_BYTES + VECTOR_BYTES


def _rgb(image):
    if isinstance(image, (str, os.PathLike)):
        with Image.open(image) as opened:
            return opened.convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Expected a PIL image, path, or H×W×3 uint8 RGB array")
    return Image.fromarray(array)


def _validate_size(size):
    width, height = size
    if not 0 < width * height <= MAX_PIXELS or min(size) < 1 or max(size) > 16_383:
        raise ValueError("Unsupported image dimensions")


def _encode_webp(image, quality):
    with io.BytesIO() as stream:
        image.save(stream, format="WEBP", quality=quality, method=3)
        return stream.getvalue()


def _budgeted_webp(image, max_bytes, quality):
    full = _encode_webp(image, quality)
    if max_bytes is None or len(full) <= max_bytes:
        return full

    # First trade quality at the native dimensions. If the quality floor is
    # still too large, use an aspect-ratio-preserving reduction at that floor.
    quality_floor = min(quality, 36)
    floor = _encode_webp(image, quality_floor) if quality_floor != quality else full
    if len(floor) <= max_bytes:
        lo, hi = quality_floor, quality
        while hi - lo > 1:
            mid = (lo + hi) // 2
            trial = _encode_webp(image, mid)
            if len(trial) <= max_bytes:
                lo, floor = mid, trial
            else:
                hi = mid
        return floor

    width, height = image.size
    hi = max(width, height)
    lo = 0
    smallest = _encode_webp(image.resize((1, 1), Image.Resampling.BOX), quality_floor)
    best = smallest
    if len(smallest) > max_bytes or hi == 1:
        return smallest
    length = max(1, min(hi - 1, round(hi * math.sqrt(max_bytes / len(floor)))))
    for _ in range(9):
        scale = length / max(image.size)
        size = max(1, round(width * scale)), max(1, round(height * scale))
        trial = _encode_webp(image.resize(size, Image.Resampling.LANCZOS), quality_floor)
        if len(trial) <= max_bytes:
            lo, best = length, trial
        else:
            hi = length
        if hi - lo <= 1:
            break
        length = (lo + hi) // 2
    return best


def _open_webp(data):
    opened = Image.open(io.BytesIO(data), formats=("WEBP",))
    try:
        _validate_size(opened.size)
        if getattr(opened, "n_frames", 1) != 1 or opened.mode != "RGB":
            raise ValueError("Expected a single RGB WebP anchor")
    except Exception:
        opened.close()
        raise
    return opened


@dataclass(frozen=True)
class SpatialAnchor:
    data: bytes
    image: np.ndarray
    size: tuple[int, int]
    encoded_size: tuple[int, int]

    @classmethod
    def encode(cls, image, max_bytes=None, quality=72):
        """Encode an RGB content anchor, with an optional WebP payload cap.

        If a one-pixel WebP exceeds the cap, the one-pixel representation
        is returned so the caller can record the actual size and shortfall.
        """
        image = _rgb(image)
        _validate_size(image.size)
        if not isinstance(quality, int) or not 0 <= quality <= 100:
            raise ValueError("WebP quality must be an integer in [0, 100]")
        if max_bytes is not None and max_bytes < 0:
            raise ValueError("The WebP payload budget must be nonnegative")
        data = _budgeted_webp(image, max_bytes, quality)
        return cls.from_bytes(data, image.size)

    @classmethod
    def from_bytes(cls, data, size):
        _validate_size(size)
        if not 0 < len(data) <= MAX_ANCHOR_BYTES:
            raise ValueError("Invalid WebP payload length")
        with _open_webp(data) as encoded:
            encoded_size = encoded.size
            if any(scaled > original for scaled, original in zip(encoded_size, size)):
                raise ValueError("WebP payload is larger than the output canvas")
            decoded = encoded.resize(size, Image.Resampling.BICUBIC) if encoded_size != size else encoded
            pixels = np.asarray(decoded)
        return cls(bytes(data), pixels, tuple(size), encoded_size)


def _block_average(rgb, size):
    height, width = rgb.shape[:2]
    rows = np.arange(0, height, size)
    columns = np.arange(0, width, size)
    block_totals = np.add.reduceat(np.add.reduceat(rgb, rows, axis=0), columns, axis=1)
    row_counts = np.diff(rows, append=height)
    column_counts = np.diff(columns, append=width)
    counts = np.multiply.outer(row_counts, column_counts).astype(np.float32)
    means = block_totals / counts[:, :, None]
    return np.repeat(np.repeat(means, size, axis=0), size, axis=1)[:height, :width]


def _triangle_average(rgb, x, y, size):
    block_x, within_x = np.divmod(x, size)
    block_y, within_y = np.divmod(y, size)
    block = block_y * (int(block_x[0, -1]) + 1) + block_x
    rising = (block_x + block_y) % 2 == 0
    segment = np.where(rising, within_x >= within_y, within_x + within_y < size)
    index = (2 * block + segment).ravel()
    count = np.maximum(1, np.bincount(index))
    for plane in cv2.split(rgb):
        totals = np.bincount(index, plane.ravel(), minlength=count.size)
        means = (totals / count).astype(np.float32)
        yield means[index].reshape(plane.shape) - plane


def _features(pixels):
    """Yield the v1 basis in wire order, one scalar field at a time."""
    rgb = pixels.astype(np.float32) / 255
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    yield np.ones_like(luma)
    for channel in cv2.split(rgb):
        yield channel - 0.5
    for knot in _LUMA_KNOTS:
        yield 2 * np.maximum(luma - knot, 0)
    for threshold in _THRESHOLDS:
        yield np.clip((luma - threshold) * 7, -0.5, 0.5)
    for channel in cv2.split(rgb):
        yield 1.5 * (channel - luma) * (1 - luma)
        yield 1.5 * (channel - luma) * luma

    flat = cv2.bilateralFilter(pixels, 9, 50, 15)
    flat = cv2.bilateralFilter(flat, 9, 50, 15).astype(np.float32) / 255
    flat_luma = cv2.cvtColor(flat, cv2.COLOR_RGB2GRAY)
    for channel in cv2.split(flat - rgb):
        yield 2 * channel
    hue, saturation, _ = cv2.split(cv2.cvtColor(flat, cv2.COLOR_RGB2HSV))
    bin_angle = 360 / _HUE_BINS
    for idx in range(_HUE_BINS):
        distance = np.abs((hue - idx * bin_angle + 180) % 360 - 180)
        yield np.maximum(1 - distance / bin_angle, 0) * np.minimum(saturation * 1.5, 1)
    for levels in (5, 6):
        steps = levels - 1
        yield 4 * (np.rint(flat_luma * steps) / steps - flat_luma)

    for radius in _SMOOTH_RADII:
        smooth = cv2.GaussianBlur(rgb, (0, 0), radius)
        for channel in cv2.split(smooth - rgb):
            yield 2 * channel
        yield np.maximum(cv2.cvtColor(smooth, cv2.COLOR_RGB2GRAY) - luma, 0) * 3

    clean = np.rint(flat_luma * 255).astype(np.uint8)
    edge = cv2.Canny(clean, 35, 90, L2gradient=True).astype(np.float32) / 255
    thick = cv2.dilate(edge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    diffuse = cv2.GaussianBlur(thick, (0, 0), 2.0)
    broad = cv2.GaussianBlur(thick, (0, 0), 5.0)
    yield edge
    yield thick
    yield diffuse
    yield broad
    yield cv2.Canny(clean, 18, 48, L2gradient=True).astype(np.float32) / 255
    yield cv2.GaussianBlur(edge, (0, 0), 1.25)
    yield thick * flat_luma
    narrow_luma = cv2.GaussianBlur(flat_luma, (0, 0), 0.75)
    medium_luma = cv2.GaussianBlur(flat_luma, (0, 0), 2.1)
    wide_luma = cv2.GaussianBlur(flat_luma, (0, 0), 5.0)
    yield np.clip((medium_luma - narrow_luma) * 10, 0, 1)
    yield np.clip((wide_luma - medium_luma) * 5, 0, 1)
    grad_x = cv2.Sobel(luma, cv2.CV_32F, 1, 0, scale=0.25)
    grad_y = cv2.Sobel(luma, cv2.CV_32F, 0, 1, scale=0.25)
    yield np.minimum(cv2.magnitude(grad_x, grad_y) * 2, 1)
    yield grad_x
    yield grad_y

    for size in _BLOCK_SIZES:
        blocks = _block_average(rgb, size)
        for channel in cv2.split(blocks - rgb):
            yield 1.5 * channel
    blocks = _block_average(rgb, 8)
    for channel in cv2.split(blocks):
        yield 4 * (np.rint(channel * 5) / 5 - channel)
        yield 4 * (np.rint(channel * 7) / 7 - channel)

    y, x = np.ogrid[:luma.shape[0], :luma.shape[1]]
    for size in _TRIANGLE_SIZES:
        yield from _triangle_average(flat, x, y, size)
    radius = np.hypot((x % 8).astype(np.float32) - 3.5, (y % 8).astype(np.float32) - 3.5)
    midtone = np.maximum(1 - np.abs(2 * luma - 1), 0)
    for dot_radius in _DOT_RADII:
        dot = np.clip((dot_radius - radius) * 2 + 0.5, 0, 1)
        yield dot
        yield dot * luma
        yield dot * midtone
    radius4 = np.hypot((x % 4).astype(np.float32) - 1.5, (y % 4).astype(np.float32) - 1.5)
    yield np.clip(1.6 - radius4, 0, 1) * midtone
    yield ((x % 5 == 1) | (y % 5 == 1)).astype(np.float32) * (1 - luma)
    yield ((x + y) % 5 == 0).astype(np.float32) * (1 - luma)
    yield ((x - y) % 7 == 0).astype(np.float32) * np.maximum(0.55 - luma, 0)
    yield ((x + 2 * y) % 9 < 2).astype(np.float32) * midtone
    grain = (((x * 137 + y * 1499) ^ (x * y * 557 + y * 151)) % 1021).astype(np.float32)
    grain = grain / 510 - 1
    yield grain
    yield grain * (1 - luma)
    screen = np.clip(3.45 - 2.2 * flat_luma - radius, 0, 1)
    yield screen
    yield screen * flat_luma
    x16 = (x % 16).astype(np.float32) - 7.5
    y16 = (y % 16).astype(np.float32) - 7.5
    yield np.clip(4.7 - np.hypot(x16 - 0.85, y16 - 0.95), 0, 1)
    yield np.clip(4.0 - np.hypot(x16 + 0.65, y16 + 0.75), 0, 1)
    yield ((x % 16 == 0) | (y % 16 == 0)).astype(np.float32)
    yield (np.cos(x * 1.72 + y * 2.11) * 0.5).astype(np.float32)
    yield (np.cos(x * 0.47 - y * 0.35) * np.cos(x * 0.25 + y * 0.51) * 0.5).astype(np.float32)
    yield (np.cos(x * np.pi / 2) * np.cos(y * np.pi / 2)).astype(np.float32)
    yield (((x - y) % 7 < 2) * midtone).astype(np.float32)


def _codes(vector):
    if vector is None:
        return np.zeros(VECTOR_BYTES, dtype=np.int8)
    codes = np.asarray(vector)
    if codes.shape != (VECTOR_BYTES,) or codes.dtype.kind not in "iu":
        raise ValueError(f"Expected a length-{VECTOR_BYTES} integer Q8 vector")
    if np.any(codes < -127) or np.any(codes > 127):
        raise ValueError("Q8 coefficients must be in [-127, 127]")
    return codes.astype(np.int8, copy=False)


class SpatialAdapter:
    """Fit multiple targets against one decoded anchor, then pack or render."""

    def __init__(self, anchor):
        self.anchor = anchor
        self._design = None

    def _sender_design(self):
        if self._design is None:
            width, height = self.anchor.size
            count = width * height
            if count <= 32_768:
                sample = np.arange(count)
            else:
                sample = np.random.default_rng(124091).choice(count, size=32_768, replace=False)
                sample.sort()
            design = np.empty((sample.size, FEATURE_COUNT), np.float64)
            for idx, feature in enumerate(_features(self.anchor.image)):
                design[:, idx] = feature.reshape(-1)[sample]
            reference = self.anchor.image.reshape(-1, 3)[sample].astype(np.float64) / 255
            gram = (design.T @ design) / sample.size
            self._design = sample, design, reference, gram
        return self._design

    def fit(self, target, *, ridge=0.00018):
        """Fit a continuous RGB residual and return the signed Q8 coefficients."""
        image = _rgb(target)
        if image.size != self.anchor.size:
            raise ValueError("Target and anchor must have identical dimensions")
        if not math.isfinite(ridge) or ridge <= 0:
            raise ValueError("Ridge regularization must be finite and positive")
        sample, design, reference, gram = self._sender_design()
        target_colors = np.asarray(image).reshape(-1, 3)[sample].astype(np.float64) / 255
        rhs = design.T @ (target_colors - reference) / sample.size
        system = gram + np.eye(FEATURE_COUNT) * ridge
        _, solution = cv2.solve(system, rhs, flags=cv2.DECOMP_CHOLESKY)
        weights = np.clip(np.rint(solution / Q8_STEP), -127, 127) * Q8_STEP

        # Correct accumulated rounding error on the representable Q8 grid.
        gradient = rhs - system @ weights
        for coordinates in (range(FEATURE_COUNT), reversed(range(FEATURE_COUNT))):
            for idx in coordinates:
                adjusted = weights[idx] + gradient[idx] / system[idx, idx]
                rounded = np.clip(np.rint(adjusted / Q8_STEP), -127, 127) * Q8_STEP
                gradient -= system[:, idx, None] * (rounded - weights[idx])
                weights[idx] = rounded
        return np.rint(weights / Q8_STEP).astype(np.int8).reshape(VECTOR_BYTES)

    def render(self, vector=None):
        codes = _codes(vector)
        if not np.any(codes):
            return Image.fromarray(self.anchor.image)
        weights = codes.reshape(FEATURE_COUNT, 3).astype(np.float32) * Q8_STEP
        colors = [channel.astype(np.float32) / 255 for channel in cv2.split(self.anchor.image)]
        for values, feature in zip(weights, _features(self.anchor.image), strict=True):
            for idx, weight in enumerate(values):
                if weight:
                    cv2.scaleAdd(feature, float(weight), colors[idx], colors[idx])
        output = np.rint(np.clip(cv2.merge(colors), 0, 1) * 255).astype(np.uint8)
        return Image.fromarray(output)

    def pack(self, vector=None):
        width, height = self.anchor.size
        raw = (HEADER.pack(MAGIC, width, height, len(self.anchor.data))
               + _codes(vector).tobytes() + self.anchor.data)
        return raw + hashlib.sha256(raw).digest()


def _unpack(packet):
    if isinstance(packet, (str, os.PathLike)):
        path = Path(packet)
        if path.stat().st_size > MAX_ANCHOR_BYTES + PACKET_OVERHEAD:
            raise ValueError("Spatial packet exceeds the size limit")
        packet = path.read_bytes()
    if len(packet) <= PACKET_OVERHEAD:
        raise ValueError("Truncated spatial packet")
    magic, width, height, anchor_length = HEADER.unpack_from(packet)
    if magic != MAGIC:
        raise ValueError("Unsupported spatial packet version")
    _validate_size((width, height))
    if anchor_length > MAX_ANCHOR_BYTES or len(packet) != PACKET_OVERHEAD + anchor_length:
        raise ValueError("Invalid spatial packet payload length")
    if hashlib.sha256(packet[:-CHECKSUM_BYTES]).digest() != packet[-CHECKSUM_BYTES:]:
        raise ValueError("Spatial packet checksum mismatch")
    vector_end = HEADER.size + VECTOR_BYTES
    vector = _codes(np.frombuffer(packet, dtype=np.int8, count=VECTOR_BYTES, offset=HEADER.size))
    return (width, height), vector, packet[vector_end:-CHECKSUM_BYTES]


def inspect_packet(packet):
    """Validate framing and report the complete packet's on-wire byte counts."""
    (width, height), _, data = _unpack(packet)
    with _open_webp(data) as anchor:
        encoded_width, encoded_height = anchor.size
    if encoded_width > width or encoded_height > height:
        raise ValueError("WebP payload is larger than the output canvas")
    total = len(data) + PACKET_OVERHEAD
    return {
        "version": 1,
        "width": width,
        "height": height,
        "encoded_width": encoded_width,
        "encoded_height": encoded_height,
        "anchor_bytes": len(data),
        "vector_bytes": VECTOR_BYTES,
        "header_bytes": HEADER.size,
        "checksum_bytes": CHECKSUM_BYTES,
        "total_bytes": total,
        "bpp": 8 * total / (width * height),
    }


def decode_packet(packet):
    """Reconstruct an RGB image from a packet using only the receiver basis."""
    size, vector, data = _unpack(packet)
    return SpatialAdapter(SpatialAnchor.from_bytes(data, size)).render(vector)
