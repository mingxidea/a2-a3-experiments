"""Generate aligned RGB fitting targets at the sender from the source raster.

The OmniConsistency names identify intended visual cues. These deterministic
targets approximate the cues through raster processing. They preserve the source
canvas and do not replace objects or change their geometry.
"""
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class StyleProfile:
    cues: str
    scope: str = "medium"


STYLE_PROFILES = MappingProxyType({
    "3D_Chibi": StyleProfile("Rounded shading, candy colors and soft highlights", "appearance_only"),
    "American_Cartoon": StyleProfile("Heavy outlines, separated shadow planes and saturated fills", "appearance_only"),
    "Chinese_Ink": StyleProfile("Warm paper, near-monochrome diluted wash and dark ink accents"),
    "Clay_Toy": StyleProfile("Matte rounded contours, plasticine colors and soft shadowing", "appearance_only"),
    "Fabric": StyleProfile("Woven surface, felt colors and stitched seams"),
    "Ghibli": StyleProfile("Warm animation-cel colors, soft backgrounds and hand-drawn contours", "appearance_only"),
    "Irasutoya": StyleProfile("Pale clip-art fills, softly mottled texture and thin outlines", "appearance_only"),
    "Jojo": StyleProfile("Forceful contours, diagonal hatching and violet-gold shadow planes", "appearance_only"),
    "LEGO": StyleProfile("Raised stud pattern, glossy color and block-aligned geometry", "appearance_only"),
    "Line": StyleProfile("Sparse pen contours, near-white ground and minimal fill"),
    "Macaron": StyleProfile("Light pink, mint, warm yellow and lilac pastel tones"),
    "Oil_Painting": StyleProfile("Warm pigment, layered midtones and canvas texture"),
    "Origami": StyleProfile("Paper folds, angular shaded planes and a matte paper surface", "appearance_only"),
    "Paper_Cutting": StyleProfile("Flat layered cutouts with offset edge shadows"),
    "Picasso": StyleProfile("Angular color planes, yellow-teal palette and dark contours", "appearance_only"),
    "Pixel": StyleProfile("Square 8-pixel cells, hard stepped edges and quantized palette"),
    "Poly": StyleProfile("Flat triangular faces, geometric edges and natural colors"),
    "Pop_Art": StyleProfile("Primary-color screenprint fills, black contours and circular halftone"),
    "Rick_Morty": StyleProfile("Flat digital fills, hard contours and lime-purple accents", "appearance_only"),
    "Snoopy": StyleProfile("Newspaper-comic ink, light ground and sparse accent colors", "appearance_only"),
    "Van_Gogh": StyleProfile("Blue-gold palette and short directional pigment marks", "appearance_only"),
    "Vector": StyleProfile("Clean flat vector fills, restrained colors and little texture"),
})
SUPPORTED_STYLES = tuple(STYLE_PROFILES)

_LUM = np.array((0.299, 0.587, 0.114), dtype=np.float32)


def _rgb(color):
    return np.asarray(color, dtype=np.float32) / 255


def _luma(rgb):
    return np.sum(rgb * _LUM, axis=2)


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def _mix(rgb, color, alpha):
    if not np.isscalar(alpha):
        alpha = alpha[..., None]
    return rgb * (1 - alpha) + color * alpha


def _tint(shadow, light, tone):
    return _mix(_rgb(shadow), _rgb(light), tone)


def _clip(x):
    return np.clip(x, 0, 1)


def _smoothstep(x, lower, upper):
    t = _clip((x - lower) / (upper - lower))
    return t * t * (3 - 2*t)


def _levels(rgb, count):
    return np.rint(_clip(rgb) * (count - 1)) / (count - 1)


def _saturation(rgb, amount):
    gray = _luma(rgb)[..., None]
    return _clip(gray + amount * (rgb - gray))


def _grid_mean(rgb, step, split=False):
    """Use exact square cells with partial cells at the right and bottom edges."""
    height, width = rgb.shape[:2]
    grid_width = (width + step - 1) // step
    y, x = np.ogrid[:height, :width]
    block = (y // step) * grid_width + x // step
    if split:
        down = ((x // step + y // step) % 2) == 0
        region = np.where(down, x % step >= y % step, x % step + y % step < step)
        block = 2*block + region
    index = block.ravel()
    count = np.maximum(1, np.bincount(index))
    channels = [
        (np.bincount(index, plane.ravel(), minlength=count.size) / count)[block]
        for plane in rgb.transpose(2, 0, 1)
    ]
    return np.stack(channels, axis=2).astype(np.float32)


class _Photo:
    def __init__(self, image):
        self.u8 = np.array(image.convert("RGB"))
        self.rgb = self.u8.astype(np.float32) / 255
        self.y, self.x = np.ogrid[:image.height, :image.width]

    @cached_property
    def flat(self):
        smoothed = cv2.bilateralFilter(self.u8, 9, 50, 15)
        smoothed = cv2.bilateralFilter(smoothed, 9, 50, 15)
        return smoothed.astype(np.float32) / 255

    @cached_property
    def luma(self):
        return _luma(self.flat)

    @cached_property
    def edge(self):
        gray = np.uint8(np.rint(self.luma * 255))
        canny = cv2.Canny(gray, 35, 90, L2gradient=True)
        return canny.astype(np.float32) / 255

    @cached_property
    def thick_edge(self):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.dilate(self.edge, kernel)

    @cached_property
    def gradient(self):
        return np.gradient(_blur(np.pad(self.luma, 1, mode="edge"), 1.5))

    def paper(self, amount):
        fine = np.cos(self.x * 1.72 + self.y * 2.11)
        coarse = np.cos(self.x * .47 - self.y * .35) * np.cos(self.x * .25 + self.y * .51)
        return amount * (fine + coarse)[..., None] / 2


def _pop(photo):
    chroma = cv2.cvtColor(photo.flat, cv2.COLOR_RGB2HSV)
    hue, saturation, _ = chroma.transpose(2, 0, 1)
    palette = _rgb([
        (238, 43, 47), (253, 190, 42), (245, 224, 43), (28, 168, 125),
        (31, 177, 201), (37, 80, 205), (120, 61, 175), (235, 63, 133),
    ])
    sector = np.searchsorted((17, 40, 79, 152, 196, 258, 294, 340), hue) % len(palette)
    hue_rgb = palette[sector]
    cool = _tint((24, 36, 81), (255, 248, 204), _levels(photo.luma, 5))
    color = _mix(cool, hue_rgb, .52 + .43*_smoothstep(saturation, .1, .6))
    color = _mix(color, _rgb((24, 31, 76)), .9*(1 - _smoothstep(photo.luma, .04, .44)))
    color = _mix(color, _rgb((255, 241, 164)), .55*_smoothstep(photo.luma, .68, .97))
    grid = np.hypot(photo.x % 8 - 3.5, photo.y % 8 - 3.5)
    radius = 2.9 - 2.2*photo.luma
    dots = _clip(radius - grid + .55)
    dot_opacity = .49 + .3*_smoothstep(photo.luma, .13, .65)
    color = _mix(color, _rgb((66, 15, 61)), dots * dot_opacity)
    outlines = .89*photo.thick_edge + .10*_blur(photo.thick_edge, .8)
    return _mix(color, _rgb((17, 9, 24)), _clip(outlines))


def _ink(photo):
    gray = photo.luma
    broad = _blur(gray, 5.0)
    wash = _smoothstep(1 - broad, .20, .93)
    strokes = _smoothstep(1 - gray, .32, .99)
    edge = np.maximum(photo.edge, .67*_blur(photo.thick_edge, 1.6))
    density = _clip(.62*wash + .32*strokes + .36*edge)
    color = _tint((240, 234, 218), (35, 32, 28), density)
    return color + photo.paper(.011)


def _line(photo):
    gray = photo.luma
    narrow = _blur(gray, .75)
    broad = _blur(gray, 2.1)
    drawn = _smoothstep(broad - narrow, .011, .100)
    contour = .83*photo.edge + .13*_blur(photo.edge, 1.25)
    tone = .12*(1 - _smoothstep(gray, .035, .25))
    ink = _clip(.65*drawn + contour + tone)
    return _tint((253, 251, 245), (35, 32, 30), ink)


def _pixel(photo):
    return _levels(_grid_mean(photo.rgb, 8), 6)


def _cartoon(photo):
    color = _levels(_saturation(photo.flat, 1.42), 6)
    sh = _smoothstep(photo.luma, .25, .55)
    color = _mix(color, _rgb((49, 41, 55)), .24*(1-sh))
    return _mix(color, _rgb((30, 24, 26)), .88*photo.edge + .08*_blur(photo.thick_edge, .85))


def _chibi(photo):
    color = _saturation(_blur(photo.flat, 1.9), 1.28)
    gray = _luma(color)
    glow = _smoothstep(gray, .52, .91)
    color = _mix(color, _rgb((255, 201, 174)), .13 + .28*glow**2)
    shade = _smoothstep(_blur(gray, 5.0) - gray, .007, .047)
    return _mix(color, _rgb((70, 38, 57)), .31*shade)


def _clay(photo):
    color = _blur(photo.flat, 2.5)
    gray = _luma(color)
    color = _mix(_saturation(color, .80), _rgb((205, 165, 124)), .15)
    ambient = _blur(gray, 4.0)
    shade = _smoothstep(ambient - gray, .006, .085)
    light = _smoothstep(gray - ambient, .006, .085)
    color = _mix(color, _rgb((88, 48, 44)), .23*shade)
    return _mix(color, _rgb((244, 213, 170)), .17*light) + photo.paper(.018)


def _fabric(photo):
    textile = _levels(_saturation(photo.flat, .92), 10)
    weave = np.cos(photo.x * np.pi / 2) * np.cos(photo.y * np.pi / 2)
    yarn = np.cos(photo.x * np.pi / 2 + np.pi/4) + np.cos(photo.y * np.pi / 2 - np.pi/4)
    textile = textile + (.03*weave + .03*yarn)[..., None]
    seam = _blur(photo.thick_edge, 1.1)
    stitch = photo.edge * ((photo.x + photo.y) % 9 < 4)
    textile = _mix(textile, _rgb((65, 47, 54)), .43*seam)
    return _mix(textile, _rgb((241, 207, 156)), .64*stitch)


def _ghibli(photo):
    watercolor = _saturation(_blur(photo.flat, 1.25), .85)
    watercolor = _mix(watercolor, _rgb((245, 224, 168)), .12)
    watercolor = _mix(watercolor, _rgb((29, 81, 78)), .21*(1-photo.luma))
    outlines = .34*photo.edge + .16*_blur(photo.edge, 1.3)
    return _mix(watercolor, _rgb((39, 50, 40)), outlines) + photo.paper(.017)


def _irasutoya(photo):
    fill = _levels(_blur(photo.flat, 1.65), 8)
    fill = _mix(fill, _rgb((252, 232, 209)), .35)
    fill = _mix(fill, _rgb((95, 66, 58)), .2*_blur(photo.thick_edge, .85))
    return fill + photo.paper(.022)


def _jojo(photo):
    manga = _levels(_saturation(photo.flat, 1.35), 5)
    pigment = _tint((54, 37, 109), (255, 211, 107), _levels(photo.luma, 5))
    manga = _mix(manga, pigment, .47)
    mid = _smoothstep(photo.luma, .09, .29) * (1-_smoothstep(photo.luma, .49, .68))
    hatch = ((photo.x - photo.y) % 7 < 2) * mid
    manga = _mix(manga, _rgb((52, 25, 65)), .56*hatch)
    return _mix(manga, _rgb((20, 13, 27)), .85*photo.thick_edge)


def _lego(photo):
    brick = _levels(_saturation(_grid_mean(photo.rgb, 16), 1.50), 6)
    x, y = photo.x % 16 - 7.5, photo.y % 16 - 7.5
    shadow = _clip(4.7 - np.hypot(x - .85, y - .95))
    top = _clip(4.0 - np.hypot(x + .65, y + .75))
    grout = ((photo.x % 16 == 0) | (photo.y % 16 == 0))
    brick = _mix(brick, _rgb((27, 25, 40)), .37*shadow + .20*grout)
    return _mix(brick, _rgb((255, 243, 203)), .29*top)


def _macaron(photo):
    base = _saturation(_blur(photo.flat, 2), .93)
    base = _mix(base, _rgb((255, 220, 231)), .38)
    mint = _smoothstep(base[..., 1] - base[..., 0], -.16, 0)
    base = _mix(base, _rgb((180, 243, 222)), .23*mint)
    return _mix(base, _rgb((254, 248, 210)), .33*photo.luma)


def _oil(photo):
    painted = _saturation(_blur(photo.flat, 1.3), .86)
    glaze = _tint((45, 35, 32), (245, 204, 128), photo.luma**.83)
    painted = _mix(painted, glaze, .36)
    contrast = painted - _blur(painted, 2.5)
    stroke = np.cos((photo.x + .6*photo.y)/3.5)*np.cos((photo.y - .7*photo.x)/11)
    return painted + .42*contrast + .045*stroke[..., None] + photo.paper(.029)


def _folds(photo, size):
    triangular = _grid_mean(photo.flat, size, split=True)
    block = _grid_mean(photo.flat, size)
    face = .49*triangular + .51*photo.flat
    return face + .80*(triangular - block)


def _origami(photo):
    angular = _folds(photo, 24)
    fold_grid = ((photo.x % 24 + photo.y % 24) >= 24).astype(np.float32)
    angular = _mix(angular, _rgb((227, 205, 172)), .19)
    angular *= .83 + .17*fold_grid[..., None]
    return _mix(angular, _rgb((86, 63, 51)), .38*_blur(photo.edge, .7)) + photo.paper(.022)


def _cutting(photo):
    gray = _blur(photo.luma, 1.7)
    layer = np.rint(gray * 4).astype(np.int8)
    colors = _rgb([(76, 24, 39), (136, 32, 45), (191, 58, 62), (234, 148, 129), (252, 230, 198)])
    paper = colors[layer]
    dy, dx = np.maximum(0, photo.y - 2), np.maximum(0, photo.x - 2)
    shifted = layer[dy, dx]
    seam = layer != shifted
    return _mix(paper, _rgb((63, 23, 44)), .27*seam) + photo.paper(.012)


def _picasso(photo):
    angular = _folds(photo, 32)
    hue = _luma(angular)
    layer = np.uint8(_levels(hue, 6) * 5 + .5)
    colors = _rgb([(24, 34, 42), (21, 73, 84), (35, 125, 125), (172, 115, 55), (229, 164, 57), (248, 211, 107)])
    face = _mix(colors[layer], _levels(angular, 5), .28)
    return _mix(face, _rgb((22, 22, 33)), .77*photo.thick_edge)


def _poly(photo):
    geometrical = _grid_mean(photo.flat, 18, split=True)
    return _mix(geometrical, _saturation(photo.flat, 1.02), .18)


def _rick(photo):
    fill = _levels(_saturation(photo.flat, 1.29), 6)
    tone = _tint((66, 42, 103), (215, 234, 90), photo.luma)
    fill = _mix(fill, tone, .30)
    return _mix(fill, _rgb((27, 25, 42)), .84*photo.thick_edge)


def _snoopy(photo):
    gray = photo.luma
    bright = _smoothstep(gray, .19, .70)
    newspaper = _tint((88, 80, 77), (251, 242, 217), bright)
    accent = _smoothstep(np.ptp(photo.flat, axis=2), .22, .69)
    newspaper = _mix(newspaper, _levels(photo.flat, 5), .49*accent)
    dark = .70*(1-_smoothstep(gray, .08, .23)) + .76*photo.thick_edge
    return _mix(newspaper, _rgb((32, 27, 25)), _clip(dark))


def _van_gogh(photo):
    gy, gx = (component[1:-1, 1:-1] for component in photo.gradient)
    angle = np.arctan2(gy, gx)
    stroke = np.sin((photo.x + .8*photo.y)*.42 + 1.4*np.sin(angle))
    stroke *= np.sin((photo.y - .6*photo.x)*.54 + 1.25*np.cos(angle))
    palette = _tint((24, 80, 131), (238, 188, 69), _smoothstep(photo.luma, .16, .90))
    painted = _mix(palette, _saturation(photo.flat, 1.23), .29)
    return painted + .099*stroke[..., None] + photo.paper(.023)


def _vector(photo):
    smooth = cv2.bilateralFilter(photo.flat, 15, .13, 18)
    smooth = _saturation(smooth, .78)
    smooth = _levels(smooth, 7)
    return _mix(smooth, _rgb((250, 223, 198)), .10)


_RENDERERS = {
    "3D_Chibi": _chibi,
    "American_Cartoon": _cartoon,
    "Chinese_Ink": _ink,
    "Clay_Toy": _clay,
    "Fabric": _fabric,
    "Ghibli": _ghibli,
    "Irasutoya": _irasutoya,
    "Jojo": _jojo,
    "LEGO": _lego,
    "Line": _line,
    "Macaron": _macaron,
    "Oil_Painting": _oil,
    "Origami": _origami,
    "Paper_Cutting": _cutting,
    "Picasso": _picasso,
    "Pixel": _pixel,
    "Poly": _poly,
    "Pop_Art": _pop,
    "Rick_Morty": _rick,
    "Snoopy": _snoopy,
    "Van_Gogh": _van_gogh,
    "Vector": _vector,
}


def build_target(image: Image.Image, style: str) -> Image.Image:
    """Return a deterministic fitting target with the input's width and height."""
    if style == "No_Style":
        return image.convert("RGB")
    try:
        render = _RENDERERS[style]
    except KeyError as exc:
        raise ValueError(f"Unknown spatial target style: {style!r}") from exc
    color = render(_Photo(image))
    return Image.fromarray(np.rint(_clip(color) * 255).astype(np.uint8))
