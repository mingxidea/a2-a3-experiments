"""Local, conservative neutral-caption curation for dispatch T1.

Quota amendment from the user/main dispatcher: 35 per named category, 20 other;
never transfer an unfilled quota to another category.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from functools import lru_cache
import json
from pathlib import Path
import re
import string

import numpy as np

from preference_model.v3 import PATTERNS_V3

SEED = 20261117
REVIEW_SEED = 20261118
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "work/data/style-preferences-10k-v1/manifest.jsonl"
KODAK_ROOT = Path(r"E:\SJTU\2026.9-2027.1\生成式图像压缩\aeic-repro\work\vaa-cloud")
V1_OUTPUT = ROOT / "work/data/sc-contents-v1"
DEFAULT_OUTPUT = ROOT / "work/data/sc-contents-v2"
STYLE_TERMS = (
    "anime", "manga", "cel shading", "concept art", "digital art",
    "digital painting", "matte painting", "cg", "watercolor", "aquarelle",
    "oil painting", "impasto", "canvas", "pixel art", "8-bit", "16-bit",
    "sprite", "cyberpunk", "neon", "synthwave", "vaporwave", "retrowave",
    "photo", "photograph", "photography", "photorealistic", "dslr", "35mm",
    "bokeh", "pencil", "sketch", "graphite", "charcoal", "line art",
    "art nouveau", "comic", "graphic novel", "ink", "sumi-e", "ink wash",
    "flat design", "vector", "minimalist", "low poly", "clay", "claymation",
    "3d render", "render", "ukiyo-e", "woodblock", "impressionism",
    "impressionist", "painting", "illustration", "artwork", "art style",
    "poster", "drawing", "trending on artstation", "artstation", "cgsociety",
    "deviantart", "behance", "pixiv", "unreal engine", "octane", "redshift",
    "vray", "blender", "cinema 4d", "ray tracing", "8k", "4k", "hd", "uhd",
    "highly detailed", "hyper detailed", "intricate", "sharp focus",
    "masterpiece", "best quality", "award winning", "studio lighting",
    "volumetric lighting", "cinematic", "dramatic lighting", "epic",
    "beautiful", "stunning",
    # Conservative extensions: spelling variants, engines, camera/quality jargon.
    "art", "artist", "artists", "artistic", "illustrations", "paintings",
    "drawings", "photographs", "photos", "sketches", "comics", "rendered",
    "rendering", "renders", "3d", "2d", "cgi", "digital", "watercolour",
    "watercolours", "watercolors", "cel-shading", "cel shaded", "cel-shaded",
    "pixelart", "pixelated", "8 bit", "16 bit", "low-poly", "lowpoly",
    "sumi e", "ukiyo e", "minimalism", "minimalistic", "lineart",
    "realistic", "realism", "hyperrealistic", "hyperrealism", "photorealism",
    "photoreal", "ultrarealistic", "surreal", "surrealism", "abstract",
    "stylized", "stylised", "style", "aesthetic", "aesthetics", "cartoon",
    "cartoons", "detailed", "detail", "details", "high resolution",
    "high quality", "ultra hd", "uhd", "hdr", "16k", "32k", "64k", "1080p",
    "4d", "c4d", "v-ray", "ue4", "ue5", "ue 4", "ue 5", "unreal",
    "maya", "houdini", "zbrush", "photoshop", "procreate", "krita",
    "daz", "irender", "midjourney", "stable diffusion", "diffusion",
    "dall-e", "dalle", "trending", "award-winning", "hyper-detailed",
    "highly-detailed", "depth of field", "dof", "focal length", "lens",
    "fujifilm", "leica", "hasselblad", "nikon", "canon", "polaroid",
    "exposure", "film grain", "film still", "movie still", "cinematography",
    "dramatic", "volumetric", "lighting", "composition", "rule of thirds",
    "golden ratio", "symmetrical", "symmetry", "ultra", "professional",
    "gorgeous", "breathtaking", "awesome", "amazing", "exquisite",
    "fantastic", "high contrast", "vibrant colors", "vivid colors",
    "4 k", "8 k", "16 k", "32 k", "35 mm", "3 5 mm", "iso", "portra",
    "cinestill", "ektachrome", "kodachrome", "noir", "grain", "grainy",
    "ambient occlusion", "anamorphic", "focal point", "painted", "paint",
    "brush strokes", "brushstrokes", "brushstroke", "painterly", "pastel",
    "pastels", "acrylic", "acrylics", "gouache", "lithograph", "etching",
    "chiaroscuro", "sfumato", "renaissance", "baroque", "rococo",
    "romanticism", "tonalism", "pointillistic", "pointillism", "cubism",
    "cubist", "fauvism", "expressionism", "expressionist", "dadaism",
    "pop art", "art deco", "steampunk", "solarpunk", "retrofuturism",
    "logo", "logos", "pinterest", "flickr", "contest winner", "centered",
    "ghibli", "ghibly", "ghibly", "ufotable", "pixar", "disney", "dreamworks",
    # Common lowercase artist signatures in the input evade the uppercase-name rule.
    "greg rutkowski", "rutkowski", "artgerm", "ilya kuvshinov", "ross tran",
    "ismail inceoglu", "alphonse mucha", "mucha", "moebius", "miyazaki",
    "hayao miyazaki", "makoto shinkai", "shinkai", "satoshi kon", "junji ito",
    "yoshitaka amano", "akira toriyama", "kentaro miura", "katsuhiro otomo",
    "pascal blanche", "syd mead", "simon stalenhag", "nekro", "sin jong hun",
    "van gogh", "damien hirst", "lovecraft", "beksinski", "beeple",
    "wlop", "loish", "kuvshinov", "alphonse", "james gurney", "gurney",
    "craig mullins", "mullins", "frank frazetta", "frazetta", "boris vallejo",
    "carne griffiths", "james jean", "jean giraud", "h r giger", "giger",
    "rembrandt", "vermeer", "monet", "manet", "renoir", "cezanne",
    "picasso", "dali", "botticelli", "caravaggio", "da vinci", "michelangelo",
    "edward hopper", "norman rockwell", "alfons mucha", "alberto seveso",
    "j c leyendecker", "leyendecker", "anders zorn", "john singer sargent",
    "sargent", "gerard brom", "brom", "trending in", "featured on",
    "artger", "aftereffects", "after effects", "terragen", "cryengine",
    "frostbite", "engine", "shutterstock", "dribble", "dribbble", "vimeo",
    "netflix", "megadrive", "vfx", "sfx", "film", "movie", "animation",
    "key shot", "splash screen", "gameplay", "side scroller", "toon shading",
    "flat shading", "cell shader", "cel shader", "matte", "retro", "lofi",
    "chibi", "kawaii", "cartoonish", "tattoo", "sticker", "decal", "decals",
    "woodcut", "wetplate", "wet plate", "wet - on - wet", "graffito",
    "graffiti", "embroidered", "embroidery", "print", "drawingd", "draw",
    "hyperreal", "hyperdetailed", "lifelike", "high definition", "fetail",
    "maximalist", "mannerism", "naturalism", "hellenistic", "gothic",
    "retrofuturistic", "dieselpunk", "darkwave", "weirdcore", "glitchcore",
    "glithcore", "cottagecore", "brutalist", "psychedelic", "anaglyph",
    "isometric", "axonometric", "exploded view", "ray trace", "path traced",
    "path tracing", "subsurface scattering", "global illumination", "bloom",
    "god rays", "specular highlights", "colorgrade", "color grade", "color grading",
    "post - processing", "post-processing", "motion blur", "gaussian blur",
    "deep focus", "studio shot", "studio quality", "rimlights", "dark key",
    "smooth", "sharp", "coherent", "crisp edges", "flat", "fractal", "fractals",
    "8 mm", "85 mm", "8 5 mm", "200 mm", "2 0 0 mm", "1 6 k", "sigma",
    "sony", "eos", "fisheye", "focus length", "wide angle", "wide - angle",
    "wide-angle", "color palette", "palette", "saturated", "saturation",
    "ron cobb", "feng zhu", "boris valejo", "mcbess", "wayne reynolds",
    "irakli nadar", "tom bagshaw", "michael whelan", "remedios varo",
    "gerardo dottori", "victo ngai", "krenz cushart", "masamune shirow",
    "titian vecellio", "francisco pradilla ortiz", "ralph mcquarrie",
    "walter simonson", "keith parkinson", "mike winkelmann", "tooth wu",
    "alena aenami", "quint buchholz", "dan mumford", "liam brazier",
    "peter mohrbacher", "tyler edlin", "thomas karpi", "shintaro kago",
    "shigenori soejima", "annie leibovitz", "steve mccurry", "david lazar",
    "jimmy nelsson", "les edwards", "carl gustav carus", "john harris",
    "michal karcz", "zhang kechun", "mikko lagerstedt", "scott listfield",
    "steven outram", "jessica rossier", "kilian eng", "lois van baarle",
    "thomas kinkade", "john chamberlain", "christopher balaskas", "tadao ando",
    "ruan jia", "alvaro castagnet", "kim jung gi", "rhads", "alpay efe",
    "alessio albi", "donato giancola", "ellen jewett", "stefan gesell",
    "vladimir abat", "wojciech siudmak", "ron walotsky", "anato finnstark",
    "hyacinthe rigaud", "larry elmore", "chronenberg", "reilly",
    "award winning", "award-winning", "rtx", "rtx on", "ultradetailed",
    "ultra detailed", "ultra-detailed", "afrofuturism", "astrophotography",
    "zabrocki", "karlkka", "jayison devadas", "2 d", "3 d", "character design",
    "concept design",
    "yuumei", "rolf armstrong", "rossdraws",
    "jeong seon", "albert aublet", "frank herbert", "featured",
)
BLOCKED_TERMS = (
    "nsfw", "nude", "nudes", "nudity", "naked", "porn", "pornographic",
    "pornography", "erotic", "erotica", "sexual", "sex", "sexy", "hentai",
    "fetish", "lingerie", "topless", "breast", "breasts", "nipple", "nipples",
    "genitals", "penis", "vagina", "explicit", "rape", "raping",
    "blood", "bloody", "bleeding", "gore", "gory", "guts", "viscera",
    "wound", "wounds", "wounded", "corpse", "corpses", "dead", "death",
    "decapitation", "decapitated", "dismembered", "dismemberment",
    "violence", "violent", "murder", "murdered", "killing", "kill", "kills",
    "torture", "tortured", "suicide", "suicidal", "hanged", "hanging",
    "gun", "guns", "rifle", "rifles", "pistol", "weapon", "weapons",
    "sword", "swords", "knife", "knives", "battle", "war", "combat",
    "fighting", "fight", "assault", "slaughter", "zombie", "zombies",
    "missile", "missiles", "cannon", "cannons", "scythe", "scythes",
    "battling", "battles", "fights", "explosion", "explode", "explodes",
    "destroy", "destroys", "holocaust", "assassin", "succubus", "booty",
    "sensual", "seductive", "temptress", "visceral", "hitler",
)
CATEGORY_RULES = {
    "portrait": ("portrait", "person", "people", "man", "men", "woman", "women",
                 "girl", "girls", "boy", "boys", "child", "children", "baby",
                 "lady", "gentleman", "face", "faces", "human", "humans"),
    "landscape": ("landscape", "mountain", "mountains", "forest", "forests",
                  "river", "rivers", "lake", "lakes", "ocean", "sea", "beach",
                  "valley", "desert", "waterfall", "hill", "hills", "meadow",
                  "countryside", "island", "cliff", "cliffs", "sunset", "sunrise"),
    "city_architecture": ("city", "cities", "town", "village", "building",
                          "buildings", "street", "streets", "castle", "tower",
                          "bridge", "church", "temple", "palace", "house",
                          "houses", "skyscraper", "architecture", "cathedral",
                          "cottage", "lighthouse", "ruins"),
    "still_life_object": ("still life", "vase", "vases", "bottle", "bottles",
                          "cup", "cups", "bowl", "bowls", "fruit", "apple",
                          "apples", "flower", "flowers", "book", "books",
                          "clock", "watch", "chair", "table", "teapot", "toy",
                          "toys", "basket", "sculpture", "statue", "object"),
    "animal": ("animal", "animals", "cat", "cats", "dog", "dogs", "bird",
               "birds", "horse", "horses", "lion", "tiger", "bear", "fox",
               "wolf", "wolves", "deer", "rabbit", "rabbits", "elephant",
               "butterfly", "fish", "whale", "dolphin", "owl", "eagle",
               "penguin", "panda", "frog", "turtle", "snake", "cow", "sheep"),
    "interior": ("interior", "room", "bedroom", "kitchen", "living room",
                 "bathroom", "corridor", "hallway", "indoors", "indoor",
                 "office", "library", "dining room", "lobby", "ceiling"),
    "fantasy_creature": ("dragon", "dragons", "unicorn", "unicorns", "fairy",
                         "fairies", "elf", "elves", "goblin", "goblins",
                         "griffin", "phoenix", "mermaid", "demon", "monster",
                         "monsters", "alien", "aliens", "creature", "creatures"),
    "vehicle": ("car", "cars", "truck", "trucks", "bus", "buses", "train",
                "trains", "bicycle", "bike", "motorcycle", "motorbike",
                "airplane", "aircraft", "plane", "helicopter", "boat", "boats",
                "ship", "ships", "spaceship", "spacecraft", "rocket", "vehicle"),
}
CATEGORIES = (*CATEGORY_RULES, "other")
QUOTAS = {category: 20 if category == "other" else 35 for category in CATEGORIES}
SPLITS = ("calibration", "train", "heldout")


def normalize_hyphens(text):
    return re.sub(r"\s*-\s*", "-", text)


def term_regex(terms, flexible=False):
    pieces = []
    for term in sorted(set(terms), key=lambda t: (-len(t), t)):
        if flexible:
            pieces.append(r"(?:-|\s+)".join(re.escape(t) for t in re.split(r"[-\s]+", normalize_hyphens(term))))
        else:
            pieces.append(re.escape(term))
    return re.compile(r"\b(?:" + "|".join(pieces) + r")\b" if pieces else r"(?!)", re.I)


STYLE_RE = term_regex(STYLE_TERMS, flexible=True)
MORPHOLOGY_RE = re.compile(r"\b\w*(?:detailed|photograph|futuris|punk|render|realis|resolution|hdr|unreal|trending)\w*\b", re.I | re.ASCII)
AUTHOR_EXTRACTION_RE = re.compile(r"\bby\s+((?:(?!and\b)[a-z]+)\b(?:\s+(?!and\b)[a-z]+\b){0,2})", re.I)
BLOCKED_RE = term_regex(BLOCKED_TERMS)
PATTERN_RES = {k: re.compile(v, re.I) for k, v in PATTERNS_V3.items()}
CATEGORY_RES = {k: term_regex(v) for k, v in CATEGORY_RULES.items()}
ATTRIBUTION_RE = re.compile(r"\bby\s|\bin the style of\b|\bstyle of\b|\binspired by\b", re.I)
NAME_RE = re.compile(r"\b[A-Z][a-zA-Z]*[ \t]+[A-Z][a-zA-Z]*\b")
ALLOWED = set(string.ascii_letters + string.digits + " .,;:!?\"'()-/&%+")
ROW_REASONS = ("no_fragments", "word_count", "non_ascii_or_punctuation",
               "residual_pattern", "residual_style_term", "residual_morphology",
               "residual_author_dictionary", "blocked_term")
FRAGMENT_REASONS = ("pattern", "style_term", "morphology", "author_dictionary", "attribution", "suspected_name")


def extract_author_dictionary(prompts):
    return sorted({re.sub(r"\s+", " ", match.group(1)).lower()
                   for prompt in prompts for match in AUTHOR_EXTRACTION_RE.finditer(prompt)})


def author_pattern(dictionary):
    # Single-word signatures are recorded but deliberately not used by this rule.
    return term_regex([name for name in dictionary if len(name.split()) >= 2])


@lru_cache(maxsize=1)
def default_author_pattern():
    rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines()]
    return author_pattern(extract_author_dictionary(r["prompt"] for r in rows))


def pattern_hits(text):
    return [key for key, pattern in PATTERN_RES.items() if pattern.search(text)]


def normalize_syntax(prompt):
    # Keep original case here: name detection must precede case folding.
    text = re.sub(r":\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*(?=[)\]}])", "", prompt)
    text = re.sub(r"[()\[\]{}]", "", text)
    text = re.sub(r"--[a-zA-Z][\w-]*(?:\s+(?:-?\d+(?:\.\d+)?(?::\d+)?|https?://\S+|raw|express|standard))*(?=\s|$)", " ", text)
    return normalize_hyphens(text)


def _clean(prompt, authors=None):
    """Return caption, first row rejection, and overlapping fragment diagnostics."""
    authors = default_author_pattern() if authors is None else authors
    fragments = Counter()
    kept = []
    for part in re.split(r"[,.]", normalize_syntax(prompt)):
        original = re.sub(r"\s+", " ", part).strip()
        if not original:
            continue
        lower = original.lower()
        reasons = []
        if pattern_hits(lower):
            reasons.append("pattern")
        if STYLE_RE.search(lower):
            reasons.append("style_term")
        if MORPHOLOGY_RE.search(lower):
            reasons.append("morphology")
        if authors.search(lower):
            reasons.append("author_dictionary")
        if ATTRIBUTION_RE.search(lower):
            reasons.append("attribution")
        if NAME_RE.search(original):
            reasons.append("suspected_name")
        fragments["total"] += 1
        if reasons:
            fragments["dropped"] += 1
            fragments.update(reasons)
        else:
            fragments["kept"] += 1
            kept.append(lower)
    caption = re.sub(r"\s+", " ", ", ".join(kept)).strip(string.punctuation + " ")
    if not caption:
        reason = "no_fragments"
    elif not 4 <= len(re.findall(r"\b[a-zA-Z]+\b", caption)) <= 40:
        reason = "word_count"
    elif any(char not in ALLOWED for char in caption):
        reason = "non_ascii_or_punctuation"
    elif pattern_hits(caption):
        reason = "residual_pattern"
    elif STYLE_RE.search(caption):
        reason = "residual_style_term"
    elif MORPHOLOGY_RE.search(caption):
        reason = "residual_morphology"
    elif authors.search(caption):
        reason = "residual_author_dictionary"
    elif BLOCKED_RE.search(caption):
        reason = "blocked_term"
    else:
        return caption[0].upper() + caption[1:] + ".", None, fragments
    return None, reason, fragments


def clean(prompt: str) -> str | None:
    return _clean(prompt)[0]


def categorize(caption: str) -> str:
    for category, pattern in CATEGORY_RES.items():
        if pattern.search(caption):
            return category
    return "other"


def split_for_group(group_id):
    bucket = int(hashlib.sha256(group_id.encode("utf-8")).hexdigest(), 16) % 10
    return "calibration" if bucket < 2 else "train" if bucket < 8 else "heldout"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collect_candidates(manifest=MANIFEST):
    source_rows = [json.loads(line) for line in Path(manifest).read_text(encoding="utf-8").splitlines()]
    dictionary = extract_author_dictionary(row["prompt"] for row in source_rows)
    authors = author_pattern(dictionary)
    groups = {}
    row_rejections = Counter({k: 0 for k in ROW_REASONS})
    fragments = Counter({k: 0 for k in (*FRAGMENT_REASONS, "total", "dropped", "kept")})
    total = accepted = 0
    for row in source_rows:
        total += 1
        caption, reason, stats = _clean(row["prompt"], authors)
        fragments.update(stats)
        if reason:
            row_rejections[reason] += 1
            continue
        accepted += 1
        candidate = {
            "caption": caption, "category": categorize(caption),
            "split": split_for_group(row["group_id"]), "source": "diffusiondb",
            "group_id": row["group_id"], "image_id": row["image_id"],
            "original_prompt_sha256": hashlib.sha256(row["prompt"].encode("utf-8")).hexdigest(),
            "original_prompt": row["prompt"],
        }
        previous = groups.get(row["group_id"])
        if previous is None or candidate["image_id"] < previous["image_id"]:
            groups[row["group_id"]] = candidate
    return sorted(groups.values(), key=lambda r: r["group_id"]), {
        "stages": {"input_rows": total, "clean_accepted_rows": accepted,
                   "clean_rejected_rows": total - accepted,
                   "unique_clean_groups": len(groups), "duplicate_clean_rows_removed": accepted - len(groups)},
        "row_rejection_counts_first_reason": dict(row_rejections),
        "fragment_counts_overlapping_reasons": dict(fragments),
        "author_dictionary": dictionary, "author_dictionary_size": len(dictionary),
        "author_dictionary_filter_size": sum(len(name.split()) >= 2 for name in dictionary),
    }


def sample_candidates(candidates):
    selected, counts = [], Counter()
    for index in np.random.default_rng(SEED).permutation(len(candidates)):
        row = candidates[int(index)]
        category = row["category"]
        if counts[category] < QUOTAS[category]:
            selected.append(dict(row))
            counts[category] += 1
    selected.sort(key=lambda r: (r["split"], r["category"], r["group_id"]))
    for i, row in enumerate(selected, 1):
        row["content_id"] = f"c{i:04d}"
    return selected


def cross_table(rows):
    return {category: {split: sum(r["category"] == category and r["split"] == split for r in rows)
                       for split in SPLITS} for category in CATEGORIES}


def load_kodak():
    rows, audits, hashes = [], [], {}
    for i in range(1, 25):
        path = KODAK_ROOT / f"kodim{i:02d}.json"
        hashes[str(path)] = sha256(path)
        # Only id and caption are accessed; edits/image/etc. are never used.
        first = json.loads(path.read_text(encoding="utf-8"))[0]
        content_id, caption = first["id"], first["caption"]
        if content_id != f"kodim{i:02d}":
            raise ValueError(f"Unexpected Kodak id in {path}")
        rows.append(dict(content_id=content_id, caption=caption, category=categorize(caption),
                         split="heldout", source="kodak", group_id=None, image_id=None,
                         original_prompt_sha256=None))
        audits.append(dict(content_id=content_id, pattern_hits=pattern_hits(caption),
                           style_term_hits=sorted(set(m.group(0).lower() for m in STYLE_RE.finditer(caption)))))
    return rows, audits, hashes


class CurationStopped(RuntimeError):
    """Hard T1 stop: caller must record this in the handoff."""


def select_review_sample(selected, v1_report):
    excluded = {row["group_id"] for row in v1_report["review_sample"]}
    eligible = [row for row in selected if row["group_id"] not in excluded]
    indices = np.random.default_rng(REVIEW_SEED).choice(len(eligible), min(30, len(eligible)), replace=False)
    review = [{k: eligible[int(i)][k] for k in ("content_id", "caption", "original_prompt", "image_id", "group_id")}
              for i in indices]
    return review, sorted(excluded), len(eligible)


def audit_output_rules(rows, dictionary):
    authors = author_pattern(dictionary)
    checks = {"patterns_v3": lambda t: bool(pattern_hits(t)),
              "style_terms": lambda t: bool(STYLE_RE.search(t)),
              "morphology": lambda t: bool(MORPHOLOGY_RE.search(t)),
              "author_dictionary": lambda t: bool(authors.search(t)),
              "attribution": lambda t: bool(ATTRIBUTION_RE.search(t)),
              "suspected_name": lambda t: bool(NAME_RE.search(t)),
              "blocked_terms": lambda t: bool(BLOCKED_RE.search(t)),
              "word_count": lambda t: not 4 <= len(re.findall(r"\b[a-zA-Z]+\b", t)) <= 40,
              "ascii_and_punctuation": lambda t: any(char not in ALLOWED for char in t)}
    per_content = [{"content_id": row["content_id"],
                    "hits": [key for key, check in checks.items() if check(normalize_hyphens(row["caption"]))]}
                   for row in rows]
    return {"rows_checked": len(rows), "scope": "DiffusionDB only; Kodak retains its source text",
            "rule_hit_counts": {key: sum(key in row["hits"] for row in per_content) for key in checks},
            "per_content": per_content}


def build_report():
    """Build and audit everything in memory before creating an immutable output."""
    candidates, report = collect_candidates()
    if len(candidates) < 200:
        raise CurationStopped(f"Only {len(candidates)} unique clean groups (<200); stop. Stats: {report}")
    selected = sample_candidates(candidates)
    kodak, audits, hashes = load_kodak()
    all_rows = selected + kodak
    available = Counter(r["category"] for r in candidates)
    counts = Counter(r["category"] for r in selected)
    split_counts = {s: sum(r["split"] == s for r in selected) for s in SPLITS}
    # Record both absolute 60:180:60 targets and size-adjusted ratios, never rebalance.
    reference = dict(zip(SPLITS, (60, 180, 60)))
    split_audit = {}
    for split, target in reference.items():
        adjusted = target * len(selected) / 300
        split_audit[split] = dict(actual=split_counts[split], target_300=target,
                                 relative_deviation_from_300=split_counts[split] / target - 1,
                                 size_adjusted_target=adjusted,
                                 relative_deviation_size_adjusted=split_counts[split] / adjusted - 1 if adjusted else None)
    v1_report = json.loads((V1_OUTPUT / "curation.json").read_text(encoding="utf-8"))
    v1_rows = [json.loads(line) for line in (V1_OUTPUT / "contents.jsonl").read_text(encoding="utf-8").splitlines()]
    old_groups = {row["group_id"]: row for row in v1_rows if row["source"] == "diffusiondb"}
    new_groups = {row["group_id"]: row for row in selected}
    common = old_groups.keys() & new_groups.keys()
    review, excluded_review_groups, review_pool_size = select_review_sample(selected, v1_report)
    output_audit = audit_output_rules(selected, report["author_dictionary"])
    if any(output_audit["rule_hit_counts"].values()):
        raise CurationStopped(f"Pre-write output rule audit failed: {output_audit['rule_hit_counts']}")
    report.update({
        "version": "sc-contents-v2", "review_seed": REVIEW_SEED,
        "seed": SEED, "quotas": QUOTAS, "quota_authority": "User/main dispatcher amendment: 35 x 8 + 20, no backfill",
        "candidate_counts": {k: available[k] for k in CATEGORIES},
        "selected_category_counts": {k: counts[k] for k in CATEGORIES},
        "shortfalls": {k: QUOTAS[k] - counts[k] for k in CATEGORIES},
        "cross_table_diffusiondb": cross_table(selected), "cross_table_kodak": cross_table(kodak),
        "cross_table_all": cross_table(all_rows), "split_audit_diffusiondb": split_audit,
        "kodak_style_audit": audits,
        "kodak_style_term_hits": [{"content_id": row["content_id"], "term": term}
                                  for row in audits for term in row["style_term_hits"]],
        "kodak_pattern_hit_count": sum(bool(r["pattern_hits"]) for r in audits),
        "output_rule_audit": output_audit,
        "v1_output_sha256": {name: sha256(V1_OUTPUT / name) for name in ("contents.jsonl", "curation.json", "curation.md")},
        "v1_v2_comparison": {
            "v1_stages": v1_report["stages"], "v2_candidate_stages": dict(report["stages"]),
            "unique_clean_groups_delta": len(candidates) - v1_report["stages"]["unique_clean_groups"],
            "v1_selected": len(old_groups), "v2_selected": len(selected),
            "retained_selected_groups": len(common), "removed_selected_groups": len(old_groups.keys() - new_groups.keys()),
            "added_selected_groups": len(new_groups.keys() - old_groups.keys()),
            "retained_groups_caption_changed": sum(old_groups[g]["caption"] != new_groups[g]["caption"] for g in common),
            "v1_split_counts": {s: sum(row["split"] == s for row in old_groups.values()) for s in SPLITS},
            "v2_split_counts": split_counts,
            "candidate_count_deltas": {k: available[k] - v1_report["candidate_counts"][k] for k in CATEGORIES}},
        "input_sha256": {str(MANIFEST): sha256(MANIFEST), **hashes},
        "rules": {"patterns_v3": PATTERNS_V3, "style_terms": STYLE_TERMS,
                  "blocked_terms": BLOCKED_TERMS, "category_rules": CATEGORY_RULES,
                  "name_regex": NAME_RE.pattern, "morphology_regex": MORPHOLOGY_RE.pattern,
                  "author_extraction_regex": AUTHOR_EXTRACTION_RE.pattern,
                  "author_dictionary_policy": "Record 1-3 consecutive ASCII words after by, stopping at and/punctuation; match only entries of 2+ words case-insensitively at word boundaries",
                  "style_term_matching": "normalize whitespace around hyphens, then treat hyphens and spaces equivalently",
                  "syntax_normalization": "unwrap brackets and numeric weights; remove --parameter syntax; normalize whitespace around hyphens",
                  "row_rejections": "first failing final-caption rule (mutually exclusive)",
                  "fragment_rejections": "overlapping reasons; count a discarded fragment once in dropped",
                  "deduplication": "clean first, then lexicographically smallest accepted image_id per group",
                  "sampling": "sort unique groups, default_rng(seed).permutation, take up to quota per category",
                  "split": "sha256(group_id UTF-8), int hex modulo 10; 0-1 calibration, 2-7 train, 8-9 heldout"},
        "review_sample": review,
        "review_excluded_v1_group_ids": excluded_review_groups, "review_eligible_pool_size": review_pool_size,
    })
    report["stages"].update(selected_diffusiondb=len(selected), kodak=len(kodak), output_rows=len(all_rows))
    return all_rows, report


def curate(output=DEFAULT_OUTPUT):
    output = Path(output).resolve()
    if output != DEFAULT_OUTPUT.resolve():
        raise ValueError(f"T1 v2 write scope permits only {DEFAULT_OUTPUT}")
    if output.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {output}")
    all_rows, report = build_report()
    output.mkdir(parents=True, exist_ok=False)
    with (output / "contents.jsonl").open("x", encoding="utf-8") as stream:
        for row in all_rows:
            stream.write(json.dumps({k: v for k, v in row.items() if k != "original_prompt"}, ensure_ascii=False) + "\n")
    (output / "curation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "curation.md").write_text(render_report(report), encoding="utf-8")
    return report


def render_report(report):
    lines = ["# T1 v2 中性内容集筛选记录", "", f"抽样种子：{SEED}；复核样本种子：{REVIEW_SEED}。配额按主调度裁定：8 类各 35，other 20；不足不补位。",
             "", "## 流水统计", "", "```json", json.dumps(report["stages"], indent=2), "```",
             "", "## 过滤统计", "", "整条淘汰按第一个失败规则计数，互斥；片段丢弃原因允许重叠，不能相加当作丢弃总数。", "", "```json",
             json.dumps({k: report[k] for k in ("row_rejection_counts_first_reason", "fragment_counts_overlapping_reasons")}, indent=2), "```",
             "", "## DiffusionDB 题材与划分", "", "|题材|候选|配额|已取|缺口|calibration|train|heldout|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in CATEGORIES:
        values = [report["candidate_counts"][k], QUOTAS[k], report["selected_category_counts"][k], report["shortfalls"][k]]
        values += [report["cross_table_diffusiondb"][k][s] for s in SPLITS]
        lines.append("|" + k + "|" + "|".join(map(str, values)) + "|")
    lines += ["", "## 划分偏差", "", "原始 60:180:60 目标与按实际样本量缩放的比例同时记录；±15% 均按相对目标数量理解。不调整哈希分配。", "", "```json",
              json.dumps(report["split_audit_diffusiondb"], indent=2), "```", "", "## Kodak 审计", "",
              "24 条均保留原文并归入 heldout，不占用 DiffusionDB 配额。Kodak 只要求 PATTERNS_V3 零命中；kodim02、kodim15、kodim24 的 paint/painted 描述物体涂漆或彩绘，保留并审计，不作为风格词失败。", "", "```json",
              json.dumps({k: report[k] for k in ("cross_table_kodak", "kodak_pattern_hit_count", "kodak_style_term_hits", "kodak_style_audit")}, ensure_ascii=False, indent=2), "```",
              "", "## 新规则与全量输出审计", "",
              f"从全部 9947 条原始提示词提取署名词典，共 {report['author_dictionary_size']} 项；其中 {report['author_dictionary_filter_size']} 项含两个及以上词，参与过滤。单词署名记录但不由该通用规则过滤。完整词典见 curation.json。",
              "", "构词正则：`" + MORPHOLOGY_RE.pattern + "`。先规范化连字符，再同时匹配空格和连字符形式。", "", "```json",
              json.dumps({"rows_checked": report["output_rule_audit"]["rows_checked"], "rule_hit_counts": report["output_rule_audit"]["rule_hit_counts"]}, indent=2), "```",
              "", "## v1 与 v2 差异", "", "v1 已作废，其三份原始输出保持原样；此处 content_id 属于 v2，跨版本比较以 group_id 为准。", "", "```json",
              json.dumps(report["v1_v2_comparison"], indent=2), "```",
              "", "## 输入 SHA256", "", "```json", json.dumps(report["input_sha256"], ensure_ascii=False, indent=2), "```",
              "", "## 固定种子抽取的 30 条人工复核样本", "", f"种子 {REVIEW_SEED}，已按 group_id 排除 v1 的全部 30 条复核样本；可抽样候选数 {report['review_eligible_pool_size']}。以下样本供主调度人工复核，不代表已经人工通过。"]
    for row in report["review_sample"]:
        lines += ["", f"### {row['content_id']}", "", f"- image_id：`{row['image_id']}`", f"- group_id：`{row['group_id']}`",
                  "- 清洗后：" + json.dumps(row["caption"], ensure_ascii=False),
                  "- 原始提示词：" + json.dumps(row["original_prompt"], ensure_ascii=False)]
    lines += ["", "## 规则与局限", "", "词表、构词和署名字典覆盖可识别模式；不在词典的小写未知作者、隐含风格与描述完整性仍需人工检查。by 后的描述性文字也可能进入词典，保守过滤允许误伤。",
              "扩展词表会损失内容（例如 clay、ink、lighting 等），遵循宁少勿脏。题材严格按规定的优先级匹配，可能被前置类别抢占。",
              "clean 不适用于 Kodak；Kodak 只做风格审计，命中不改写。全部规则常量保存在 curation.json。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        report = curate(args.output)
    except (FileExistsError, CurationStopped, ValueError) as error:
        parser.exit(1, str(error) + "\n")
    print(json.dumps({k: report[k] for k in ("stages", "shortfalls", "kodak_pattern_hit_count")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
