"""Verify and stage the frozen Kodak24 Route 4 inputs and historical dual-arm outputs."""

import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from PIL import Image

HERE = Path(__file__).resolve().parent
ROUTES = HERE.parent
ROOT = ROUTES.parents[1]
PREVIOUS = ROUTES / "input"
INPUT = HERE / "input"
RESULT = ROOT / "results/omni22/kodak24-vaaf"
WORK = ROOT / "work/omni22/kodak24-vaaf"
REUSED = {"kodim03", "kodim13", "kodim23"}
SHARED_MODEL = "62f120a5a3452ec6a7f5a6fba1890f3cd2e33776e613e881e1c78078047bc531"
sys.path.insert(0, str(ROOT))
from style_condition.phase2_packet import read_packet


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_file(path):
    return json.loads(path.read_bytes())


def rows(path, key):
    return {row[key]: row for row in map(json.loads, path.read_bytes().splitlines())}


def require(condition, context):
    if not condition:
        raise ValueError(f"Verification failed for {context}")


def verified(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, path)
    return data


def stage(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        require(path.read_bytes() == data, path)
        return
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_bytes(data)
    pending.replace(path)


def stage_json(path, data):
    stage(path, (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def prepare_sources(manifest):
    catalog = json_file(WORK / "inputs/sources.json")
    transports = json_file(RESULT / "transport.json")
    sender_manifest = rows(WORK / "sender-manifest.jsonl", "source_id")
    sender_log = RESULT / "sender/sender.jsonl"
    old_fit = json_file(PREVIOUS / "content/fit_provenance.json")
    sender_sha = digest(sender_log.read_bytes())
    require(sender_sha == old_fit["original_sender_log_sha256"], sender_log)
    fits = rows(sender_log, "source_id")
    historical = {row["id"]: row for row in manifest["sources"]}
    expected_sources = {f"kodim{i:02d}" for i in range(1, 25)}
    require(set(historical) == REUSED, "historical source IDs")
    require({row["source_id"] for row in catalog} == set(transports) ==
            set(sender_manifest) == set(fits) == expected_sources and len(catalog) == 24,
            "Kodak24 source IDs")

    sources = []
    fit_index = {}
    for entry in catalog:
        key = entry["source_id"]
        caption = entry["caption"]
        dims = (entry["width"], entry["height"])
        transport = transports[key]
        sender = sender_manifest[key]
        fit = fits[key]
        source_hash = entry["source_sha256"]
        source_path = WORK / "inputs" / entry["path"]
        source_bytes = verified(source_path, source_hash)
        require(len(source_bytes) == entry["bytes"], source_path)
        with Image.open(source_path) as image:
            require(image.size == dims and image.format == "PNG" and image.mode == "RGB", source_path)
        require(sender["caption"] == caption and
                (sender["receiver_width"], sender["receiver_height"]) == dims and
                sender["condition"] == fit["condition"] == "neutral" and
                sender["source_sha256"] == fit["source_sha256"] == transport["source_sha256"] == source_hash,
                key)
        require(fit["teacher_latent_rms_from_source"] == 0 and fit["adapter_targets"] == 240 and
                len(fit["losses"]) == 200 and len(fit["packets"]) == 1, key)
        packet_path = RESULT / "packets" / transport["file"]
        packet_hash = transport["sha256"]
        packet_bytes = verified(packet_path, packet_hash)
        meta, _, _ = read_packet(packet_path)
        require(len(packet_bytes) == transport["bytes"] and
                all(transport[field] == value for field, value in fit["packets"][0].items()) and
                meta["shared_model"] == SHARED_MODEL and meta["caption"] == caption and
                (meta["source_width"], meta["source_height"]) == dims and
                (meta["width"], meta["height"]) == dims and
                (meta["rank"], meta["size"], meta["projection_seed"], meta["bits"], meta["seed"])
                == (1, 32768, 0, 8, 42), packet_path)
        receiver_path = RESULT / f"receiver/records/{key}__No_Style.json"
        receiver_bytes = receiver_path.read_bytes()
        record = json.loads(receiver_bytes)
        require(record["status"] == "decoded" and record["style_id"] == "No_Style" and
                record["source_id"] == key and record["packet"] == transport["file"] and
                record["packet_bytes"] == len(packet_bytes) and record["packet_sha256"] == packet_hash and
                record["prompt"] == caption and (record["width"], record["height"]) == dims, receiver_path)
        verified(RESULT / "receiver" / record["png"], record["png_sha256"])
        row = dict(id=key, path=f"sources/{key}.png", caption=caption, sha256=source_hash,
                   width=dims[0], height=dims[1], source_url=entry["source_url"])
        fit_record = dict(source_sha256=source_hash, condition=fit["condition"],
                          adapter_targets=fit["adapter_targets"],
                          teacher_latent_rms_from_source=fit["teacher_latent_rms_from_source"],
                          packet_sha256=packet_hash, updates=len(fit["losses"]),
                          initial_loss=fit["losses"][0], final_loss=fit["losses"][-1],
                          source_bytes_match=True)
        if key in REUSED:
            require(row == historical[key] and fit_record == old_fit["fits"][key], key)
            verified(PREVIOUS / row["path"], source_hash)
            verified(PREVIOUS / f"content/{key}.vup", packet_hash)
            require(json_file(PREVIOUS / f"content/{key}.json") == record, key)
        stage(INPUT / row["path"], source_bytes)
        stage(INPUT / f"content/{key}.vup", packet_bytes)
        stage(INPUT / f"content/{key}.json", receiver_bytes)
        sources.append(row)
        fit_index[key] = fit_record
    stage_json(INPUT / "content/fit_provenance.json",
               dict(old_fit, fits=fit_index))
    return sources, fit_index


def reuse_outputs(sources, styles, fits, prompts):
    historical = ROUTES / "out/route4"
    target = ROUTES / "out/full24_baseline"
    records = {}
    for source in sources:
        key = source["id"]
        if key not in REUSED:
            continue
        records[key] = {}
        for style in styles:
            style_id = style["id"]
            base = historical / key / style_id
            sidecar = base.with_suffix(".json").read_bytes()
            record = json.loads(sidecar)
            expected = dict(source_id=key, style_id=style_id, arm="both",
                            width=576, height=384, output_size=[576, 384],
                            seed=42, denoise_steps=18, sigma=0.62, cfg=2.8, native_cfg=False,
                            content_gain=1, style_gain=3, caption=source["caption"],
                            positive_prompt=f"{prompts[style_id]} {source['caption']}",
                            negative_prompt="", layers=240, content_profile=[1, 32768, 0],
                            style_profile=[4, 4096, 0], sampler="linear flow Euler",
                            content_sha256=fits[key]["packet_sha256"], style_sha256=style["bank_sha256"],
                            anchor_sha256=source["sha256"])
            require(all(record[field] == value for field, value in expected.items()) and
                    record["runtime"]["shared_model"] == SHARED_MODEL, base)
            png = verified(base.with_suffix(".png"), record["output_sha256"])
            bundle = base.with_suffix(".zip").read_bytes()
            with ZipFile(base.with_suffix(".zip")) as archive:
                require(sorted(archive.namelist()) ==
                        ["content.vup", "generation.json", "source.png", "style.vup"] and
                        json.loads(archive.read("generation.json")) == record and
                        digest(archive.read("content.vup")) == record["content_sha256"] and
                        digest(archive.read("style.vup")) == record["style_sha256"] and
                        digest(archive.read("source.png")) == record["anchor_sha256"], base)
            for suffix, data in ((".png", png), (".json", sidecar), (".zip", bundle)):
                stage((target / key / style_id).with_suffix(suffix), data)
            records[key][style_id] = {"png_sha256": digest(png), "json_sha256": digest(sidecar),
                                      "zip_sha256": digest(bundle)}
    return records


def main():
    manifest = json_file(PREVIOUS / "manifest.json")
    prompt_file = PREVIOUS / "style_prompts.json"
    prompt_bytes = prompt_file.read_bytes()
    require(prompt_bytes == (WORK / "inputs/styles.json").read_bytes(), prompt_file)
    prompts = json.loads(prompt_bytes)
    styles = manifest["styles"]
    require(len(styles) == 22 and {style["id"] for style in styles} == set(prompts), "style IDs")
    for row in styles:
        bank_path = PREVIOUS / row["bank"]
        bank_bytes = verified(bank_path, row["bank_sha256"])
        meta, _, _ = read_packet(bank_path)
        require(meta["shared_model"] == SHARED_MODEL and
                (meta["rank"], meta["size"], meta["projection_seed"]) == (4, 4096, 0), bank_path)
        stage(INPUT / row["bank"], bank_bytes)
        for ref in row["refs"]:
            stage(INPUT / ref["path"], verified(PREVIOUS / ref["path"], ref["sha256"]))
    stage(INPUT / "style_prompts.json", prompt_bytes)
    sources, fits = prepare_sources(manifest)
    stage_json(INPUT / "manifest.json", dict(manifest, sources=sources))
    reused = reuse_outputs(sources, styles, fits, prompts)
    portrait = [row["id"] for row in sources if row["height"] > row["width"]]
    stage_json(HERE / "preparation.json", {
        "source_count": len(sources), "style_count": len(styles),
        "prompt_file_sha256": digest(prompt_bytes), "portrait_sources": portrait,
        "historical_outputs": reused,
    })
    print(f"Verified {len(sources)} sources, {len(styles)} styles and "
          f"{sum(map(len, reused.values()))} historical dual-arm outputs.")
    print("Portrait sources:", ", ".join(portrait))


if __name__ == "__main__":
    main()
