"""Fit or transfer native Qwen UniLoRA vectors while binding neutral raster anchors."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from . import anchor_qwen_trial as anchored, phase2_packet as vup
from .anchor_qwen_trial import digest, require
from .phase3_cloud import assert_same_json, atomic_bytes, atomic_json, run_lock


def load(path):
    return json.loads(path.read_bytes())


def rewrite_adapter(template, anchor):
    """Bind identical quantized adapter codes to a different neutral source header."""
    _, template_edge = vup.PREFIX.unpack_from(template)
    _, anchor_edge = vup.PREFIX.unpack_from(anchor)
    group = vup.PREFIX.size
    from_header = json.loads(template[group:group + template_edge])
    to_header = json.loads(anchor[group:group + anchor_edge])
    for field in ("shared_model", "rank", "size", "bits", "projection_seed"):
        require(from_header[field] == to_header[field], f"Shared vector projection differs: {field}")
    to_header["scale"] = from_header["scale"]
    vup.validate_header(to_header)
    fields = vup.canonical_json(to_header)
    codes = template[group + template_edge:-vup.CHECKSUM_BYTES]
    result = vup.PREFIX.pack(vup.MAGIC, len(fields)) + fields + codes
    return result + bytes.fromhex(digest(result))


def write_destination(out, template, template_vector, capsule, capsule_info, gain):
    anchor_vup, webp, sigma, _, _ = anchored.envelope_parts(capsule)
    data = anchored.frame(rewrite_adapter(template, anchor_vup), webp, sigma, gain)
    identifier = digest(data)
    path = out / "packets" / f"{identifier}.vaw"
    atomic_bytes(path, data)
    _, vector, _, info = anchored.read_anchor_packet(path)
    require(np.array_equal(vector, template_vector) and info["webp_sha256"] == capsule_info["webp_sha256"],
            "Repacked source changed the native fitted vector or the source content anchor")
    return info


def repack(args):
    from_file = args.template / "fit-index.json"
    if args.mode == "joint":
        protocol = load(args.template / "fit-protocol.json")
        require(protocol["fitting"] == "source-balanced joint UniLoRA" and len(protocol["source_ids"]) >= 2,
                "Template does not establish jointly fitted source coverage")
    targets = {row["job"]["condition"]: row for row in load(from_file)}
    require(len(targets) == len(load(from_file)) and "No_Style" in targets, "Choose a one-vector-per-condition template")
    if args.style:
        require(len(set(args.style)) == len(args.style) and set(args.style) <= targets.keys(), "Missing target vector")
        targets = {k: targets[k] for k in ("No_Style", *[s for s in args.style if s != "No_Style"])}
    prepared = args.prepared / "sender-preflight.json"
    sources = {row["source_id"]: row for row in load(prepared)["source_packets"]}
    chosen = args.source or list(sources)
    require(len(chosen) == len(set(chosen)) and set(chosen) <= sources.keys(), "Unknown or duplicate destination sources")
    with run_lock(args.out):
        assert_same_json(args.out / "packet-protocol.json", {"mode": args.mode, "source_ids": chosen,
                         "template_index_sha256": vup.file_sha256(from_file), "prepared_sha256": vup.file_sha256(prepared),
                         "conditions": list(targets), "zero_vector_control": args.zero_control,
                         "all_payload_bytes_counted": True})
        index = []
        for condition, target in targets.items():
            reference = target["new"]
            packet_path = args.template / "packets" / f"{reference['packet_sha256']}.vaw"
            _, vector, _, meta = anchored.read_anchor_packet(packet_path)
            require(meta == reference, "Fitted template differs")
            inner, _, template_sigma, gain, _ = anchored.envelope_parts(packet_path.read_bytes())
            for source in chosen:
                expected = sources[source]["initial_native_capsule"]
                capsule = args.prepared / "packets" / f"{expected['packet_sha256']}.vaw"
                _, _, _, info = anchored.read_anchor_packet(capsule)
                require(info == expected and template_sigma == info["sigma"], "Prepared capsule or frozen sigma differs")
                result = write_destination(args.out, inner, vector, capsule.read_bytes(), info, gain)
                index.append({"source_id": source, "condition": condition, "template_packet_sha256": meta["packet_sha256"],
                              "receiver_packet": result})
        if args.zero_control:
            common_gains = {r["receiver_packet"].get("adapter_gain") for r in index}
            require(len(common_gains) == 1, "Zero control requires a common adapter gain")
            gain = next(iter(common_gains))
            for source in chosen:
                expected = sources[source]["initial_native_capsule"]
                capsule = args.prepared / "packets" / f"{expected['packet_sha256']}.vaw"
                _, vector, _, info = anchored.read_anchor_packet(capsule)
                require(info == expected and not np.any(vector), "Prepared control capsule must be zero")
                inner, webp, sigma, _, _ = anchored.envelope_parts(capsule.read_bytes())
                data = anchored.frame(inner, webp, sigma, gain)
                path = args.out / "packets" / f"{digest(data)}.vaw"
                atomic_bytes(path, data)
                _, _, _, result = anchored.read_anchor_packet(path)
                index.append({"source_id": source, "condition": "zero_vector_control",
                              "template_packet_sha256": None, "receiver_packet": result})
        assert_same_json(args.out / "transfer-index.json", index)
    print(f"Verified {len(index)} actual transfer envelopes with full quantized vectors and neutral content anchors.", flush=True)


def merge(args):
    unique, files = {}, []
    protocol_fields = ("shared_model", "torch", "fitting", "source_ids", "sigma", "gain", "lr",
                       "updates_per_condition", "gradient_clip")
    settings, provenance = None, []
    with run_lock(args.out):
        for branch in args.run:
            protocol = branch / "fit-protocol.json"
            values = load(protocol)
            fixed = {k: values[k] for k in protocol_fields}
            require(fixed["fitting"] == "source-balanced joint UniLoRA", f"Not a jointly trained vector bank: {branch}")
            if settings is None:
                settings = fixed
            require(settings == fixed, f"Incompatible jointly trained vectors: {branch}")
            receipt = branch / "fit-index.json"
            records = load(receipt)
            require({r["job"]["condition"] for r in records} == set(values["conditions"]), f"Incomplete branch: {branch}")
            provenance.append({"protocol_sha256": vup.file_sha256(protocol), "index_sha256": vup.file_sha256(receipt)})
            for record in records:
                condition, info = record["job"]["condition"], record["new"]
                require(condition not in unique and record["source_ids"] == fixed["source_ids"],
                        f"Duplicate condition or different source coverage: {condition}")
                source = branch / "packets" / f"{info['packet_sha256']}.vaw"
                _, _, _, found = anchored.read_anchor_packet(source)
                require(found == info and found["sigma"] == fixed["sigma"] and found["adapter_gain"] == fixed["gain"],
                        f"Joint packet differs from receipt: {source}")
                files.append(source)
                unique[condition] = record
        require("No_Style" in unique, "Merged vector bank requires a jointly fitted neutral condition")
        if args.all_styles:
            # The merge runs on a packet-only machine without sender raster
            # dependencies. Check the complete official class roster directly.
            expected = {"No_Style", "3D_Chibi", "American_Cartoon", "Chinese_Ink", "Clay_Toy",
                        "Fabric", "Ghibli", "Irasutoya", "Jojo", "LEGO", "Line", "Macaron",
                        "Oil_Painting", "Origami", "Paper_Cutting", "Picasso", "Pixel", "Poly",
                        "Pop_Art", "Rick_Morty", "Snoopy", "Van_Gogh", "Vector"}
            require(set(unique) == expected, "Missing or unexpected target conditions")
        assert_same_json(args.out / "fit-protocol.json", {**settings, "conditions": list(unique), "merged_runs": provenance})
        for source in files:
            atomic_bytes(args.out / "packets" / source.name, source.read_bytes())
        assert_same_json(args.out / "fit-index.json", list(unique.values()))
    print(f"Merged {len(unique)} complete and independently trained condition packets.", flush=True)


def source_examples(args, rows):
    result = []
    for row in rows:
        path = args.inputs / "packets" / f"{row['packet_sha256']}.vaw"
        header, _, anchor, meta = anchored.read_anchor_packet(path)
        require(all(header[k] == v for k, v in anchored.FIXED.items()) and meta["packet_sha256"] == row["packet_sha256"],
                f"Training packet or profile differs: {path}")
        target_path = args.teachers / row["target"]
        require(vup.file_sha256(target_path) == row["target_sha256"], f"Teacher differs: {target_path}")
        with Image.open(target_path) as im:
            require(im.format == "PNG" and im.size == anchor.size, f"Teacher geometry differs: {target_path}")
            target = im.convert("RGB")
        result.append((row, header, anchor, meta, target, path))
    return result


def fit_joint(backend, examples, cache, args):
    torch = anchored.codec.torch
    model = backend.model
    theta = model.unilora_theta_d["default"]
    paths, base_errors = [], {}
    for row, header, anchor, meta, target, _ in examples:
        backend.vae.to("cuda")
        embedding = [t.cuda() for t in cache[header["caption"]]]
        grid, states, velocities, errors, _, _ = anchored.aligned_target_trajectory(
            backend, header, anchor, target, args.sigma / 100, embedding)
        paths.append((backend.shapes, embedding, grid, states, velocities))
        base_errors[row["source_id"]] = errors
    anchored.codec.onevector.set_strength(model, args.gain)
    model.train()
    if hasattr(model, "enable_gradient_checkpointing"):
        model.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW([theta], lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(42)
    records = []
    while len(records) < args.updates:
        # Each source receives exactly one update per round despite unequal image areas.
        time_orders = [rng.permutation(len(path[3])) for path in paths]
        for times in zip(*time_orders):
            for source_index in rng.permutation(len(paths)):
                shape, embedding, grid, states, velocities = paths[source_index]
                t = times[source_index]
                backend.shapes = shape
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=backend.dtype):
                    prediction = backend.predict(states[t], grid[t].reshape(1).to(backend.dtype), embedding)
                    loss = (prediction - velocities[t]).square().mean()
                require(torch.isfinite(loss).item(), "Nonfinite joint velocity loss")
                loss.backward()
                gradient = torch.nn.utils.clip_grad_norm_([theta], args.clip, error_if_nonfinite=True)
                optimizer.step()
                records.append({"source_id": examples[source_index][0]["source_id"], "time_index": int(t),
                                "loss": loss.item(), "preclip_gradient_norm": gradient.item()})
                if len(records) == args.updates:
                    break
            if len(records) % (20 * len(examples)) == 0 or len(records) == args.updates:
                print("joint updates", len(records), "last loss", records[-1]["loss"], flush=True)
            if len(records) == args.updates:
                break
    model.eval()
    vector = theta.detach().cpu().numpy().copy()
    model.zero_grad(set_to_none=True)
    return vector, {"base_velocity_mse_by_source": base_errors, "training_updates": records}


def learn(args):
    teacher_file = args.teachers / "teacher-jobs.json"
    rows = [r for r in load(teacher_file) if r["partition"] == args.partition and r["sigma"] == args.sigma]
    sources = sorted({r["source_id"] for r in rows})
    require(len(sources) >= 2 and args.updates % len(sources) == 0 and 1 <= args.updates <= 5000, "Need an exactly balanced source budget")
    requested = args.style or sorted({r["condition"] for r in rows if r["condition"] != "No_Style"})
    conditions = list(requested) if args.skip_neutral else ["No_Style", *requested]
    require(bool(requested) and len(conditions) == len(set(conditions)) and all(anchored.SAFE_ID.fullmatch(s) for s in conditions),
            "Choose distinct linked target conditions")
    grouped = {style: sorted((r for r in rows if r["condition"] == style), key=lambda r: r["source_id"]) for style in conditions}
    require(all([r["source_id"] for r in subset] == sources for subset in grouped.values()), "Each condition must cover the same sources")
    runtime = anchored.gpu_identity(args)
    with run_lock(args.out):
        assert_same_json(args.out / "fit-protocol.json", {**runtime, "shared_module_sha256": vup.file_sha256(__file__),
                         "fitting": "source-balanced joint UniLoRA", "source_ids": sources,
                         "sigma": args.sigma, "gain": args.gain, "lr": args.lr, "updates_per_condition": args.updates,
                         "gradient_clip": args.clip, "teacher_manifest_sha256": vup.file_sha256(teacher_file),
                         "conditions": conditions})
        examples = {style: source_examples(args, subset) for style, subset in grouped.items()}
        backend, cache = anchored.load_backend(args, [h["caption"] for subset in examples.values() for _, h, *_ in subset])
        initial = anchored.codec.onevector.state(backend.model)
        records = []
        for style, subset in examples.items():
            receipt = args.out / "fits" / f"{style}.json"
            if receipt.exists():
                record = load(receipt)
                _, _, _, actual = anchored.read_anchor_packet(args.out / "packets" / f"{record['new']['packet_sha256']}.vaw")
                require(record["new"] == actual and record["job"]["condition"] == style
                        and record["source_ids"] == sources, f"Cached joint vector differs: {style}")
            else:
                print("jointly fitting", style, sources, flush=True)
                anchored.codec.onevector.load(backend.model, initial)
                vector, stats = fit_joint(backend, subset, cache, args)
                row, header, _, info, _, origin = subset[0]
                _, webp, sigma, _, _ = anchored.envelope_parts(origin.read_bytes())
                with tempfile.TemporaryDirectory() as tmp:
                    inner = Path(tmp) / "adapter.vup"
                    vup.write_packet(inner, vector, **{k: v for k, v in header.items() if k not in ("size", "scale")})
                    data = anchored.frame(inner.read_bytes(), webp, sigma, args.gain)
                packet = args.out / "packets" / f"{digest(data)}.vaw"
                atomic_bytes(packet, data)
                _, _, _, saved = anchored.read_anchor_packet(packet)
                require(saved["webp_sha256"] == info["webp_sha256"], "Joint representative packet lost its source anchor")
                record = {"job": row, "source_ids": sources, "new": saved, **stats}
                atomic_json(receipt, record)
            records.append(record)
        atomic_json(args.out / "fit-index.json", records)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    p = sub.add_parser("repack")
    for field in ("prepared", "template", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--mode", choices=("joint", "single"), required=True)
    p.add_argument("--source", action="append")
    p.add_argument("--style", action="append")
    p.add_argument("--zero-control", action="store_true")
    p = sub.add_parser("merge")
    p.add_argument("--run", action="append", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--all-styles", action="store_true")
    p = sub.add_parser("learn")
    for field in ("teachers", "inputs", "out", "model", "upstream", "vaa"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--partition", default="development")
    p.add_argument("--style", action="append")
    p.add_argument("--skip-neutral", action="store_true")
    p.add_argument("--sigma", type=int, choices=anchored.STRENGTHS, default=45)
    p.add_argument("--gain", type=int, choices=anchored.GAINS, default=4)
    p.add_argument("--updates", type=int, default=201)
    p.add_argument("--lr", type=float, default=.015)
    p.add_argument("--clip", type=float, default=1.)
    args = cli.parse_args()
    if args.action == "learn":
        args.model, args.upstream, args.vaa = args.model.resolve(), args.upstream.resolve(), args.vaa.resolve()
        require(0 < args.lr <= .1 and 0 < args.clip <= 10, "Invalid optimizer settings")
        learn(args)
    elif args.action == "repack":
        repack(args)
    else:
        merge(args)


if __name__ == "__main__":
    main()
