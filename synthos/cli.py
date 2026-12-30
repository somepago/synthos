"""Generate variations or compare image conditioning with a noisy collage start."""

import argparse
import hashlib
import json
from importlib.metadata import version
from itertools import product
from pathlib import Path

from PIL import Image, ImageOps

from .engine import Engine, output_size

TURBO = "Tongyi-MAI/Z-Image-Turbo"
BASE = "Tongyi-MAI/Z-Image"
VL = "Qwen/Qwen3-VL-4B-Instruct"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "images", nargs="*", type=Path, help="One or more input files, run independently"
    )
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument(
        "--reference",
        type=Path,
        action="append",
        default=[],
        help="Extra image for the same VL context. Repeat for more references.",
    )
    p.add_argument("--prompt", default="", help="Optional instruction after the images")
    p.add_argument("--mode", choices=["vision", "text", "both"], default=None)
    p.add_argument("--layer", type=int, nargs="+", default=[34], help="Decoder blocks 0–35")
    p.add_argument("--dropout", type=float, nargs="+", default=[0.0])
    p.add_argument("--mask-seed", type=int, default=7)
    p.add_argument("--seed", type=int, nargs="+", default=[42])
    p.add_argument(
        "--skip",
        type=int,
        nargs="+",
        default=[0],
        help="Steps to skip before starting from the noised input. Zero starts at noise.",
    )
    p.add_argument(
        "--size", type=int, default=768, help="Output long edge, rounded to a multiple of 16"
    )
    p.add_argument("--vl-size", type=int, default=768, help="Square root of per-image VL pixel cap")
    p.add_argument(
        "--base", action="store_true", help="Use Base weights and defaults instead of Turbo"
    )
    p.add_argument("--model", help="Z-Image Diffusers checkpoint directory or model ID")
    p.add_argument("--vl-model", default=VL, help="Qwen3-VL model directory or ID")
    p.add_argument(
        "--native-vl", action="store_true", help="Control using the original VL language weights"
    )
    p.add_argument("--guidance", type=float, help="Diffusers guidance scale (0 disables CFG)")
    p.add_argument("--steps", type=int)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    args.mode = args.mode or ("vision" if args.images else "text")
    args.model = args.model or (BASE if args.base else TURBO)
    if args.steps is None:
        args.steps = 50 if args.base else 8
    if args.guidance is None:
        args.guidance = 4.0 if args.base else 0.0
    if not args.images and (args.mode != "text" or any(args.skip) or not args.prompt):
        p.error("Supply a source image or use --prompt with a pure-noise text start")
    if args.mode == "text" and (args.reference or args.dropout != [0.0]):
        p.error("--reference and --dropout require vision conditioning")
    if any(not 0 <= x <= 1 for x in args.dropout) or any(not 0 <= x < 36 for x in args.layer):
        p.error("Use dropout in [0, 1] and layer in [0, 35]")
    if any(not 0 <= x < args.steps for x in args.skip):
        p.error("Each skip must be between zero and steps minus one")
    if args.size < 16 or args.vl_size < 32 or args.guidance < 0:
        p.error("Use size >=16, vl-size >=32 and nonnegative guidance")
    if any(not x.is_file() for x in args.images + args.reference):
        p.error("All image and reference paths must be files")
    names = [x.stem for x in args.images] or ["text"]
    for values in (names, args.seed, args.skip, args.layer, [f"{x:g}" for x in args.dropout]):
        if len(set(values)) != len(values):
            p.error("Duplicate stems or parameters would overwrite output files")
    if any((args.out / name).exists() for name in names):
        p.error("Output already exists. Choose a new --out directory")
    return args


def read_image(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def run_scene(engine, source, args):
    out = args.out / (source.stem if source else "text")
    out.mkdir(parents=True, exist_ok=False)
    images = [read_image(p) for p in [source, *args.reference] if p]
    size = output_size(images[0].size if images else (1, 1), args.size)
    clean = engine.clean_latent(images[0], size) if any(args.skip) else None
    negative = None
    if args.guidance:
        negative = engine.conditions([], "", [34], args.vl_size**2)[34]
    meta = {
        "inputs": [
            {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in [source, *args.reference]
            if p
        ],
        "model": args.model,
        "vl_model": args.vl_model,
        "splice": not args.native_vl,
        "prompt": args.prompt,
        "size": size,
        "vl_max_pixels": args.vl_size**2,
        "steps": args.steps,
        "guidance": args.guidance,
        "mask_seed": args.mask_seed,
        "packages": {p: version(p) for p in ("torch", "transformers", "diffusers", "pillow")},
        "runs": [],
    }
    modes = ("text", "vision") if args.mode == "both" else (args.mode,)
    for mode in modes:
        references = images if mode == "vision" else []
        conditions = engine.conditions(references, args.prompt, args.layer, args.vl_size**2)
        rates = args.dropout if references else [0.0]
        for layer, rate in product(args.layer, rates):
            cond = conditions[layer].thin(rate, args.mask_seed)
            for seed, skip in product(args.seed, args.skip):
                name = f"{mode}-L{layer}-d{rate:g}-skip{skip}-s{seed}.png"
                result, sigmas = engine.draw(
                    cond,
                    size,
                    steps=args.steps,
                    skip=skip,
                    seed=seed,
                    clean=clean,
                    negative=negative,
                    guidance=args.guidance,
                )
                result.save(out / name)
                meta["runs"].append(
                    {
                        "output": name,
                        "condition": mode,
                        "layer": layer,
                        "dropout": rate,
                        "seed": seed,
                        "skip": skip,
                        "sigmas": sigmas,
                        "vision_before": int(conditions[layer].image_rows.sum()),
                        "vision_after": int(cond.image_rows.sum()),
                        "rows": len(cond.features),
                    }
                )
                tmp = out / "run.json.tmp"
                tmp.write_text(json.dumps(meta, indent=2) + "\n")
                tmp.replace(out / "run.json")
                print(out / name, flush=True)


def main(argv=None):
    args = parse_args(argv)
    engine = Engine(
        args.model,
        args.vl_model,
        device=args.device,
        offline=args.offline,
        native_vl=args.native_vl,
    )
    for path in args.images or [None]:
        run_scene(engine, path, args)
