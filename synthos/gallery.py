"""Build a contact sheet from a scene's run.json, without importing any models."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def contact_sheet(folder, columns=3, tile=320):
    meta = json.loads((folder / "run.json").read_text())
    runs = meta["runs"]
    columns = min(columns, len(runs))
    if columns < 1:
        raise ValueError("Need runs and a positive column count")
    rows = (len(runs) + columns - 1) // columns
    out = Image.new("RGB", (columns * tile, rows * (tile + 48)), "#f7f6f0")
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=14)
    for i, run in enumerate(runs):
        name = run["output"]
        if Path(name).name != name:
            raise ValueError("Expected a filename in this scene folder")
        x, y = (i % columns) * tile, (i // columns) * (tile + 48)
        with Image.open(folder / name) as im:
            im.thumbnail((tile - 4, tile - 4), Image.Resampling.LANCZOS)
            out.paste(im, (x + (tile - im.width) // 2, y + (tile - im.height) // 2))
        mode = "Text" if run["condition"] == "text" else f"Vision, drop {run['dropout']:.0%}"
        label = f"{mode}   /   L{run['layer']}   /   seed {run['seed']}"
        schedule = f"Start sigma {run['sigmas'][0]:.3f}   /   {len(run['sigmas']) - 1} steps"
        draw.text((x + 8, y + tile), label, fill="#20201d", font=font)
        draw.text((x + 8, y + tile + 19), schedule, fill="#545451", font=font)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path, nargs="+")
    parser.add_argument("--columns", type=int, default=3)
    args = parser.parse_args()
    for folder in args.scenes:
        contact_sheet(folder, args.columns).save(folder / "comparison.jpg", quality=94)


if __name__ == "__main__":
    main()
