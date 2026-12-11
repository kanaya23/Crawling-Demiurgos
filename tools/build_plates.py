#!/usr/bin/env python3
"""Build transparent AEGIS plates from the Crawler Art Archive.

The source renders are black glyphs on an opaque white sheet. Displaying them
directly on a dark page produces white rectangles. This script converts the
luminance into an alpha channel, leaving paper-coloured glyphs on transparency,
and copies the 38/70-column ASCII versions used by the terminal components.

Usage:
    python tools/build_plates.py
    python tools/build_plates.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT.parent / "Arts"

STYLES = [
    ("classic", "Classic ASCII", "@%#*+=-:.", "Standard 7-bit punctuation for maximum compatibility."),
    ("cyber_matrix", "Cyber Matrix", "&$Xx+;:.", "High-contrast matrix characters for a wireframe read."),
    ("unicode_blocks", "Unicode Blocks", "█▓▒░", "Code-page shade blocks with volumetric shading."),
    ("math_circuit", "Math Circuit", "+-×÷=≠≈∞√π", "Operators and symbols for a graph-theory read."),
    ("directional_vectors", "Directional Vectors", "↑↗→↘↓↙←↖", "Arrow vectors tracing a crawler's path."),
    ("minimalist", "Minimalist Dots", "#+-.", "Understated glyphs for quiet headers."),
    ("solid_silhouette", "Solid Silhouette", "█", "Monolithic block silhouette."),
    ("alphanumeric", "Alphanumeric Code", "A-Za-z0-9", "Raw memory-dump density."),
    ("dithered_floyd_steinberg", "Floyd-Steinberg", "@%#*+=-:.", "Error-diffusion halftone for tonal transitions."),
]
SIZES = [38, 70, 100, 140]
ASCII_SIZES = {38: "Compact-38w", 70: "Standard-70w"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert(src: Path, dst: Path) -> tuple[int, int]:
    image = Image.open(src).convert("RGB")
    luminance = ImageOps.grayscale(image)
    alpha = ImageOps.invert(luminance)
    output = Image.new("RGBA", image.size, (242, 242, 242, 0))
    output.putalpha(alpha)
    dst.parent.mkdir(parents=True, exist_ok=True)
    output.save(dst, "PNG", optimize=True)
    return image.size


def build(source: Path, out: Path) -> dict:
    renders = source / "renders"
    by_size = source / "By-Size"
    if not renders.is_dir():
        raise SystemExit(f"Source renders not found: {renders}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "ascii").mkdir(exist_ok=True)

    styles = [
        {"id": style_id, "label": label, "palette": palette, "note": note}
        for style_id, label, palette, note in STYLES
    ]
    plates = []
    ascii_files = []
    for style_id, label, _palette, _note in STYLES:
        for size in SIZES:
            src = renders / f"crawler_{style_id}_{size}w.png"
            if not src.is_file():
                raise SystemExit(f"Missing source render: {src}")
            dst = out / f"crawler_{style_id}_{size}w.png"
            width, height = convert(src, dst)
            entry = {
                "id": f"{style_id}-{size}w",
                "style": style_id,
                "label": label,
                "columns": size,
                "width": width,
                "height": height,
                "file": f"/static/art/{dst.name}",
                "source_sha256": sha256(src),
                "ascii": None,
            }
            if size in ASCII_SIZES:
                ascii_src = by_size / ASCII_SIZES[size] / f"{style_id}.txt"
                if ascii_src.is_file():
                    ascii_dst = out / "ascii" / f"{style_id}_{size}w.txt"
                    ascii_dst.write_text(ascii_src.read_text(encoding="utf-8"), encoding="utf-8")
                    entry["ascii"] = f"/static/art/ascii/{ascii_dst.name}"
                    ascii_files.append(str(ascii_dst))
            plates.append(entry)

    catalog = {
        "generated_at": time.time(),
        "source": str(source),
        "styles": styles,
        "sizes": SIZES,
        "plates": plates,
        "ascii_files": len(ascii_files),
    }
    (out / "catalog.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    return catalog


def check(out: Path) -> int:
    catalog_path = out / "catalog.json"
    if not catalog_path.is_file():
        print(f"missing catalog: {catalog_path}")
        return 1
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    errors = []
    if len(catalog.get("plates", [])) != 36:
        errors.append(f"expected 36 plates, found {len(catalog.get('plates', []))}")
    if len(catalog.get("styles", [])) != 9:
        errors.append(f"expected 9 styles, found {len(catalog.get('styles', []))}")
    for plate in catalog.get("plates", []):
        path = out / Path(plate["file"]).name
        if not path.is_file():
            errors.append(f"missing plate: {path}")
            continue
        image = Image.open(path).convert("RGBA")
        alpha = image.getchannel("A")
        low, high = alpha.getextrema()
        if high < 200:
            errors.append(f"{path.name}: no visible glyphs (alpha max {high})")
        if low > 20:
            errors.append(f"{path.name}: background is not transparent (alpha min {low})")
        if image.size != (plate["width"], plate["height"]):
            errors.append(f"{path.name}: size mismatch")
        if plate.get("ascii"):
            ascii_path = out / "ascii" / Path(plate["ascii"]).name
            if not ascii_path.is_file():
                errors.append(f"missing ascii: {ascii_path}")
            else:
                lines = ascii_path.read_text(encoding="utf-8").splitlines()
                if not lines or max(len(line) for line in lines) != plate["columns"]:
                    errors.append(f"{ascii_path.name}: line width is not {plate['columns']}")
    ascii_count = len(list((out / "ascii").glob("*.txt")))
    if ascii_count != 18:
        errors.append(f"expected 18 ascii files, found {ascii_count}")
    if errors:
        for error in errors:
            print(f"FAIL {error}")
        return 1
    print(f"OK 36 transparent plates, 9 styles, 18 ascii files, catalog valid.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build AEGIS crawler plates")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=ROOT / "static" / "art")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        return check(args.out)
    catalog = build(args.source, args.out)
    print(f"Wrote {len(catalog['plates'])} plates and {catalog['ascii_files']} ascii files to {args.out}")
    return check(args.out)


if __name__ == "__main__":
    sys.exit(main())
