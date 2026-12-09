#!/usr/bin/env python3
"""Export the bundled models from official Ultralytics `.pt` checkpoints to LiteRT.

LiteRT.js (WebGPU) measures ~5.8 ms per 640 px yolo11n frame including the output
readback, against ~136 ms for this project's TensorFlow.js engine graph
engine, so `.tflite` is the runtime the Playground should use. There is no
JavaScript converter: the official path is `litert_torch`, which needs Python
and PyTorch. That is why these files are built once and published, not produced
in the browser or in a static-host build.

    python -m venv .venv-litert && . .venv-litert/bin/activate
    pip install -r requirements-export.txt
    python scripts/export-tflite.py --pt-dir ~/models --out /tmp/litert-all

`requirements-export.txt` is the one source for the converter pins; the release
workflow installs the same file and re-exports every graph before publishing,
so a local export must use it too (a maintainer's bytes have to match CI's).

`litert-torch` 0.10 requires `torch<2.15`; with torch 2.14 it also needs
`torchao==0.17.0` (0.18 raises "duplicate registrations for
aten.miopen_batch_norm" on torch's inductor decompositions).

Every exported file is passed through `normalize_tflite_metadata`: the
flatbuffer is preserved byte for byte, while the appended metadata JSON and ZIP
timestamps use a fixed sentinel. This makes full-file hashes reproducible on CI.

Input size follows the checkpoint: classification (`-cls`) checkpoints are
trained at 224 px and every other bundled task at the `--imgsz` default (640).
Exporting a classifier at 640 measurably degrades its predictions, so the
script keeps 224 even when `--imgsz` is raised. The graphs published before
this rule change still run at 640 until the next maintainer export/release.

The export keeps the raw head layout the app already decodes:
`[1, 84, 8400]` for detection, `[1, 56, 8400]` for pose, and so on. No NMS is
baked in (`nms=False`), so letterbox/decode/NMS stay ours.

Output: `<out>/<modelId>.tflite` plus `<out>/litert-manifest.json` (per-file
input size, byte length and SHA-256) as a record of the export. That file is not
what a build verifies: `assets.lock.json` is the contract, `pnpm prepare:litert`
rebuilds the app's own inventory from the files on disk, and `pnpm assets:verify`
checks every locked file's SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import BadZipFile, ZIP_STORED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent.parent
INVENTORY = ROOT / "assets/models.json"
CLASSIFICATION_INPUT_SIZE = 224
# Ultralytics appends a ZIP containing metadata.json to each flatbuffer. Both
# the JSON date and the ZIP entry timestamp otherwise capture wall time, making
# byte-for-byte CI verification fail after every export. Use a deterministic
# sentinel date and store the small JSON entry uncompressed so Python/zlib
# versions cannot change the bytes either.
REPRODUCIBLE_METADATA_DATE = "1980-01-01T00:00:00+00:00"
REPRODUCIBLE_ZIP_DATE = (1980, 1, 1, 0, 0, 0)


def bundled_models() -> list[str]:
    """The bundled set: detection n/s for every family plus one `n` task head."""
    return list(json.loads(INVENTORY.read_text())["models"])


def input_size_for(model_id: str, default: int) -> int:
    """Classification checkpoints are trained at 224 px; every other task uses `default`."""
    return CLASSIFICATION_INPUT_SIZE if model_id.endswith("-cls") else default


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pt-dir", type=Path, required=True, help="directory holding the official .pt checkpoints")
    parser.add_argument("--out", type=Path, default=Path("public/litert"), help="output directory for .tflite files")
    parser.add_argument(
        "--models",
        default=None,
        help="comma separated model ids (default: assets/models.json)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="input size for every task except classification; -cls ids always use 224",
    )
    parser.add_argument(
        "--quantize",
        default="none",
        help="Ultralytics LiteRT quantisation: none, 8, w8a16, w8a32 (no fp16 support)",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=0,
        help="fail when a file is larger than this (0 disables the check; the default keeps the split-sized graph set exportable)",
    )
    parser.add_argument("--force", action="store_true", help="re-export even when the .tflite already exists")
    return parser.parse_args()


def fail(message: str) -> None:
    print(f"[tflite] {message}", file=sys.stderr)
    raise SystemExit(1)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_tflite_metadata(path: Path) -> Path:
    """Make the appended metadata deterministic without touching the flatbuffer.

    A raw flatbuffer has no appended ZIP and is already left unchanged. An
    unexpected archive is rejected rather than silently dropping entries.
    """
    data = path.read_bytes()
    try:
        with ZipFile(io.BytesIO(data), "r") as archive:
            entries = archive.infolist()
            if len(entries) != 1 or entries[0].filename != "metadata.json":
                raise ValueError(f"{path.name}: expected only appended metadata.json")
            source = entries[0]
            metadata = json.loads(archive.read(source))
            if not isinstance(metadata, dict):
                raise ValueError(f"{path.name}: metadata.json must contain an object")
            prefix = data[: source.header_offset]
            archive_comment = archive.comment
    except BadZipFile:
        return path

    metadata["date"] = REPRODUCIBLE_METADATA_DATE
    output = io.BytesIO()
    with ZipFile(output, "w") as archive:
        normalized = ZipInfo(source.filename, date_time=REPRODUCIBLE_ZIP_DATE)
        normalized.compress_type = ZIP_STORED
        normalized.create_system = source.create_system
        normalized.create_version = source.create_version
        normalized.extract_version = source.extract_version
        normalized.internal_attr = source.internal_attr
        normalized.external_attr = source.external_attr
        normalized.comment = source.comment
        normalized.extra = b""
        archive.comment = archive_comment
        archive.writestr(normalized, json.dumps(metadata).encode("utf-8"))
    path.write_bytes(prefix + output.getvalue())
    return path


def export_one(model_id: str, pt_dir: Path, out_dir: Path, imgsz: int, quantize: str) -> Path:
    from ultralytics import YOLO

    source = pt_dir / f"{model_id}.pt"
    if not source.exists():
        fail(f"{model_id}: missing checkpoint at {source}")
    target = out_dir / f"{model_id}.tflite"
    if target.exists() and not FORCE:
        return target
    print(f"[tflite] {model_id}: exporting -> {target}", flush=True)
    try:
        options = {"format": "litert", "imgsz": imgsz}
        if quantize != "none":
            options["quantize"] = quantize
        result = YOLO(str(source)).export(**options)
    except Exception as error:  # noqa: BLE001 - the exporter raises library-specific errors
        fail(f"{model_id}: export failed ({type(error).__name__}: {error})")
    produced = Path(result) if result else source.with_suffix(".tflite")
    if not produced.exists():
        fail(f"{model_id}: export reported success but {produced} is missing")
    if produced != target:
        produced.replace(target)
    return target


def main() -> None:
    global FORCE
    args = parse_args()
    FORCE = args.force
    if not args.pt_dir.is_dir():
        fail(f"--pt-dir {args.pt_dir} is not a directory")
    args.out.mkdir(parents=True, exist_ok=True)
    selected = (
        [item.strip() for item in args.models.split(",") if item.strip()]
        if args.models
        else bundled_models()
    )

    import ultralytics  # noqa: F401  (fail early with the real message if the env is wrong)

    entries = []
    for model_id in selected:
        imgsz = input_size_for(model_id, args.imgsz)
        print(f"[tflite] {model_id}: exporting at {imgsz} px", flush=True)
        path = normalize_tflite_metadata(export_one(model_id, args.pt_dir, args.out, imgsz, args.quantize))
        size = path.stat().st_size
        if args.max_bytes and size > args.max_bytes:
            fail(f"{model_id}: {size} bytes exceeds the {args.max_bytes} byte limit")
        entries.append({"file": path.name, "inputSize": imgsz, "bytes": size, "sha256": sha256(path)})
        print(f"[tflite] {model_id}: {size / 1048576:.1f} MiB", flush=True)

    manifest = {
        "format": "litert-assets/1",
        "defaultInputSize": args.imgsz,
        "quantize": args.quantize,
        "files": entries,
    }
    (args.out / "litert-manifest.json").write_text(f"{json.dumps(manifest, indent=2)}\n")
    total = sum(entry["bytes"] for entry in entries) / 1048576
    print(f"[tflite] {len(entries)} model(s), {total:.1f} MiB, manifest written")


FORCE = False

if __name__ == "__main__":
    main()
