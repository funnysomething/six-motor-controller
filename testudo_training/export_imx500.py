#!/usr/bin/env python3
"""Export trained YOLO11n weights (detect or segment) for the IMX500 camera processor.

Linux is the supported host. --allow-macos runs the same export on a Mac: Sony's converter is Java,
and only Ultralytics' Linux check is skipped. Use a separate Python 3.11 environment (see IMX500.md).
"""

import argparse
import importlib.util
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile
import traceback
from importlib.metadata import PackageNotFoundError, version


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path, help="trained YOLO11n best.pt")
    parser.add_argument("--data", required=True, type=Path, help="local dataset YAML for quantization calibration")
    parser.add_argument("--imgsz", type=int, nargs="+", default=[640],
                        help="square size, or HEIGHT WIDTH (480 640 keeps the full 4:3 sensor unstretched)")
    parser.add_argument("--calibration-split", choices=("train", "val"), default="val",
                        help="images used for int8 calibration; train keeps validation frames unseen")
    parser.add_argument("--allow-macos", action="store_true",
                        help="run on macOS with Java 17+ (not the Linux path Ultralytics supports)")
    args = parser.parse_args(argv)
    for name in ("weights", "data"):
        path = getattr(args, name).expanduser().resolve()
        if not path.is_file():
            parser.error(f"{name} does not exist: {path}")
        setattr(args, name, path)
    if len(args.imgsz) > 2 or any(size <= 0 or size % 32 or size > 640 for size in args.imgsz):
        parser.error("--imgsz takes one or two positive multiples of 32, at most 640 (IMX500 input limit)")
    args.imgsz = args.imgsz[0] if len(args.imgsz) == 1 else args.imgsz
    return args


def calibration_yaml(data, split, directory):
    """A copy of the dataset YAML whose val entry points at the chosen calibration split."""
    import yaml
    config = yaml.safe_load(data.read_text())
    config["path"] = str((data.parent / config.get("path", ".")).resolve())
    config["val"] = config[split]
    out = Path(directory) / "calibration.yaml"
    out.write_text(yaml.safe_dump(config))
    return out


def main(argv=None):
    args = parse_args(argv)
    system = platform.system()
    if system != "Linux" and not (system == "Darwin" and args.allow_macos):
        print("IMX500 export requires Linux and Java 17+. Train YOLO11n on your Mac, "
              "then copy best.pt and the calibration dataset to Linux. "
              "See testudo_training/IMX500.md (or pass --allow-macos).", file=sys.stderr)
        return 1
    try:
        print(f"Export host: {platform.platform()}, architecture={platform.machine()}, "
              f"Python={sys.version.split()[0]}", flush=True)
        print(f"Export Python: {sys.executable}", flush=True)
        if importlib.util.find_spec("onnx") is None:
            install = shlex.join([sys.executable, "-m", "pip", "install", "--only-binary=:all:", "onnx"])
            raise RuntimeError("ONNX is missing from the EXPORT environment. "
                               f"Install using this exact interpreter: {install}. "
                               "Installing ONNX in .venv-imx500 does not install it here.")
        for package in ("ultralytics", "torch", "model-compression-toolkit", "imx500-converter"):
            try:
                installed = version(package)
            except PackageNotFoundError:
                installed = "not installed"
            print(f"{package}: {installed}", flush=True)
        try:
            java = subprocess.run(["java", "-version"], capture_output=True, text=True,
                                  timeout=10, check=True)
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError("Java could not run. IMX500 export needs Java 17+. "
                               "On Raspberry Pi OS: sudo apt install default-jre-headless; "
                               "then verify java -version reports 17 or newer") from error
        print((java.stdout + java.stderr).strip(), flush=True)
        memory = Path("/proc/meminfo")
        if memory.exists():
            print("Memory before export:\n" + "\n".join(line for line in memory.read_text().splitlines()
                                                       if line.startswith(("MemTotal:", "MemAvailable:", "SwapFree:"))),
                  flush=True)
        # Sony's quantizer puts its own tensors on the GPU when it sees one and then fails on a
        # cuda:0/cpu mix in the Segment head. Hide CUDA before torch is imported.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from ultralytics import YOLO
        from ultralytics.data.utils import check_det_dataset
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if system == "Darwin":
            import ultralytics.engine.exporter as exporter
            exporter.LINUX = True  # only the host check; the converter itself is Java
        scratch = tempfile.TemporaryDirectory()
        data = calibration_yaml(args.data, args.calibration_split, scratch.name)
        print(f"Calibration images: {args.calibration_split} split of {args.data}", flush=True)
        check_det_dataset(str(data), autodownload=False)
        model = YOLO(str(args.weights))
        print(f"Model task: {model.task}, input {args.imgsz}", flush=True)
        print("Exporting for the camera AI processor. YOLO26 and NCNN are unsupported here. "
              "Conversion may install additional dependencies and take time.", flush=True)
        # Newer releases use quantize; older supported releases use int8.
        quantization = {"quantize": 8} if "quantize" in DEFAULT_CFG_DICT else {"int8": True}
        exported = model.export(format="imx", data=str(data), imgsz=args.imgsz,
                                device="cpu", nms=True, **quantization)
        result_dir = Path(exported)
        missing = [name for name in ("packerOut.zip", "labels.txt") if not (result_dir / name).is_file()]
        if missing:
            raise RuntimeError(f"Export returned {result_dir}, but required files are missing: {', '.join(missing)}")
        print(f"IMX500 export: {exported}\nCopy the complete export directory to the Pi.", flush=True)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        traceback.print_exc()
        print(f"IMX500 export failed: {error}\nUse trained YOLO11n weights on Linux with Java 17+.",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
