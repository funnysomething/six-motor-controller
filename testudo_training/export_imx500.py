#!/usr/bin/env python3
"""Export trained YOLO11n weights (detect or segment) for the IMX500 camera processor.

Linux is the supported host. --allow-macos runs the same export on a Mac: Sony's converter is Java,
and only Ultralytics' Linux check is skipped. Use a separate Python 3.11 environment (see IMX500.md).
"""

import argparse
import importlib.util
import json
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
    # Internal: the quantizer child writes the converter command here instead of running it.
    parser.add_argument("--converter-command-file", type=Path, help=argparse.SUPPRESS)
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


def defer_converter(command_file):
    """Record Sony's converter call instead of running it.

    The quantizer leaves about 22 GB resident in this process, and Ultralytics starts the converter
    while that memory is still held. Together they exceed 40 GB. Alone the converter needs about 4 GB,
    so the parent runs it after this process has exited.
    """
    run = subprocess.run

    def deferred(command, *rest, **options):
        if isinstance(command, (list, tuple)) and command and Path(str(command[0])).name.startswith("imxconv"):
            command_file.write_text(json.dumps([str(part) for part in command]))
            print(f"Converter deferred until the quantizer exits: {shlex.join(map(str, command))}", flush=True)
            return subprocess.CompletedProcess(command, 0)
        return run(command, *rest, **options)

    subprocess.run = deferred


def export_in_two_steps(argv):
    """Quantize in a child process, then run the converter once the child's memory is freed."""
    with tempfile.TemporaryDirectory() as scratch:
        command_file = Path(scratch) / "converter.json"
        child = [sys.executable, str(Path(__file__).resolve()),
                 *(sys.argv[1:] if argv is None else argv), "--converter-command-file", str(command_file)]
        status = subprocess.run(child).returncode
        if status:
            return status
        if not command_file.is_file():
            print("The quantizer finished without calling Sony's converter; nothing deferred to run.", flush=True)
            return 0
        command = json.loads(command_file.read_text())
        print(f"Running Sony's converter: {shlex.join(command)}", flush=True)
        if subprocess.run(command).returncode:
            print("IMX500 export failed in Sony's converter.", file=sys.stderr)
            return 1
        result_dir = Path(command[command.index("-o") + 1])
        missing = [name for name in ("packerOut.zip", "labels.txt") if not (result_dir / name).is_file()]
        if missing:
            print(f"IMX500 export failed: {result_dir} is missing {', '.join(missing)}", file=sys.stderr)
            return 1
        print(f"IMX500 export: {result_dir}\nCopy the complete export directory to the Pi.", flush=True)
        return 0


def main(argv=None):
    args = parse_args(argv)
    system = platform.system()
    if system != "Linux" and not (system == "Darwin" and args.allow_macos):
        print("IMX500 export requires Linux and Java 17+. Train YOLO11n on your Mac, "
              "then copy best.pt and the calibration dataset to Linux. "
              "See testudo_training/IMX500.md (or pass --allow-macos).", file=sys.stderr)
        return 1
    if args.converter_command_file is None:
        return export_in_two_steps(argv)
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
        defer_converter(args.converter_command_file)
        exported = model.export(format="imx", data=str(data), imgsz=args.imgsz,
                                device="cpu", nms=True, **quantization)
        result_dir = Path(exported)
        if not (result_dir / "labels.txt").is_file():
            raise RuntimeError(f"Export returned {result_dir}, but labels.txt is missing")
        print(f"Quantized model written to {result_dir}", flush=True)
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
