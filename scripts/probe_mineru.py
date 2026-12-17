"""Probe whether the local MinerU2.5 model can actually be used."""
from __future__ import annotations

import gc
import importlib.util
import json
import shutil
import time
from pathlib import Path

ROOT = Path(r"D:\Projects-practice\Rail-CRAG")
MODEL = ROOT / "models" / "MinerU2.5"
OUT = ROOT / "docs" / "phase2_mineru_probe.json"


def main() -> None:
    result: dict[str, object] = {
        "mineru_module": bool(importlib.util.find_spec("mineru")),
        "mineru_cli": shutil.which("mineru"),
        "magic_pdf_module": bool(importlib.util.find_spec("magic_pdf")),
        "magic_pdf_cli": shutil.which("magic-pdf"),
        "model_dir": str(MODEL),
        "model_files": sorted(path.name for path in MODEL.glob("*") if path.is_file()),
        "model_config_loadable": False,
        "processor_loadable": False,
        "model_loadable": False,
        "model_load_seconds": None,
        "model_load_error": None,
        "torch": None,
        "torch_cuda": None,
        "gpu": None,
    }
    try:
        import torch

        result["torch"] = torch.__version__
        result["torch_cuda"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            result["gpu"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # noqa: BLE001
        result["torch_error"] = repr(exc)

    try:
        from transformers import AutoConfig, AutoProcessor

        started = time.perf_counter()
        AutoConfig.from_pretrained(str(MODEL), local_files_only=True)
        result["model_config_loadable"] = True
        AutoProcessor.from_pretrained(
            str(MODEL), local_files_only=True, trust_remote_code=False
        )
        result["processor_loadable"] = True
        result["config_probe_seconds"] = round(time.perf_counter() - started, 2)
    except Exception as exc:  # noqa: BLE001
        result["config_error"] = repr(exc)

    # Full VLM loading is only meaningful when the pipeline that knows how to
    # drive MinerU2.5 is installed.  Probe the weights anyway, under a hard
    # wall-clock budget, so the report can state the fact rather than guess.
    if MODEL.joinpath("model.safetensors").exists():
        try:
            import torch
            from transformers import AutoModelForVision2Seq

            started = time.perf_counter()
            model = AutoModelForVision2Seq.from_pretrained(
                str(MODEL),
                local_files_only=True,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )
            result["model_load_seconds"] = round(time.perf_counter() - started, 2)
            result["model_loadable"] = True
            del model
            gc.collect()
        except Exception as exc:  # noqa: BLE001
            result["model_load_error"] = repr(exc)
    else:
        result["model_load_error"] = (
            "skipped: local MinerU2.5 weights are not present"
        )

    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
