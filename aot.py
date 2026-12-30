"""Compiles LiteRT model files ahead of time for Snapdragon NPUs with LiteRT's own Qualcomm compiler.
Usage: aot.py in_dir out_dir SM8650[,SM8750,...]   (writes <name>_<SOC>.tflite)"""
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

from ai_edge_litert.aot import aot_compile as aot_lib
from ai_edge_litert.aot.vendors.qualcomm import target as qnn_target

src, out, socs = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(",")
out.mkdir(parents=True, exist_ok=True)
res = {}
for path in sorted(src.glob("*.tflite")):
    if "_SM" in path.stem:
        continue
    for soc in socs:
        key = f"{path.stem}_{soc}"
        t = time.time()
        try:
            comp = aot_lib.aot_compile(str(path), target=[qnn_target.Target(getattr(qnn_target.SocModel, soc))])
            tmp = out / ("tmp_" + key)
            tmp.mkdir(exist_ok=True)
            comp.export(str(tmp), model_name=path.stem)
            made = list(tmp.rglob("*.tflite"))
            shutil.move(str(made[0]), out / f"{key}.tflite")
            shutil.rmtree(tmp)
            res[key] = {"ok": True, "sec": round(time.time() - t), "bytes": (out / f"{key}.tflite").stat().st_size}
        except Exception as e:
            traceback.print_exc()
            res[key] = {"ok": False, "sec": round(time.time() - t), "error": f"{type(e).__name__}: {e}"[:600]}
        print(key, json.dumps(res[key]), flush=True)
(out / "aot.json").write_text(json.dumps(res, indent=2))
