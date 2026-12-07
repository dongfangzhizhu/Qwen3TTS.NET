#!/usr/bin/env python3
"""ICL prompt 对拍：native build_prompt vs Python golden，逐元素比对。

前置：
  1. 已构建 qtts_icl_prompt_test.exe
  2. 已用 export_icl_golden.py 导出 codes.bin

本脚本依次：
  - 调用 qtts_icl_prompt_test 生成 native prompt.bin / ids.bin / ref_ids.bin
  - 调用 export_icl_prompt_golden.py 生成 golden
  - 逐元素比对（容差 1e-4）
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BIN_DIR = ROOT / "artifacts" / "native" / "Windows-AMD64"
PY = sys.executable


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=r"D:/AI/Faster-Qwen3-tts/models/Qwen3-TTS-12Hz-1.7B-Base")
    ap.add_argument("--codes", default=str(ROOT / "artifacts/golden/icl/codes.bin"))
    ap.add_argument("--out-dir", default=str(ROOT / "artifacts/output/icl_prompt"))
    ap.add_argument("--test-exe", default=str(BIN_DIR / "qtts_icl_prompt_test.exe"))
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    golden = ROOT / "artifacts/golden/icl/prompt_golden.npy"

    print("[1/3] native prompt dump ...")
    subprocess.run([args.test_exe, args.model_dir, args.codes, str(out)], check=True)

    print("[2/3] python golden ...")
    subprocess.run([
        PY, str(HERE / "export_icl_prompt_golden.py"),
        "--model-dir", args.model_dir,
        "--ids", str(out / "ids.bin"),
        "--ref-ids", str(out / "ref_ids.bin"),
        "--codes", args.codes,
        "--out", str(golden),
    ], check=True)

    print("[3/3] compare ...")
    g = np.load(golden).astype(np.float32)
    n = np.fromfile(out / "prompt.bin", dtype=np.float32).reshape(g.shape)
    d = np.abs(g - n)
    maxd = float(d.max())
    rms = float(np.sqrt((d * d).mean()))
    tol = 1e-4
    print(f"  positions={g.shape[0]} hidden={g.shape[1]} maxdiff={maxd:.3e} rmsdiff={rms:.3e} tol={tol:.1e}")
    if maxd > tol:
        print("FAIL: ICL prompt 对拍超出容差")
        return 1
    print("PASS: ICL prompt 逐元素对拍")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
