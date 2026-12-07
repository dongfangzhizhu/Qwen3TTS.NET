#!/usr/bin/env python3
"""流式声码器分块对拍：native qtts_stream_test vs Python golden。

对同一份 codes（native dump 的真实生成 codes）：
  - 运行 native qtts_stream_test 产出 chunk_*.bin（裸 float32）
  - 与 export_streaming_golden.py 导出的 chunk_*.npy 逐元素比对
  - 另外比对拼接后的 stream 与整段解码 full 的前缀一致性

用法：
  python scripts/verify_streaming.py [--tol 2e-3]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BIN_DIR = ROOT / "artifacts" / "native" / "Windows-AMD64"
GOLDEN = ROOT / "artifacts" / "golden" / "streaming"


def compare(name: str, g: np.ndarray, n: np.ndarray, tol: float) -> bool:
    if g.shape != n.shape:
        print(f"FAIL {name}: shape mismatch golden={g.shape} native={n.shape}")
        return False
    d = np.abs(g - n)
    maxd = float(d.max()) if d.size else 0.0
    rms = float(np.sqrt((d * d).mean())) if d.size else 0.0
    ok = maxd <= tol
    tag = "PASS" if ok else "FAIL"
    print(f"  {tag} {name}: samples={g.shape[0]} maxdiff={maxd:.3e} rmsdiff={rms:.3e} tol={tol:.1e}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=r"D:/AI/Faster-Qwen3-tts/models/Qwen3-TTS-12Hz-1.7B-Base")
    ap.add_argument("--codes", default=str(GOLDEN / "codes.bin"))
    ap.add_argument("--test-exe", default=str(BIN_DIR / "qtts_stream_test.exe"))
    ap.add_argument("--out-dir", default=str(ROOT / "artifacts" / "output" / "streaming"))
    ap.add_argument("--tol", type=float, default=2e-3, help="逐元素最大绝对误差容差")
    args = ap.parse_args()

    meta = json.loads((GOLDEN / "streaming.json").read_text(encoding="utf-8"))
    chunk_size, context = meta["chunk_size"], meta["context"]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("[1/3] native chunked decode ...")
    subprocess.run([
        args.test_exe, args.model_dir, args.codes, str(out),
        str(chunk_size), str(context),
    ], check=True)

    print("[2/3] compare chunks vs golden ...")
    ok = True
    total = 0
    native_chunks = []
    idx = 0
    while True:
        gp = GOLDEN / f"chunk_{idx:03d}.npy"
        np_path = out / f"chunk_{idx:03d}.bin"
        if not gp.exists():
            break
        if not np_path.exists():
            print(f"FAIL: missing native chunk {np_path}")
            return 1
        g = np.load(gp).astype(np.float32)
        n = np.fromfile(np_path, dtype=np.float32)
        ok &= compare(f"chunk_{idx:03d}", g, n, args.tol)
        native_chunks.append(n)
        total += n.shape[0]
        idx += 1

    if idx == 0:
        print("FAIL: no golden chunks found")
        return 1

    print("[3/3] compare concatenated stream ...")
    stream = np.concatenate(native_chunks)
    gstream = np.load(GOLDEN / "stream.npy").astype(np.float32)
    ok &= compare("stream", gstream, stream, args.tol)
    if int(meta["stream_samples"]) != total:
        print(f"FAIL: total samples {total} != golden {meta['stream_samples']}")
        ok = False

    # full-vs-stream 仅为信息项：滑窗解码的起点状态与整段解码不同，
    # context=25 帧无法完全覆盖声码器感受野，边界处存在固有差异。
    # 该差异属于算法属性（Python golden 自身即如此），不作为 native 对拍的判据。
    gfull = np.load(GOLDEN / "full.npy").astype(np.float32)
    if gfull.shape[0] < stream.shape[0]:
        print(f"INFO: full samples {gfull.shape[0]} < stream {stream.shape[0]}")
    else:
        d = np.abs(gfull[:stream.shape[0]] - stream)
        print(f"  INFO full-vs-stream (golden 固有边界差异): "
              f"maxdiff={float(d.max()):.3e} rmsdiff={float(np.sqrt((d * d).mean())):.3e}")

    if not ok:
        print("FAIL: streaming 对拍未通过")
        return 1
    print(f"PASS: streaming 对拍通过（{idx} chunks, {total} samples）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
