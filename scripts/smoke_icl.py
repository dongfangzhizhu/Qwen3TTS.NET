#!/usr/bin/env python3
"""ICL 音色复刻端到端冒烟（走公共 C ABI）。

用 base 模型分别以 x-vector 模式与 ICL 模式合成同一段文本，验证：
  - icl_mode=true 能产出有效 WAV（采样率 24k、时长合理、非静音）
  - 缺 ref_text 时 ICL 返回错误
  - x-vector 与 ICL 两条路径都能_work（不崩溃）

用法：
  python scripts/smoke_icl.py [--model-root D:/AI/Faster-Qwen3-tts/models]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DLL = ROOT / "artifacts/native/Windows-AMD64/Qwen3TTSNative.dll"
OUT = ROOT / "artifacts/output/icl_smoke"
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\x64"


def wav_info(path: str) -> tuple[int, int, float]:
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        data = w.readframes(n)
    import numpy as np
    pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32767.0
    peak = float(abs(pcm).max()) if pcm.size else 0.0
    return sr, n, peak


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-root", default=r"D:/AI/Faster-Qwen3-tts/models")
    ap.add_argument("--ref-wav", default=str(ROOT / "artifacts/golden/icl/ref_24000.wav"))
    ap.add_argument("--ref-text", default="This is the reference voice.")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if CUDA_BIN and os.path.isdir(CUDA_BIN):
        os.add_dll_directory(CUDA_BIN)

    lib = ctypes.CDLL(str(DLL))
    lib.qtts_version.restype = ctypes.c_void_p
    lib.qtts_free_string.argtypes = [ctypes.c_void_p]
    lib.qtts_create.restype = ctypes.c_void_p
    lib.qtts_create.argtypes = [ctypes.c_char_p]
    lib.qtts_destroy.argtypes = [ctypes.c_void_p]
    lib.qtts_synthesize.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.qtts_synthesize.restype = ctypes.c_int
    lib.qtts_last_error.restype = ctypes.c_void_p

    def take(ptr):
        if not ptr:
            return None
        v = ctypes.string_at(ptr).decode("utf-8", errors="replace")
        lib.qtts_free_string(ptr)
        return v

    cfg = json.dumps({"model_root": args.model_root, "model_key": "base", "device": 0}).encode()
    h = lib.qtts_create(cfg)
    if not h:
        print("FAIL create:", take(lib.qtts_last_error()))
        return 1
    print("create OK")

    rc = 0
    try:
        cases = [
            ("xvec", {"text": "你好 这是音色复刻测试", "ref_audio": args.ref_wav, "language": "Chinese"}),
            ("icl", {"text": "你好 这是音色复刻测试", "ref_audio": args.ref_wav,
                     "ref_text": args.ref_text, "icl_mode": True, "language": "Chinese"}),
        ]
        for name, req in cases:
            wav = str(OUT / f"{name}.wav")
            payload = json.dumps(req, ensure_ascii=False).encode("utf-8")
            ret = lib.qtts_synthesize(h, payload, wav.encode("utf-8"))
            if ret != 0:
                print(f"FAIL {name}: ret={ret} err={take(lib.qtts_last_error())}")
                rc = 1
                continue
            sr, n, peak = wav_info(wav)
            dur = n / sr if sr else 0.0
            ok = sr == 24000 and dur > 0.3 and peak > 1e-3
            print(f"{name}: sr={sr} dur={dur:.2f}s peak={peak:.3f} bytes={os.path.getsize(wav)} -> {'PASS' if ok else 'FAIL'}")
            if not ok:
                rc = 1

        # ICL 缺 ref_text 应报错（native 侧 qtts_generate_clone 拦截）
        bad = {"text": "测试", "ref_audio": args.ref_wav, "icl_mode": True}
        wav = str(OUT / "icl_no_reftext.wav")
        ret = lib.qtts_synthesize(h, json.dumps(bad).encode(), wav.encode())
        print(f"icl without ref_text: ret={ret} -> {'PASS' if ret != 0 else 'FAIL'}")
        if ret == 0:
            rc = 1
    finally:
        lib.qtts_destroy(h)

    print("PASS: ICL end-to-end smoke" if rc == 0 else "FAIL: ICL smoke")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
