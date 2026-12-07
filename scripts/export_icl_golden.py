#!/usr/bin/env python3
"""导出 ICL codec encoder 的参考 golden 数据。

用途：给 native Mimi encoder 提供逐层对拍基准。脚本只依赖 Python 参考环境
(torch + transformers + safetensors + soundfile)，不参与产品运行时。

示例：
  python scripts/export_icl_golden.py \
    --model-dir D:/AI/Faster-Qwen3-tts/models/Qwen3-TTS-12Hz-1.7B-Base \
    --ref-wav  D:/AI/Faster-Qwen3-tts/assets/ref_audio.wav \
    --out-dir  artifacts/golden/icl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

# native kernel 全程 FP32；golden 必须关闭 TF32 才能逐层对拍。
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
from safetensors.torch import load_file
from transformers import MimiConfig, MimiModel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model-dir",
        default=r"D:/AI/Faster-Qwen3-tts/models/Qwen3-TTS-12Hz-1.7B-Base",
        help="Qwen3-TTS Base 模型目录（包含 speech_tokenizer/config.json）",
    )
    p.add_argument(
        "--ref-wav",
        default=r"D:/AI/Faster-Qwen3-tts/assets/ref_audio.wav",
        help="参考音频路径",
    )
    p.add_argument(
        "--out-dir",
        default="artifacts/golden/icl",
        help="golden 输出目录",
    )
    p.add_argument(
        "--max-seconds",
        type=float,
        default=3.0,
        help="截取参考音频长度；0 表示使用全段",
    )
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    return p.parse_args()


def load_encoder(model_dir: Path, device: torch.device) -> MimiModel:
    tokenizer_dir = model_dir / "speech_tokenizer"
    cfg_path = tokenizer_dir / "config.json"
    weights_path = tokenizer_dir / "model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"缺少 tokenizer 文件: {cfg_path} / {weights_path}")

    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    mcfg = MimiConfig(**raw["encoder_config"])
    model = MimiModel(mcfg).eval().to(device)

    state = load_file(str(weights_path), device=device.type)
    enc = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
    missing, unexpected = model.load_state_dict(enc, strict=False)
    # decoder 分支权重按设计不加载；其余缺失项必须为空，否则对拍没有意义。
    ignorable = ("decoder.", "decoder_transformer.", "upsample.")
    missing = [k for k in missing if not k.startswith(ignorable)]
    unexpected = [k for k in unexpected if not k.startswith(ignorable)]
    if missing or unexpected:
        raise RuntimeError(f"权重加载异常: missing={missing[:8]} unexpected={unexpected[:8]}")

    if raw.get("encoder_valid_num_quantizers") != 16:
        raise RuntimeError("当前 golden 导出仅支持 encoder_valid_num_quantizers=16")
    if raw.get("encode_downsample_rate") != 1920:
        raise RuntimeError("当前 golden 导出仅支持 encode_downsample_rate=1920")
    return model


def read_audio(path: Path, max_seconds: float, target_sr: int) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if max_seconds > 0:
        audio = audio[: int(max_seconds * sr)]
    if sr != target_sr:
        audio = AF.resample(torch.from_numpy(audio), sr, target_sr).numpy()
        sr = target_sr
    return np.ascontiguousarray(audio), sr


@torch.inference_mode()
def encode_with_traces(model: MimiModel, audio: np.ndarray, sr: int, device: torch.device):
    if sr != model.config.sampling_rate:
        raise RuntimeError(f"参考音频采样率 {sr} 与 tokenizer {model.config.sampling_rate} 不一致")

    def numpy(name: str, t: torch.Tensor) -> np.ndarray:
        print(f"  {name:22s} shape={tuple(t.shape)} dtype={t.dtype}")
        return t.detach().float().cpu().numpy()

    x = torch.from_numpy(audio).to(device).unsqueeze(0).unsqueeze(1)
    h = x
    traces: dict[str, np.ndarray] = {}
    tensors: dict[str, torch.Tensor] = {}
    for i, layer in enumerate(model.encoder.layers):
        if hasattr(layer, "forward") and "padding_cache" in layer.forward.__code__.co_varnames:
            h = layer(h, padding_cache=None)
        else:
            h = layer(h)
        tensors[f"stage{i}"] = h
        traces[f"stage{i}"] = numpy(f"stage{i}", h)
    encoder_hidden = h

    # 第一层 ResNet 的分步 trace，用于定位 native 卷积/激活差异。
    blk = model.encoder.layers[1].block
    a = blk[0](tensors["stage0"])
    traces["res1_in"] = numpy("res1_in", a)
    b = blk[1](a, padding_cache=None)
    traces["res1_c1"] = numpy("res1_c1", b)
    c = blk[2](b)
    traces["res1_c1e"] = numpy("res1_c1e", c)
    d = blk[3](c, padding_cache=None)
    traces["res1_c2"] = numpy("res1_c2", d)

    tf_out = model.encoder_transformer(
        encoder_hidden.transpose(1, 2), past_key_values=None, return_dict=True
    )
    transformer_hidden = tf_out[0].transpose(1, 2)
    downsample_hidden = model.downsample(transformer_hidden, padding_cache=None)
    sem_proj = model.quantizer.semantic_residual_vector_quantizer.input_proj(downsample_hidden)
    ac_proj = model.quantizer.acoustic_residual_vector_quantizer.input_proj(downsample_hidden)
    traces["sem_proj"] = numpy("sem_proj", sem_proj)
    traces["ac_proj"] = numpy("ac_proj", ac_proj)
    codes_bqt = model.quantizer.encode(downsample_hidden, num_quantizers=16).transpose(0, 1)
    codes = codes_bqt[0].transpose(0, 1).contiguous()  # [T, Q]

    out = {
        "audio": audio,
        "sample_rate": np.int64(sr),
        "encoder_hidden": numpy("encoder_hidden", encoder_hidden),
        "transformer_hidden": numpy("transformer_hidden", transformer_hidden),
        "downsample_hidden": numpy("downsample_hidden", downsample_hidden),
        "codes": numpy("codes", codes),
        "codebook_semantic": numpy(
            "codebook_semantic",
            model.quantizer.semantic_residual_vector_quantizer.layers[0].codebook.embed,
        ),
        "codebook_acoustic_0": numpy(
            "codebook_acoustic_0",
            model.quantizer.acoustic_residual_vector_quantizer.layers[0].codebook.embed,
        ),
    }
    out.update(traces)
    return out


def write_bin(path: Path, arr: np.ndarray) -> None:
    """写完整体形状头，供 native C 测试直接读取对拍。"""
    arr = np.ascontiguousarray(arr)
    dtype = np.int32 if arr.dtype.kind in "iu" else np.float32
    arr = arr.astype(dtype, copy=False)
    with path.open("wb") as f:
        f.write(np.asarray([arr.ndim], dtype=np.int32).tobytes())
        f.write(np.asarray(arr.shape, dtype=np.int32).tobytes())
        f.write(arr.tobytes())


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA 不可用，改用 CPU", file=sys.stderr)
        device = torch.device("cpu")

    model_dir = Path(args.model_dir)
    ref_wav = Path(args.ref_wav)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"加载 tokenizer encoder: {model_dir / 'speech_tokenizer'}")
    model = load_encoder(model_dir, device)
    audio, sr = read_audio(ref_wav, args.max_seconds, 24000)
    print(f"参考音频: {ref_wav} sr={sr} samples={len(audio)} seconds={len(audio)/sr:.3f}")

    traces = encode_with_traces(model, audio, sr, device)
    codes = traces["codes"]
    expected_frames = math.ceil(len(audio) / 1920)
    if codes.shape[0] != expected_frames:
        raise RuntimeError(f"帧数异常: got {codes.shape[0]}, expected {expected_frames}")
    if codes.shape[1] != 16:
        raise RuntimeError(f"quantizer 数异常: got {codes.shape[1]}, expected 16")
    if codes.min() < 0 or codes.max() >= 2048:
        raise RuntimeError(f"code 越界: min={codes.min()} max={codes.max()}")

    out_path = out_dir / "codec_encoder.npz"
    np.savez_compressed(out_path, **traces)
    for i in range(15):
        write_bin(out_dir / f"stage{i}.bin", traces[f"stage{i}"][0])
    for key in ("res1_in", "res1_c1", "res1_c1e", "res1_c2"):
        write_bin(out_dir / f"{key}.bin", traces[key][0])
    write_bin(out_dir / "encoder_hidden.bin", traces["encoder_hidden"][0])
    write_bin(out_dir / "transformer_hidden.bin", traces["transformer_hidden"][0].T)
    write_bin(out_dir / "downsample_input.bin", traces["transformer_hidden"][0].T)
    write_bin(out_dir / "downsample_hidden.bin", traces["downsample_hidden"][0])
    write_bin(out_dir / "sem_proj.bin", traces["sem_proj"][0])
    write_bin(out_dir / "sem_codebook.bin", traces["codebook_semantic"])
    write_bin(out_dir / "ac_codebook.bin", traces["codebook_acoustic_0"])
    write_bin(out_dir / "ac_proj.bin", traces["ac_proj"][0])
    write_bin(out_dir / "codes.bin", traces["codes"].astype(np.int32))
    sf.write(out_dir / "ref_24000.wav", audio, 24000, subtype="FLOAT")
    meta = {
        "model_dir": str(model_dir),
        "ref_wav": str(ref_wav),
        "max_seconds": args.max_seconds,
        "frames": int(codes.shape[0]),
        "quantizers": int(codes.shape[1]),
        "source": "transformers.MimiModel with vendored Qwen3TTSTokenizerV2 encoder weights",
    }
    (out_dir / "codec_encoder.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"PASS: golden 已写入 {out_path} frames={codes.shape[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
