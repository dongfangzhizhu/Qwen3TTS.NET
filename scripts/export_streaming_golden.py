#!/usr/bin/env python3
"""导出 streaming 声码器分块解码 golden。

对同一份 codes（native dump 的真实生成 codes）：
  - 整段解码：decoder(codes)                       -> full.npy
  - 流式滑窗：按上游 model.py 的混合策略分块解码    -> stream.npy + chunk_*.npy

混合策略（对齐 FasterQwen3TTS.generate_*_streaming）：
  context = 25; calibration = max(25, chunk_size)
  阶段1：累积到 >= calibration 帧，用全部 codes 解码，
         samples_per_frame = len(audio)/n_total
  阶段2：每 chunk 取 [n_total - n_new - context :] 滑窗解码，
         裁掉前 round(n_ctx * samples_per_frame) 样本，只保留新增部分。

decoder 本身是 causal 的，窗口起点不影响内部结果，因此 native 复用
qtts_vocoder_decode 对子窗口解码即可，无需新算子。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import ref_env  # noqa: F401  必须在 torch/transformers 之前导入

import numpy as np
import torch
from safetensors.torch import load_file

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def read_codes(path: str, eos_id: int) -> np.ndarray:
    """native QTTS_DUMP_CODES 格式：frames(int32), groups(int32), codes...

    native 的 frame loop 把 EOS 帧也计入再 break；上游 generate() 返回的 codes
    不含 EOS 帧，因此对拍前先裁掉（否则 codebook id 越界）。
    """
    raw = Path(path).read_bytes()
    vals = np.frombuffer(raw, dtype=np.int32)
    frames, groups = int(vals[0]), int(vals[1])
    codes = vals[2:].reshape(frames, groups).copy()
    if codes.shape[0] and codes[-1, 0] == eos_id:
        codes = codes[:-1]
    return codes


def load_decoder(model_dir: str, device: str):
    # 用 qwen_tts 包注册自定义模型类，再加载 speech_tokenizer 的 config/weights。
    import qwen_tts.core  # noqa: F401  触发注册
    from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
        Qwen3TTSTokenizerV2Model,
    )
    from qwen_tts.core.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import (
        Qwen3TTSTokenizerV2Config,
    )
    tdir = Path(model_dir) / "speech_tokenizer"
    config = Qwen3TTSTokenizerV2Config.from_pretrained(str(tdir))
    model = Qwen3TTSTokenizerV2Model(config).eval().to(device)
    sd = load_file(str(tdir / "model.safetensors"), device=device)
    # 只加载 decoder 分支；encoder 权重不参与解码，strict=False 忽略。
    missing, unexpected = model.load_state_dict(sd, strict=False)
    return model, (missing, unexpected)


@torch.inference_mode()
def decode_wav(model, codes_t: torch.Tensor, device: str) -> np.ndarray:
    out = model.decode(codes_t.unsqueeze(0))
    if isinstance(out, tuple):
        wav = out[0][0]
    else:
        wav = out.audio_values[0]
    return wav.detach().float().cpu().numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=r"D:/AI/Faster-Qwen3-tts/models/Qwen3-TTS-12Hz-1.7B-Base")
    ap.add_argument("--codes", default=str(Path(__file__).resolve().parent.parent /
                                          "artifacts/golden/streaming/codes.bin"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent /
                                            "artifacts/golden/streaming"))
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--context", type=int, default=25)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    import json
    cfg = json.loads((Path(args.model_dir) / "config.json").read_text(encoding="utf-8"))
    eos_id = cfg["talker_config"]["codec_eos_token_id"]

    codes = read_codes(args.codes, eos_id)
    if codes.ndim != 2 or codes.shape[1] != 16:
        raise RuntimeError(f"codes 形状异常: {codes.shape}")
    T = codes.shape[0]
    print(f"codes: frames={T} groups=16 chunk_size={args.chunk_size} context={args.context}")

    model, (missing, unexpected) = load_decoder(args.model_dir, dev)
    print(f"decoder loaded: missing={len(missing)} unexpected={len(unexpected)}")
    codes_t = torch.from_numpy(codes.astype(np.int64)).to(dev)

    # 整段解码
    full = decode_wav(model, codes_t, dev)
    np.save(out_dir / "full.npy", full)
    print(f"full wav: {len(full)} samples")

    # 流式滑窗分块解码
    context = args.context
    calibration = max(context, args.chunk_size)
    all_codes = []
    prev_gen_len = 0
    spf = None
    chunks = []
    start = 0
    idx = 0
    while start < T:
        end = min(start + args.chunk_size, T)
        all_codes.append(codes_t[start:end])
        flat = torch.cat(all_codes, dim=0)
        n_total = flat.shape[0]
        n_new = end - start

        if spf is None:
            # 阶段1：全量累积解码，new_audio = 当前 gen 减去上一块已吐出的部分。
            audio = decode_wav(model, flat, dev)
            gen = audio
            new_audio = gen[prev_gen_len:]
            prev_gen_len = len(gen)
            if n_total >= calibration:
                spf = len(gen) / n_total
        else:
            # 阶段2：滑窗解码，直接裁掉左上下文样本（不再用 prev_gen_len）。
            ctx_start = max(0, n_total - n_new - context)
            window = flat[ctx_start:]
            audio = decode_wav(model, window, dev)
            n_ctx = window.shape[0] - n_new
            ctx_samples = int(round(n_ctx * spf))
            new_audio = audio[ctx_samples:] if n_ctx > 0 else audio
        chunks.append(new_audio)
        np.save(out_dir / f"chunk_{idx:03d}.npy", new_audio)
        print(f"  chunk {idx}: frames=[{start},{end}) new_samples={len(new_audio)} spf={spf}")
        start = end
        idx += 1

    stream = np.concatenate(chunks)
    np.save(out_dir / "stream.npy", stream)
    d = np.abs(full[:len(stream)] - stream)
    print(f"stream wav: {len(stream)} samples; full-vs-stream maxdiff={d.max():.3e} "
          f"rms={np.sqrt((d*d).mean()):.3e}")
    meta = {
        "frames": T, "chunk_size": args.chunk_size, "context": context,
        "calibration": calibration, "full_samples": len(full), "stream_samples": len(stream),
        "samples_per_frame": spf,
    }
    (out_dir / "streaming.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"PASS: streaming golden written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
