#!/usr/bin/env python3
"""导出 ICL prompt embedding 的 FP32 golden，供 native 逐元素对拍。

输入：
  - native 测试落盘的 ids 文件（assistant 模板 token + 正文）
  - native 测试落盘的 ref_ids 文件（参考文本 token）
  - codec encoder golden 的 codes.bin（ref_code, [T][16]）

计算严格按上游 generate_icl_prompt(..., non_streaming_mode=True) 与
Qwen3TTSTalkerForConditionalGeneration.generate 的 prompt 拼接顺序：
  head = role(3) + codec 提示段(segB) + instruct(可选)
  icl  = [ref_text + text + eos] + codec_pad  ||  [codec_bos + ref_code] + tts_pad
  prompt = head + icl

权重来自 model.safetensors，全程 FP32（关闭 TF32），与 native kernel 对齐。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import ref_env  # noqa: F401  必须在 torch/transformers 之前导入

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def read_i32(path: str) -> np.ndarray:
    raw = Path(path).read_bytes()
    return np.frombuffer(raw, dtype=np.int32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=r"D:/AI/Faster-Qwen3-tts/models/Qwen3-TTS-12Hz-1.7B-Base")
    ap.add_argument("--ids", required=True, help="native dump 的 prompt ids（int32 裸数组）")
    ap.add_argument("--ref-ids", required=True, help="native dump 的 ref_text ids（int32 裸数组）")
    ap.add_argument("--codes", required=True, help="codec encoder golden 的 codes.bin（形状头+int32）")
    ap.add_argument("--out", required=True, help="输出 prompt golden .npy")
    ap.add_argument("--language", default="", help="语言名；为空走 nothink 路径")
    ap.add_argument("--speaker", default="", help="预置音色名；ICL 通常为空（用 x-vector）")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = json.loads((Path(args.model_dir) / "config.json").read_text(encoding="utf-8"))
    tc = cfg["talker_config"]
    H = tc["hidden_size"]

    ids = read_i32(args.ids).tolist()
    ref_ids = read_i32(args.ref_ids).tolist()

    raw = Path(args.codes).read_bytes()
    ndim = int(np.frombuffer(raw[:4], dtype=np.int32)[0])
    shape = tuple(int(x) for x in np.frombuffer(raw[4:4 + 4 * ndim], dtype=np.int32))
    codes = np.frombuffer(raw[4 + 4 * ndim:], dtype=np.int32).reshape(shape)
    if codes.ndim != 2 or codes.shape[1] != 16:
        raise RuntimeError(f"ref_code 形状异常: {codes.shape}")
    ref_codes = torch.from_numpy(codes.copy()).to(dev)

    w = load_file(str(Path(args.model_dir) / "model.safetensors"), device=dev)
    w = {k: v.to(torch.float32) for k, v in w.items()}

    temb = w["talker.model.text_embedding.weight"]
    cemb = w["talker.model.codec_embedding.weight"]
    pcemb = [w[f"talker.code_predictor.model.codec_embedding.{i}.weight"] for i in range(15)]

    def tproj(id_list: list[int]) -> torch.Tensor:
        e = temb[torch.tensor(id_list, device=dev)]
        x = F.linear(e, w["talker.text_projection.linear_fc1.weight"],
                     w["talker.text_projection.linear_fc1.bias"])
        x = F.silu(x)
        return F.linear(x, w["talker.text_projection.linear_fc2.weight"],
                        w["talker.text_projection.linear_fc2.bias"])

    tts_bos = cfg["tts_bos_token_id"]
    tts_eos = cfg["tts_eos_token_id"]
    tts_pad = cfg["tts_pad_token_id"]
    c_nothink = tc["codec_nothink_id"]
    c_think = tc["codec_think_id"]
    c_think_bos = tc["codec_think_bos_id"]
    c_think_eos = tc["codec_think_eos_id"]
    c_pad = tc["codec_pad_id"]
    c_bos = tc["codec_bos_id"]

    sp = tproj([tts_bos, tts_eos, tts_pad])  # [3,H]

    # ---- head: role(3) + codec 提示段（与 ref_talker.py build_prompt 一致）----
    n_text = len(ids) - 8
    if n_text <= 0:
        raise RuntimeError("ids 长度不足模板")
    segA = tproj(ids[:3])

    lang_table = tc.get("codec_language_id", {})
    lang_id = lang_table.get(args.language.strip().lower()) if args.language.strip() else None
    spk_table = tc.get("spk_id", {})
    spk_id = spk_table.get(args.speaker.strip().lower()) if args.speaker.strip() else None

    if lang_id is None:
        sem = [c_nothink, c_think_bos, c_think_eos]
    else:
        sem = [c_think, c_think_bos, lang_id, c_think_eos]
    has_spk = spk_id is not None
    if has_spk:
        sem = sem + [spk_id]
    segB_n = len(sem) + 1
    pads = torch.stack([sp[2]] * (segB_n - 1) + [sp[0]], dim=0)
    segB = pads + cemb[torch.tensor(sem + [c_pad], device=dev)]
    head = torch.cat([segA, segB], dim=0)

    # ---- ICL 段（non_streaming）----
    # text: text_projection(text_embedding([ref_id, text_id])) + eos
    combined = ref_ids + ids[3:3 + n_text]
    text_embed = tproj(combined)
    text_embed = torch.cat([text_embed, sp[1].view(1, H)], dim=0)  # + tts_eos
    text_lens = text_embed.shape[0]

    # codec: Σ_g emb_g(ref_code[:, g])，前置 codec_bos
    T = int(ref_codes.shape[0])
    codec_sum = cemb[ref_codes[:, 0]]  # [T,H]
    for g in range(1, 16):
        codec_sum = codec_sum + pcemb[g - 1][ref_codes[:, g]]
    codec_embed = torch.cat([cemb[torch.tensor([c_bos], device=dev)], codec_sum], dim=0)  # [T+1,H]

    # text 段加 codec_pad；codec 段加 tts_pad；两段顺序拼接
    icl_text = text_embed + cemb[torch.tensor([c_pad], device=dev)].view(1, H)
    icl_codec = codec_embed + sp[2].view(1, H)
    icl = torch.cat([icl_text, icl_codec], dim=0)

    prompt = torch.cat([head, icl], dim=0)
    arr = prompt.detach().cpu().numpy()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, arr)
    print(f"golden prompt: positions={arr.shape[0]} hidden={arr.shape[1]} "
          f"(head={head.shape[0]} icl_text={text_lens} icl_codec={codec_embed.shape[0]})")
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
