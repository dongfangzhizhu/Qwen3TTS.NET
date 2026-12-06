# Qwen3TTS.NET

Qwen3-TTS 的**纯 native（C + CUDA）实现**，.NET 负责封装与 WebUI。不嵌入 Python、不依赖 libtorch。

## 架构

```
engine/            纯 C + CUDA 推理引擎
  src/qtts.h               引擎内部 API（配置 / 张量 / 模型 / 生成请求）
  src/qtts_safetensors.c   权重加载（mmap，跨平台；兼容 __metadata__ 头部）
  src/qtts_config.c        config.json 解析（含语言表 / 预置音色表）
  src/qtts_tokenizer.c     Qwen2 BPE 分词
  src/qtts_kernels.cu      RMSNorm / RoPE / GQA / SwiGLU / 屏蔽 / 重复惩罚 / 采样
  src/qtts_gpu.cu          设备管理与权重上传
  src/qtts_model.c         talker 28 层 + predictor 5 层权重加载
  src/qtts_decode.cu       自回归 decode（prompt 构造 / prefill / 逐帧预测）
  src/qtts_vocoder*.{c,cu} 12Hz 声码器（逐层对齐 golden）
  src/qtts_pipeline.c      端到端编排 + WAV 写入
  reference/               qwen-tts 上游源码（规格参考，不参与编译）
native/            C ABI 动态库（Qwen3TTSNative.dll / libQwen3TTSNative.so）
src/Qwen3TTS.Native       P/Invoke + 引擎句柄生命周期
src/Qwen3TTS.Core         模型切换 / 合成请求 / 音频解析 / 角色档案
src/Qwen3TTS.Web          Minimal API + 四页签 WebUI
tests/Qwen3TTS.Tests      WAV 解析与配置序列化单元测试
```

## 状态（2026-12-06）

| 模块 | 状态 | 证据 |
|---|---|---|
| C/CUDA 引擎编译链接 | ✅ | MSVC 14.51 + CUDA 13.3，DLL 355 KB，告警 0 |
| 12Hz 声码器 | ✅ | 与 golden 逐层对齐 corr 0.999999 / RMSE 1.35e-4 |
| 自回归 decode（CustomVoice + 预置音色） | ✅ | 60 帧 × 16 组逐 token 与参考实现一致 |
| 自回归 decode（VoiceDesign + instruct） | ✅ | 60 帧 exact，instruct 分词与 HF 逐 id 一致 |
| logits 后处理（suppress / repetition / 采样） | ✅ | greedy 由 32 s 失控 → 8.32 s 自然 EOS |
| 端到端音质 | ✅ | ASR 回译与输入文本逐字一致 |
| .NET 封装 + 四页签 WebUI | ✅ | /api/{tts,design,reuse,characters,doctor,catalog} 实测通过 |
| 复制音色（speaker encoder / ICL） | ⛔ 未实现 | 接口返回 501；需接入 ECAPA-TDNN 与 ICL 提示 |

### 能力边界（重要）

- **Base 模型只用于声音复刻（voice clone）**。纯文本 TTS 若用 Base + 无 speaker，
  prompt 缺少 codec 语义提示，实测会出现长时间前导静音 —— 这是上游设计，不是缺陷。
  纯文本 TTS 请使用 **CustomVoice（预置音色）** 或 **VoiceDesign（instruct）**。
- 采样默认对齐上游 talker：`temperature=0.9 / top_k=50 / top_p=1.0 / repetition_penalty=1.05`。
  `temperature<=0` 走 greedy，用于逐 token 对齐测试。

## 构建

native（Windows，MSVC + CUDA 13.3）：

```powershell
python .build_cuda.py      # 编译 .cu / .c 到 .obj
python .link_native.py     # 链接 artifacts/native/Windows-AMD64/Qwen3TTSNative.dll
```

native（Linux）：

```bash
bash scripts/build-native-linux.sh
```

.NET：

```bash
dotnet build Qwen3TTS.NET.sln -c Release
dotnet test  Qwen3TTS.NET.sln
```

## 运行

```bash
set QWEN3TTS_MODEL_ROOT=D:\AI\convert\TTS\Faster-Qwen3-tts\models
set QWEN3TTS_MODEL_KEY=custom_voice
dotnet run --project src/Qwen3TTS.Web --urls http://localhost:7860
```

环境变量：

| 变量 | 说明 |
|---|---|
| `QWEN3TTS_MODEL_ROOT` | 含 `Qwen3-TTS-12Hz-*` 子目录的模型根目录 |
| `QWEN3TTS_MODEL_KEY` | `custom_voice` / `voice_design` / `base` / `custom_voice_small` / `base_small` |
| `QWEN3TTS_DEVICE` | CUDA 设备序号，默认 0 |
| `QWEN3TTS_OUTPUT` | 音频与角色档案落盘目录 |
| `QWEN3TTS_CUDA_BIN` | CUDA 运行时 DLL 目录（默认自动探测，Windows 下用于预加载 cublas） |
| `QWEN3TTS_NATIVE_LIB` | 直接指定 native 库路径（调试用） |

## 校验工具（工作区根目录，不参与构建）

| 脚本 | 用途 |
|---|---|
| `.ref_talker.py` | torch 参考实现（golden），支持 instruct / 屏蔽 / 重复惩罚 |
| `.parity_codes.py` | native 与 golden 逐 token、逐层张量比对，输出 EXACT_MATCH |
| `.synth_probe.py` | 合成探测：时长 / RMS / 前后静音 / 0.5 s 包络 |
| `.asr_check.py` | ASR 回译校验（复用本地 faster-whisper，不联网） |
| `.instr_truth.py` | 取 instruct 模板的 HF 分词真值 |

## 参考

- `D:/AI/convert/QwenZImage.NET`：纯 C + CUDA + .NET 的架构范式
