# Qwen3TTS.NET

[English](README.md) · **中文**

Qwen3-TTS 的**纯 native 实现**：推理链路全部由 C 与 CUDA 完成，不嵌入 Python、不依赖 libtorch。
.NET 只负责 P/Invoke 封装与 WebUI，核心是一个可独立分发的动态库（Windows `.dll` / Linux `.so`）。

已对齐 `Faster-Qwen3-tts`（下称“参考实现”）的功能，并在**端到端 RTF 上快于参考实现**——
下文所有数字都是本机同机同文本实测，不是估算。

---

## 目录

- [亮点](#亮点)
- [环境要求](#环境要求)
- [性能](#性能)
- [功能对照](#功能对照)
- [架构](#架构)
- [构建](#构建)
- [安装与使用](#安装与使用)
- [C ABI](#c-abi)
- [环境变量](#环境变量)
- [正确性验证](#正确性验证)
- [跨平台验证](#跨平台验证)
- [已知边界](#已知边界)
- [参考](#参考)

---

## 亮点

- 无 Python、无 libtorch：权重直接从 `safetensors` mmap，所有算子是手写 CUDA
  （RMSNorm / RoPE / GQA / SwiGLU / GEMV / 采样）。
- 独立动态库只有 7 个导出符号的 C ABI；Windows 与 Linux 原生库打进**同一个** NuGet 包。
- BF16 权重驻留显存、FP32 计算；predictor 段固化成 CUDA graph。
- 覆盖参考 CLI 的 `custom` / `design` / `clone`（x-vector 路线），另有常驻 WebUI。
- 与 PyTorch 参考实现逐 token 对齐验证。

---

## 环境要求

| 组件 | 要求 |
|---|---|
| GPU | NVIDIA，计算能力 8.0+（Ampere / Ada / Hopper）；CUDA 13.x 运行时 |
| Windows 构建 | MSVC x64 工具链、Windows SDK、**CMake >= 4.5**、CUDA Toolkit 13.3 |
| Linux 构建 | GCC 12+、CMake 3.25+、CUDA Toolkit 13.x |
| .NET | .NET 10 SDK / 运行时 |
| 模型 | `Qwen3-TTS-12Hz-*` 目录；权重**不随包分发** |

> CMake 3.31 无法识别 CUDA 13.3（`CMakeCUDACompilerId.cu failed`），本机用 3.31.10 复现过，
> 因此 Windows CI 会显式安装 CMake 4.5。
> GitHub 的 `windows-latest` 镜像（Windows 2025 / VS 18）会让 `cudafe++` 以
> `0xC0000005` 崩溃，发布 workflow 改用 `windows-2022`。

---

## 性能

模型 `Qwen3-TTS-12Hz-1.7B-CustomVoice` / 音色 `serena` / greedy / 同一段文本（输出 128 帧 = 10.24 s 音频）。
GPU：RTX 4090 24 GB；测试环境 Windows + CUDA 13.3。

| 实现 | 稳态 wall | 音频时长 | **RTF** | 显存 | 备注 |
|---|---|---|---|---|---|
| Faster-Qwen3-tts（torch bf16 + sdpa + CUDA graph） | 2.780 s | 10.59 s | 0.263 | 4.45 GiB | 加载 90.5 s + 预热 29.2 s |
| native，FP32 权重（改造前） | 4.203 s | 10.24 s | 0.410 | 7.9 GiB | 每帧 27.99 ms |
| **native，BF16 驻留 + predictor CUDA graph + GEMV 调优** | **2.269 s** | 10.24 s | **0.222** | 5090 MiB | 每帧 10.5 ms |
| native，CMake 多架构 fat 构建 | 2.305 s | 10.24 s | 0.225 | 5090 MiB | 同一份代码 |

比参考实现快约 **18%**（2.269 s vs 2.780 s），显存低约 14%。
启动侧差距更大：native 加载 1.5 s；参考实现的 90.5 s 里含 torch 导入，口径不完全对等，仅供参考。

按阶段拆解（`QTTS_PROFILE_TIME=1`）：

```
frames=128  frame_loop=1.345s (10.5 ms/frame)  vocoder=0.542s
```

音色复制（clone，8.32 s 参考音频 → 6.24 s 输出）：

```
create 1.66s   synthesize wall=1.629s   dur=6.240s   RTF=0.261
```

### 优化过程中确认的两件事

1. **逐帧 decode 不是权重带宽瓶颈。** FP32→BF16 驻留让每帧权重流量减半，
   但每帧只从 27.99 ms 降到 24.96 ms。真正的开销是**内核提交次数**：
   一帧里 predictor 要跑 16 组 × 5 层，约 1400 次内核启动。
   把这段固化成 CUDA graph（位置固定 0..15、读写地址全固定）后，整段塌缩成一次提交，
   每帧 24.96 → 18.0 ms。
2. **GEMV 的 occupancy 不是主因。** 把“一个 warp 一行”改成“一个 block 一行、行内按 K 切 8 段”
   后只有 2% 收益（18.0 → 17.8 ms），但归约顺序更规整，保留。

---

## 功能对照

以参考实现的 CLI 定义为准（`faster_qwen3_tts/cli.py` 的 `build_parser()`）。

| 能力 | 参考 CLI | native | 说明 |
|---|---|---|---|
| 预置音色合成 | `custom --speaker` | ✅ | 走 CustomVoice 权重 |
| 指令控制音色 | `custom --instruct` | ✅ | instruct 文本经模型自带分词 |
| 指令式音色设计 | `design --instruct` | ✅ | 走 VoiceDesign 权重 |
| 参考音频音色复制 | `clone --ref-audio` | ✅ | 默认 ECAPA-TDNN → 2048 维 x-vector；也可走 ICL ref_code |
| 参考文本 | `clone --ref-text` | ✅ | `icl_mode=true` 时必填；x-vector 路线忽略 |
| ICL 模式（参考音频语义 token） | `clone` 默认模式 | ✅ `icl_mode=true` | native Mimi encoder → ref_code 提示 + 声码器参考段裁剪，逐层/逐元素对拍通过 |
| 流式生成 | `--streaming --chunk-size` | ✅ 已实现 | 增量 PCM 回调；CLI `--streaming`、HTTP `POST /api/tts/stream`；分块对拍 maxdiff 4.2e-4 |
| 逐步喂文本 | `--no-non-streaming-mode` | ⛔ 固定全量 prefill | |
| 常驻服务 | `serve`（stdin 协议） | ✅ CLI `serve` + WebUI | CLI 逐行 JSON 协议；WebUI 为 HTTP 接口 |
| 音色列表 | `--list-speakers` | ✅ `/api/catalog` 的 `speakers` / CLI `list` | |
| greedy | `--greedy` | ✅ `temperature<=0` | |
| 采样参数 | `--temperature --top-k --repetition-penalty` | ✅ 同 | 另加 `top_p` / `seed` / `min_new_tokens` / `subtalker_*` |
| 最大帧数 | `--max-new-tokens`（默认 2048） | ✅ 同 | |
| 多语言 | `--language` | ✅ | 语言表来自 `config.json` 的 `codec_language_id` |
| 设备选择 | `--device cuda/cpu` | ⛔ 仅 CUDA | |
| 权重精度 | `--dtype bf16/fp16/fp32` | ✅ 同 | 创建引擎时传 `dtype` 或设 `QWEN3TTS_DTYPE`；计算始终 FP32 |
| 输出 WAV | `--output` | ✅ | 24 kHz / mono / 16-bit |
| 多候选音色设计 | Studio WebUI 候选 1–5 | ✅ `/api/design/candidates` | 前端可试听并选用后再固化为角色 |
| 按行批量合成 | Studio 每句一个 WAV | ✅ `/api/tts/batch`、`/api/reuse/speak/batch`、CLI | |
| 角色 prompt 固化与复用 | Studio `characters.py`（`prompt.pt`） | ✅ native `.qprompt`（ref_code + x-vector）；`characters/<name>/character.json`；CLI `character`/`speak`、Web `/api/characters/create` 与 `/api/reuse/speak` | |

一句话结论：**custom / design / clone（x-vector 与 ICL 两条路线）、streaming 与角色固化均已迁移完成。**

流式合成在 codec 帧生成过程中即吐出 PCM：CLI 用 `--streaming [--chunk-size 8] [--context 25]`，
HTTP 用 `POST /api/tts/stream`（chunked `audio/wav`，RIFF 长度填 `0xFFFFFFFF` 以支持边下边播）。
.NET 门面通过 `SynthesizeStreamAsync` 暴露 `IAsyncEnumerable<AudioChunk>`。
分块声码器输出与 Python 参考逐元素对拍通过（7 块 / 94,080 样本，maxdiff 4.2e-4）；
native 增量吐出与已验证的分块解码器逐样本完全一致。

角色固化把 ICL prompt（ref_code + x-vector）保存为 native 小端 `.qprompt`（对应上游 `prompt.pt`）。
`characters/<名称>/` 下含 `character.json`、`reference.wav`、`prompt.qprompt`；合成时直接加载 prompt，
跳过 codec/speaker encoder。native 测试确认固化 prompt 与直接用参考音频编码产出的音频逐字节一致（零差异）。

**「音色设计」保存即固化**：`POST /api/characters` 带 `sampleUrl` + `sampleText` 时，会把选中的候选样音
复制成 `reference.wav` 并提取 `prompt.qprompt`（`refText` 取试听文本），同名保存按覆盖处理——
只有元数据、没有参考音频的角色无法复用，前端会标注「未固化，不可复用」。
旧的扁平 `characters/<名称>.json` 仍可读取，但只能给档案元信息，复用时会提示重新固化。

**角色删除**：`DELETE /api/characters/{name}` 会递归删除 `characters/<名称>/`（含
`character.json`、`reference.wav`、`prompt.qprompt`）并顺带清掉同名旧扁平 json；
角色不存在时返回可读错误。WebUI 在②复用音色的角色卡片与①音色设计的「删除同名角色」
都有入口，CLI 用 `qwen3tts character --name 角色名 --delete`。

**路径编码**：角色名可以含中文/空格。引擎所有文件读写都走 `qtts_path_*`（Windows 下
UTF-8 → UTF-16 后 `_wfopen`），不再用按 ANSI 代码页解释的 `fopen`——旧实现会把中文路径
按 GBK 配对解码、连路径分隔符一起吞掉，表现为"保存成功后复用报 `rc=2 EIO`"。

---

## 架构

```
engine/                     纯 C + CUDA 推理引擎（无 .NET 依赖）
  src/qtts.h                引擎内部 API（配置 / 张量 / 模型 / 生成请求）
  src/qtts_safetensors.c    权重加载：mmap（Win32 CreateFileMapping / POSIX mmap）
  src/qtts_config.c         config.json 解析（含语言表 / 预置音色表 / 声码器参数）
  src/qtts_tokenizer.c      Qwen2 BPE 分词
  src/qtts_gpu.cu           设备管理、权重上传、BF16 直传校验
  src/qtts_model.c          talker 28 层 + predictor 5 层权重加载（BF16 驻留）
  src/qtts_kernels.cu       RMSNorm / RoPE / GQA / SwiGLU / 屏蔽 / 重复惩罚 / 采样
  src/qtts_decode.cu        prompt 构造 / prefill / 逐帧 decode + CUDA graph
  src/qtts_vocoder*.{c,cu}  12 Hz 声码器
  src/qtts_mel.c            128 维 mel（host FFT）
  src/qtts_speaker.cu       ECAPA-TDNN 说话人编码器（Res2Net + SE + ASP）
  src/qtts_audio_io.c       WAV 读取（PCM 8/16/24/32 + float32/64）与 16 抽头 sinc 重采样
  src/qtts_pipeline.c       端到端编排
  reference/                上游源码（规格参考，不参与编译）
native/                     C ABI 动态库 + CMakeLists
src/Qwen3TTS.Native         P/Invoke、库定位、句柄生命周期
src/Qwen3TTS.Core           模型目录 / 合成请求 / 音频解析 / 角色档案 / catalog
src/Qwen3TTS.Web            Minimal API + WebUI
tests/Qwen3TTS.Tests        NUnit（WAV 解析 / 配置序列化）
samples/Qwen3TTS.SmokeTest  只引 NuGet 包的独立消费者
scripts/                    两平台原生库构建脚本
```

关键设计：

- **权重按 BF16 驻留，计算用 FP32。** safetensors 里本来就是 BF16，bf16→f32 是精确扩展，
  所以数值与上游一致、显存与带宽各减半。
- **token 全程留在显存。** 15 组预测器码不再逐组回主机同步，一帧只在末尾同步一次。
- **predictor 段固化成 CUDA graph。** 该段位置固定、地址固定，采样种子改为显存计数器
  （`atomicAdd` 推进），保证每次 replay 拿到新的随机序列。
- **音色位复用同一个 prompt 槽位。** `speaker_id >= 0` 走 `codec_embedding` 查表；
  给了 x-vector 就用参考音频的 2048 维向量覆盖该行。

---

## 构建

### 原生库

Windows（自定位 MSVC / Windows SDK / CUDA，不依赖 vcvars）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-native-windows.ps1
# 产出 artifacts/native/Windows-AMD64/Qwen3TTSNative.dll
```

Linux：

```bash
bash scripts/build-native-linux.sh
# 产出 artifacts/native/Linux-x86_64/libQwen3TTSNative.so
```

可选参数：`-Config Release|RelWithDebInfo|Debug`、`-Arch "89-real;90-virtual"`、`-Stub`（不带 CUDA，仅验证 C ABI）。
CUDA 架构默认 `80-real;86-real;89-real;90-virtual`——四个 SASS 加一份 PTX，覆盖 Ampere/Ada/Hopper 并保留前向兼容。

同时会构建 C ABI 冒烟测试 `qtts_smoke`（`-DQTTS_BUILD_TESTS=OFF` 可关闭），不经过 .NET 直接验证动态库：

```bash
qtts_smoke <model_root> <out_dir> [ref_wav]
```

它依次跑 custom_voice、custom+instruct、voice_design、clone（给了参考音频时）与两条错误路径，
并校验输出 WAV 的采样率与时长，全通过才返回 0。

### .NET

```bash
dotnet build Qwen3TTS.NET.sln -c Release
dotnet test  tests/Qwen3TTS.Tests/Qwen3TTS.Tests.csproj
```

---

## 安装与使用

### NuGet

```bash
dotnet add package Qwen3TTS
```

包内布局：托管层在 `lib/net10.0`，原生库在 `runtimes/{win-x64,linux-x64}/native`，
由 `NativeHost` 的解析器定位。**无包级依赖**（CI 已校验）。模型权重不随包分发，需自行准备 `Qwen3-TTS-12Hz-*` 目录。

```csharp
using Qwen3TTS.Core;

var client = new Qwen3TtsClient(new HostConfig
{
    ModelRoot = @"D:\models",   // 含 Qwen3-TTS-12Hz-1.7B-CustomVoice 等子目录
    ModelKey  = "custom_voice",
});

AudioInfo info = await client.SynthesizeAsync(new SynthesisRequest
{
    Text = "你好，这是原生推理引擎。",
    Speaker = "serena",
});

// 落盘路径由引擎按 OutputRoot/audio/<时间戳>_<guid>.wav 生成，从返回值取
Console.WriteLine($"{info.Path}  {info.DurationS:F2}s  sr={info.SampleRate}  peak={info.Peak:F3}");
```

`SynthesisRequest` 的字段：`Text` `Language` `Speaker` `Instruct` `RefAudio` `RefText`
`IclMode`（false = x-vector 克隆；true = ICL ref_code，需同时给 `RefAudio` + `RefText`）
`Temperature`(0.9) `TopK`(50) `TopP`(1.0) `RepetitionPenalty`(1.05) `MaxNewTokens`(2048)
`MinNewTokens`(2) `Seed`(2026) `SubtalkerDoSample/TopK/TopP/Temperature`（null = 继承 talker）。
`Temperature = 0` 表示 greedy。输出文件路径**不可指定**，以 `AudioInfo.Path` 为准。

### 消费包自检（samples/Qwen3TTS.SmokeTest）

`samples/Qwen3TTS.SmokeTest` 是一个**只引 NuGet 包、不引任何 ProjectReference** 的独立控制台程序，
加载的就是 NuGet 实际提供的 DLL：

```bash
dotnet build samples/Qwen3TTS.SmokeTest -c Release
dotnet run --project samples/Qwen3TTS.SmokeTest -c Release -- \
    --models /path/to/models \
    --out    /tmp/qtts-smoke \
    --ref    /path/to/ref.wav        # 可选；不给则跳过 clone 用例
```

流程：`doctor` + `catalog` 诊断 → 四个合成用例（custom_voice / custom+instruct / voice_design / clone）
→ 逐个校验 `SampleRate == 24000`、`DurationS > 0.3`、`SizeBytes >= 1000`、`Peak ∈ (0,1]`、文件存在
→ 打印 wall / 时长 / RTF 汇总表。**全部通过才返回 0。**

未发布的本地版本可直接用本地包源验证（不必等 nuget.org 生效）：

```bash
dotnet pack src/Qwen3TTS.Core -c Release -o nupkg
dotnet build samples/Qwen3TTS.SmokeTest -c Release -p:RestoreSources=<repo>/nupkg
```

> `Verify package contents` 这一步会拒绝任何写进 nuspec 的包级依赖。
> `Qwen3TTS.Native` 是 `IsPackable=false`，`ProjectReference` 必须带 `PrivateAssets="all"`，
> 否则消费者 restore 会 NU1101 失败。

### WebUI

```bash
export QWEN3TTS_MODEL_ROOT=/path/to/models
export QWEN3TTS_MODEL_KEY=custom_voice
dotnet run --project src/Qwen3TTS.Web --urls http://localhost:7860
```

接口：`/api/{tts,design,clone,upload,reuse/speak,characters,catalog,health,doctor}`。

---

## C ABI

头文件 `native/include/qtts_native.h`，导出符号只有 7 个，导出表干净（`CMAKE_C_VISIBILITY_PRESET hidden`）。

```c
#include "qtts_native.h"

QttsHandle* h = qtts_create("{\"model_root\":\"D:/models\",\"model_key\":\"custom_voice\"}");
if (!h) { fprintf(stderr, "%s\n", qtts_last_error()); return 1; }

const char* req = "{\"text\":\"你好\",\"language\":\"Chinese\",\"speaker\":\"serena\"}";
int rc = qtts_synthesize(h, req, "out.wav");
if (rc != 0) fprintf(stderr, "%s\n", qtts_last_error());

qtts_destroy(h);
```

请求 JSON 支持的字段：`text` `language` `speaker` `instruct` `ref_audio` `ref_text`
`icl_mode` `temperature` `top_k` `top_p` `repetition_penalty` `max_new_tokens`
`min_new_tokens` `seed` `subtalker_dosample` `subtalker_top_k` `subtalker_top_p`
`subtalker_temperature`。
Windows 路径拼进 JSON 时必须转义反斜杠（`\\`）——`qtts_smoke` 已处理。
输出 WAV 的父目录会自动创建。

---

## 环境变量

| 变量 | 作用域 | 说明 |
|---|---|---|
| `QWEN3TTS_MODEL_ROOT` | .NET | 含 `Qwen3-TTS-12Hz-*` 子目录的模型根目录 |
| `QWEN3TTS_MODEL_KEY` | .NET | `custom_voice` / `voice_design` / `base` / `custom_voice_small` / `base_small` |
| `QWEN3TTS_DEVICE` | .NET | CUDA 设备序号，默认 0 |
| `QWEN3TTS_DTYPE` | .NET | 权重驻留精度 `bf16`（默认）/ `fp16` / `fp32` |
| `QWEN3TTS_OUTPUT` | .NET | 音频与角色档案落盘目录 |
| `QWEN3TTS_CUDA_BIN` | .NET | CUDA 运行时 DLL 目录（默认自动探测；Windows 下用于预加载 cublas） |
| `QWEN3TTS_NATIVE_LIB` | .NET | 直接指定 native 库路径 |
| `QTTS_WEIGHT_DTYPE` | 引擎 | `bf16` / `fp16` / `fp32` 驻留精度（未显式配置时生效） |
| `QTTS_WEIGHT_F32` | 引擎（兼容） | `=1` 等价于 `QTTS_WEIGHT_DTYPE=fp32` |
| `QTTS_PROFILE_TIME` | 引擎（调试） | `=1` 时打印帧循环与声码器耗时 |
| `QTTS_DUMP_CODES` | 引擎（调试） | 指定路径，落盘本次生成的 codec token 序列 |
| `QTTS_DUMP_LOGITS` / `QTTS_DUMP_PAST` | 引擎（调试） | 落盘 prefill 后 logits / 隐状态 |

---

## 正确性验证

逐 token 对齐（不靠听感）：

```bash
python .parity_codes.py "文本" Chinese serena custom_voice     # native vs torch 参考实现
```

- greedy 下 **40 帧 × 16 组 codec token 全部一致**（`EXACT_MATCH=True`）。
- 分层张量比对：prompt 相关系数 1.000000（maxdiff 1.2e-07）、
  past hidden 1.000000（2.0e-05）、logits 1.000000（2.3e-05）。
- 音色复制：参考音频与输出音频的 x-vector 余弦 **0.9896**（无关女声 0.9294、无关男声 0.9666）；
  44.1 kHz 参考走重采样分支后余弦 **0.9914**。
- ICL codec encoder 逐层对拍 maxdiff < 1e-3、ref_code **608 个 token 全部一致**；
  ICL prompt 逐元素对拍 maxdiff 5.96e-08（62 × 2048 全部一致）。
- `dotnet test`：32/32 通过。
- 新增功能测试：`qtts_subtalker_test`（predictor 采样独立性）、`qtts_min_tokens_test`（前 N 帧禁 EOS）、
  `qtts_dtype_test`（三种驻留精度）、`qtts_codec_test`（Mimi encoder 逐层 + codes 对拍）、
  `qtts_icl_prompt_test` + `scripts/verify_icl_prompt.py`（ICL prompt 逐元素对拍）、
  `qtts_prompt_test`（.qprompt round-trip + 音色一致性）、
  `qtts_repeat_test`（同 handle 逐字节可复现 + 帧数/EOS 统计与音频长度自洽 + 截断信号）、
  `qtts_path_test`（中文/空格路径下 .qprompt 与 WAV 落盘与读回 + 错误串可操作）、
  `scripts/smoke_icl.py`（ICL 端到端）、`samples/Qwen3TTS.BatchSmoke`（逐句批量端到端）。

`.parity_codes.py` 等离线校验脚本属于开发工具，**不随仓库分发**
（依赖 `torch` 与 `safetensors` 的 Python 环境）。清单：
`.ref_talker.py`（FP32 参考实现）、`.spk_cmp.py` / `.spk_seg_cmp.py`（speaker encoder 逐层对拍）、
`.conv_probe.py`（Conv1d 单层对拍）、`.bench_py.py` / `.bench_native.py`（两侧基准）、
`.spk_sim.py`（x-vector 余弦）。

---

## 跨平台验证

同一份源码、两个平台，C ABI 冒烟测试均为**失败 0 项**：

| 检查项 | Windows（MSVC 14.51 + CUDA 13.3） | Linux（WSL2 Debian 12 / gcc 12.2 + CUDA 13.0） |
|---|---|---|
| `qtts_smoke` | 6 项 PASS | 6 项 PASS |
| 输出 WAV 字节数 | 222764 / 115244 / 88364 / 122924 | 完全相同 |
| NuGet 包消费者冒烟 | 4 例 PASS | 4 例 PASS |
| 原生库构建告警 | 0（C4819 已消除） | 0 |

WAV **逐字节相同**，证明跨平台输出是确定性的，不只是听起来接近。
WSL 里 .NET 在 `/opt/dotnet`，apphost 找不到运行时时用 `DOTNET_ROOT=/opt/dotnet dotnet <dll>`。

---

## 已知边界

- **Base 模型只用于音色复制。** 用 Base + 无 speaker 做纯文本 TTS，prompt 缺 codec 语义提示，
  实测会出现长时间前导静音——这是上游设计。纯文本请用 CustomVoice 或 VoiceDesign。
- **streaming 已实现**，见[功能对照](#功能对照)。ICL 模式请传短且少标点的 `ref_text`——
  长文本带全角标点可能让 greedy 解码跑到帧数上限（属文本前端问题）。
  跑满 `max_new_tokens` 而没有 EOS 时，引擎会在 stderr 告警，并把
  `truncated=true` / `frames=N` 放进返回结果（C ABI `qtts_last_stats()`），
  WebUI 会直接标红提示——这类音频通常就是"停不下来的乱码"，不要当正常结果用。
- **跨进程/跨引擎重建不做逐字节复现。** 同一 handle 内同 seed 同参考音频逐字节一致；
  但重建 handle 后 cuBLAS 求和顺序随显存布局变化，1 ulp 差异会让采样分叉，
  属数值非确定性（`qtts_repeat_test` 有对应断言与 INFO 输出）。
- **路径一律 UTF-8。** 引擎内部所有文件读写都走 `qtts_path_*`：Windows 下把 UTF-8
  转 UTF-16 后调用 `_wfopen` / `_wmkdir`，不再用按 ANSI 代码页解释的 `fopen`。
  旧实现下，中文角色名的路径会被 GBK 配对解码、甚至把路径分隔符一起吞掉，
  表现为"保存成功但复用报 `rc=2 EIO`"（`qtts_path_test` 是该缺陷的护栏）。
- **仅 CUDA**，无 CPU 后端（`qtts_gpu_stub.c` 只保证 C ABI 链路可编译，不产生音频）。
- **首次调用慢，稳态快。** 换新 DLL 后第一个进程里 `qtts_create` 观测到 48.9 s / 57.3 s，
  同一进程内再调 1.66 s、跨进程再启也回到 1.5~1.7 s。判断是 3.4 GB 权重的冷读盘
  叠加首次 CUDA 上下文建立，未进一步量化冷热两部分各自的占比；稳态性能不受影响。
- **WSL `/mnt/d`（9p）冷读** 3.4 GB 权重时首次 `qtts_create` 约 31 s，是文件系统代价，与引擎无关。

---

## 参考

- `Faster-Qwen3-tts`：功能与性能对照基准
- `D:/AI/convert/QwenZImage.NET`：纯 C + CUDA + .NET 的架构范式来源
