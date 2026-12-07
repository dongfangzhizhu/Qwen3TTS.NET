# Qwen3TTS.NET

**English** · [中文](README.zh-CN.md)

A **pure native** implementation of Qwen3-TTS. The inference path is entirely C and CUDA:
no embedded Python and no libtorch at runtime. .NET is only a P/Invoke wrapper plus a WebUI;
the core is a standalone shared library (`Qwen3TTSNative.dll` / `libQwen3TTSNative.so`).

Feature coverage is aligned with `Faster-Qwen3-tts` (the reference implementation below),
and steady-state synthesis is measurably faster. Every number in this document was measured
on the same machine with the same text — none are estimates.

---

## Contents

- [Highlights](#highlights)
- [Requirements](#requirements)
- [Performance](#performance)
- [Feature parity](#feature-parity)
- [Architecture](#architecture)
- [Build](#build)
- [Install and use](#install-and-use)
- [C ABI](#c-abi)
- [Environment variables](#environment-variables)
- [Correctness checks](#correctness-checks)
- [Cross-platform validation](#cross-platform-validation)
- [Known limitations](#known-limitations)
- [References](#references)

---

## Highlights

- No Python, no libtorch: weights are memory-mapped straight from `safetensors` and all
  kernels are hand-written CUDA (RMSNorm, RoPE, GQA, SwiGLU, GEMV, sampling).
- Native shared library with a 7-symbol C ABI; Windows and Linux ship in **one** NuGet package.
- BF16 weights resident in VRAM, FP32 compute; the predictor segment is frozen into a CUDA graph.
- CLI-equivalent coverage of `custom`, `design` and `clone` (x-vector path), plus a resident WebUI.
- Verified token-for-token against the PyTorch reference implementation.

---

## Requirements

| Component | Requirement |
|---|---|
| GPU | NVIDIA, compute capability 8.0+ (Ampere / Ada / Hopper); CUDA 13.x runtime |
| Windows build | MSVC x64 toolchain, Windows SDK, **CMake >= 4.5** and CUDA Toolkit 13.3 |
| Linux build | GCC 12+, CMake 3.25+, CUDA Toolkit 13.x |
| .NET | .NET 10 SDK / runtime |
| Models | `Qwen3-TTS-12Hz-*` directories; weights are **not** distributed with the package |

> CMake 3.31 cannot detect CUDA 13.3 (`CMakeCUDACompilerId.cu failed`); this was reproduced
> locally with 3.31.10. The Windows CI therefore installs CMake 4.5 explicitly.
> GitHub's `windows-latest` image (Windows 2025 / VS 18) makes `cudafe++` crash with
> `0xC0000005`; the release workflow uses `windows-2022` instead.

---

## Performance

Model `Qwen3-TTS-12Hz-1.7B-CustomVoice`, speaker `serena`, greedy decoding, identical text
(128 frames = 10.24 s of audio). GPU: RTX 4090 24 GB, Windows + CUDA 13.3.

| Implementation | Steady-state wall | Audio | **RTF** | VRAM | Notes |
|---|---|---|---|---|---|
| Faster-Qwen3-tts (torch bf16 + SDPA + CUDA graph) | 2.780 s | 10.59 s | 0.263 | 4.45 GiB | 90.5 s load + 29.2 s warm-up |
| native, FP32 weights (before optimisation) | 4.203 s | 10.24 s | 0.410 | 7.9 GiB | 27.99 ms/frame |
| **native, BF16 resident + predictor CUDA graph + GEMV tuning** | **2.269 s** | 10.24 s | **0.222** | 5090 MiB | 10.5 ms/frame |
| native, CMake multi-arch fat build | 2.305 s | 10.24 s | 0.225 | 5090 MiB | same source |

About **18% faster** than the reference (2.269 s vs 2.780 s) with ~14% less VRAM.
Cold start differs more: native load is ~1.5 s. The reference's 90.5 s includes importing
torch, so the two figures are not fully comparable.

Phase breakdown (`QTTS_PROFILE_TIME=1`):

```
frames=128  frame_loop=1.345s (10.5 ms/frame)  vocoder=0.542s
```

Voice cloning (8.32 s reference -> 6.24 s output):

```
create 1.66s   synthesize wall=1.629s   dur=6.240s   RTF=0.261
```

### What the profiling showed

1. **Per-frame decode is not weight-bandwidth bound.** Halving weight traffic by moving from
   FP32 to BF16 only took 27.99 -> 24.96 ms/frame. The real cost is **kernel submission
   count**: one frame runs the predictor's 16 groups x 5 layers, roughly 1,400 launches.
   Freezing that segment into a CUDA graph collapsed it to one launch: 24.96 -> 18.0 ms/frame.
2. **GEMV occupancy is not the bottleneck.** Changing "one warp per row" to "one block per
   row with 8-way K splitting" gained only 2% (18.0 -> 17.8 ms), but was kept for tidier
   reduction order.

---

## Feature parity

Judged against the reference CLI (`build_parser()` in `faster_qwen3_tts/cli.py`).

| Capability | Reference CLI | native | Notes |
|---|---|---|---|
| Preset speaker synthesis | `custom --speaker` | Yes | CustomVoice weights |
| Instruction-controlled voice | `custom --instruct` | Yes | instruct text uses the model tokenizer |
| Voice design | `design --instruct` | Yes | VoiceDesign weights |
| Reference-audio cloning | `clone --ref-audio` | Yes | ECAPA-TDNN -> 2048-dim x-vector (default) or ICL ref_code |
| Reference transcript | `clone --ref-text` | Yes | required by `icl_mode=true`; ignored in x-vector mode |
| ICL mode (semantic tokens) | `clone` default | Yes | `icl_mode=true`: native Mimi encoder -> ref_code prompt + vocoder ref-segment trim |
| Streaming | `--streaming --chunk-size` | Yes | incremental PCM callback; CLI `--streaming`, HTTP `POST /api/tts/stream`; golden parity maxdiff 4.2e-4 |
| Incremental text input | `--no-non-streaming-mode` | **No** | full prefill only |
| Resident server | `serve` (stdin protocol) | Yes | CLI `serve` (JSON lines) plus the HTTP WebUI |
| Speaker list | `--list-speakers` | Yes | `/api/catalog` -> `speakers`, CLI `list` |
| Greedy decoding | `--greedy` | Yes | `temperature <= 0` |
| Sampling controls | `--temperature --top-k --repetition-penalty` | Yes | plus `top_p`, `seed`, `min_new_tokens`, `subtalker_*` |
| Frame limit | `--max-new-tokens` (2048) | Yes | |
| Multilingual | `--language` | Yes | table from `codec_language_id` in `config.json` |
| Device selection | `--device cuda/cpu` | **No** | CUDA only |
| Weight dtype | `--dtype bf16/fp16/fp32` | Yes | `dtype` at create time or `QWEN3TTS_DTYPE`; compute stays FP32 |
| WAV output | `--output` | Yes | 24 kHz / mono / 16-bit |
| Multiple voice-design candidates | Studio WebUI (1-5) | Yes | `/api/design/candidates`, audition before saving |
| Per-line batch synthesis | Studio WebUI | Yes | `/api/tts/batch`, `/api/reuse/speak/batch`, CLI |
| Character prompt persistence | Studio `characters.py` (`prompt.pt`) | Yes | native `.qprompt` (ref_code + x-vector); `characters/<name>/character.json`; CLI `character`/`speak`, Web `/api/characters/create` & `/api/reuse/speak` |

In short: **custom, design, clone (both x-vector and ICL), streaming and character persistence are complete.**

Streaming emits PCM chunks while codec frames are still being generated:
`--streaming [--chunk-size 8] [--context 25]` in the CLI, or `POST /api/tts/stream`
(chunked `audio/wav`, RIFF length `0xFFFFFFFF` for progressive playback). The
.NET facade exposes `SynthesizeStreamAsync` as an `IAsyncEnumerable<AudioChunk>`.
Chunked vocoder output was verified element-wise against the Python reference
(7 chunks / 94,080 samples, maxdiff 4.2e-4); native incremental emission is
bit-exact against the verified chunk decoder.

Characters persist the ICL prompt as a native little-endian `.qprompt` (ref_code +
x-vector), the equivalent of upstream `prompt.pt`. `characters/<name>/` holds
`character.json`, `reference.wav` and `prompt.qprompt`; synthesis loads the prompt
directly and skips the codec/speaker encoders. Native tests confirm that a frozen prompt and
direct reference-audio encoding produce bit-identical audio (0 differing bytes).

**Saving a designed voice freezes it.** `POST /api/characters` with `sampleUrl` + `sampleText`
copies the selected candidate to `reference.wav` and extracts `prompt.qprompt` (`refText` = the
sample text); saving under an existing name overwrites it. A metadata-only profile (no reference
audio) cannot be reused and the UI marks it "not frozen". Legacy flat
`characters/<name>.json` profiles remain readable but only carry metadata — reuse tells you to
re-freeze them.

**Deleting characters.** `DELETE /api/characters/{name}` recursively removes
`characters/<name>/` (character.json, reference.wav, prompt.qprompt) and also deletes a
same-named legacy flat json; a missing profile returns a readable error. The WebUI exposes it
on each card in the reuse panel and via "delete same-named character" in the design panel;
CLI: `qwen3tts character --name NAME --delete`.

**Path encoding.** Character names may contain Chinese characters and spaces. Every file open
in the engine goes through `qtts_path_*` (UTF-8 → UTF-16 + `_wfopen` on Windows) instead of
the ANSI-code-page `fopen`, which used to GBK-pair-decode Chinese paths and even swallow the
separator — showing up as "save succeeds, reuse fails with `rc=2 EIO`".

---

## Architecture

```
engine/                     pure C + CUDA inference engine (no .NET dependency)
  src/qtts.h                internal API: config / tensor / model / request
  src/qtts_safetensors.c    mmap weight loader (Win32 CreateFileMapping / POSIX mmap)
  src/qtts_config.c         config.json parser (languages / speakers / vocoder settings)
  src/qtts_tokenizer.c      Qwen2 BPE tokenizer
  src/qtts_gpu.cu           device management, weight upload, BF16 validation
  src/qtts_model.c          talker (28 layers) + predictor (5 layers) weight loading
  src/qtts_kernels.cu       RMSNorm / RoPE / GQA / SwiGLU / masking / repetition / sampling
  src/qtts_decode.cu        prompt construction / prefill / per-frame decode + CUDA graph
  src/qtts_vocoder*.{c,cu}  12 Hz vocoder
  src/qtts_mel.c            128-band mel (host FFT)
  src/qtts_speaker.cu       ECAPA-TDNN speaker encoder (Res2Net + SE + ASP)
  src/qtts_audio_io.c       WAV input (PCM 8/16/24/32 + float32/64), 16-tap sinc resampler
  src/qtts_pipeline.c       end-to-end orchestration
  reference/                upstream sources for specification only (not compiled)
native/                     C ABI shared library + CMakeLists
src/Qwen3TTS.Native         P/Invoke, library resolution, handle lifetime
src/Qwen3TTS.Core           model catalog / requests / audio parsing / character profiles
src/Qwen3TTS.Web            Minimal API + WebUI
tests/Qwen3TTS.Tests        NUnit tests (WAV parsing / config serialisation)
samples/Qwen3TTS.SmokeTest  standalone consumer of the published NuGet package
scripts/                    native build scripts for both platforms
```

Key design decisions:

- **Weights stay BF16, compute stays FP32.** Safetensors already stores BF16; bf16->f32 is
  an exact widening, so numerics match upstream while VRAM and bandwidth are halved.
- **Tokens stay on the device.** Predictor codes are never synchronised per group; a frame
  synchronises once at the end.
- **The predictor is a CUDA graph.** Positions and addresses are fixed; the sampling seed is
  a device-side counter advanced with `atomicAdd` so every replay draws a new sequence.
- **One prompt slot carries the speaker.** `speaker_id >= 0` indexes `codec_embedding`;
  when an x-vector is supplied, its 2048 floats overwrite that row.

---

## Build

### Native library

Windows (locates MSVC / Windows SDK / CUDA itself, no `vcvars` needed):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-native-windows.ps1
# -> artifacts/native/Windows-AMD64/Qwen3TTSNative.dll
```

Linux:

```bash
bash scripts/build-native-linux.sh
# -> artifacts/native/Linux-x86_64/libQwen3TTSNative.so
```

Options: `-Config Release|RelWithDebInfo|Debug`, `-Arch "89-real;90-virtual"`,
`-Stub` (no CUDA; verifies only the C ABI path). Default CUDA architectures are
`80-real;86-real;89-real;90-virtual` — four SASS images plus PTX for Ampere/Ada/Hopper
and forward compatibility.

Both builds also produce the C ABI smoke test `qtts_smoke` (disable with
`-DQTTS_BUILD_TESTS=OFF`):

```bash
qtts_smoke <model_root> <out_dir> [ref_wav]
```

It runs custom_voice, custom+instruct, voice_design, clone (when a reference WAV is given)
and two error paths, checking sample rate and duration. It returns 0 only if all pass.

### .NET

```bash
dotnet build Qwen3TTS.NET.sln -c Release
dotnet test  tests/Qwen3TTS.Tests/Qwen3TTS.Tests.csproj
```

---

## Install and use

### NuGet

```bash
dotnet add package Qwen3TTS
```

Package layout: managed assemblies in `lib/net10.0`, native libraries in
`runtimes/{win-x64,linux-x64}/native`, located by `NativeHost`. No package-level
dependencies (verified in CI). Model weights are not bundled.

```csharp
using Qwen3TTS.Core;

var client = new Qwen3TtsClient(new HostConfig
{
    ModelRoot = @"D:\models",   // contains Qwen3-TTS-12Hz-1.7B-CustomVoice etc.
    ModelKey  = "custom_voice",
});

AudioInfo info = await client.SynthesizeAsync(new SynthesisRequest
{
    Text = "你好，这是原生推理引擎。",
    Speaker = "serena",
});

// The engine generates OutputRoot/audio/<timestamp>_<guid>.wav; read it from the result.
Console.WriteLine($"{info.Path}  {info.DurationS:F2}s  sr={info.SampleRate}  peak={info.Peak:F3}");
```

`SynthesisRequest` fields: `Text`, `Language`, `Speaker`, `Instruct`, `RefAudio`, `RefText`,
`IclMode` (false = x-vector clone; true = ICL ref_code, requires `RefAudio` + `RefText`),
`Temperature` (0.9), `TopK` (50), `TopP` (1.0), `RepetitionPenalty` (1.05),
`MaxNewTokens` (2048), `MinNewTokens` (2), `Seed` (2026),
`SubtalkerDoSample/TopK/TopP/Temperature` (null = inherit talker). `Temperature = 0` means greedy.
The output path cannot be set; use `AudioInfo.Path`.

### Verify the package (`samples/Qwen3TTS.SmokeTest`)

A standalone console app with **only a `PackageReference`** — no `ProjectReference` — so it
loads exactly what NuGet serves:

```bash
dotnet build samples/Qwen3TTS.SmokeTest -c Release
dotnet run --project samples/Qwen3TTS.SmokeTest -c Release -- \
    --models /path/to/models \
    --out    /tmp/qtts-smoke \
    --ref    /path/to/ref.wav        # optional; skips clone if omitted
```

It runs `doctor` + `catalog`, then four synthesis cases (custom_voice, custom+instruct,
voice_design, clone), checking `SampleRate == 24000`, `DurationS > 0.3`,
`SizeBytes >= 1000`, `Peak in (0,1]` and file existence, then prints a wall/duration/RTF
summary. Exit code 0 means every case passed.

To test an unpublished local build:

```bash
dotnet pack src/Qwen3TTS.Core -c Release -o nupkg
dotnet build samples/Qwen3TTS.SmokeTest -c Release -p:RestoreSources=<repo>/nupkg
```

> The release workflow's `Verify package contents` step rejects any package-level
> dependency. `Qwen3TTS.Native` is `IsPackable=false`, so the `ProjectReference` in
> `Qwen3TTS.Core.csproj` must keep `PrivateAssets="all"`, or consumers fail with NU1101.

### WebUI

```bash
export QWEN3TTS_MODEL_ROOT=/path/to/models
export QWEN3TTS_MODEL_KEY=custom_voice
dotnet run --project src/Qwen3TTS.Web --urls http://localhost:7860
```

Endpoints: `/api/{tts,design,clone,upload,reuse/speak,characters,catalog,health,doctor}`.

---

## C ABI

Header: `native/include/qtts_native.h`. Only 7 symbols are exported
(`CMAKE_C_VISIBILITY_PRESET hidden`).

```c
#include "qtts_native.h"

QttsHandle* h = qtts_create("{\"model_root\":\"D:/models\",\"model_key\":\"custom_voice\"}");
if (!h) { fprintf(stderr, "%s\n", qtts_last_error()); return 1; }

const char* req = "{\"text\":\"你好\",\"language\":\"Chinese\",\"speaker\":\"serena\"}";
int rc = qtts_synthesize(h, req, "out.wav");
if (rc != 0) fprintf(stderr, "%s\n", qtts_last_error());

qtts_destroy(h);
```

Request JSON fields: `text`, `language`, `speaker`, `instruct`, `ref_audio`, `ref_text`,
`icl_mode`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `max_new_tokens`,
`min_new_tokens`, `seed`, `subtalker_dosample`, `subtalker_top_k`, `subtalker_top_p`,
`subtalker_temperature`.
Windows paths passed in JSON must be escaped (`\\`) — `qtts_smoke` does this for you.
Parent directories of the output WAV are created automatically.

---

## Environment variables

| Variable | Scope | Meaning |
|---|---|---|
| `QWEN3TTS_MODEL_ROOT` | .NET | root containing `Qwen3-TTS-12Hz-*` directories |
| `QWEN3TTS_MODEL_KEY` | .NET | `custom_voice` / `voice_design` / `base` / `custom_voice_small` / `base_small` |
| `QWEN3TTS_DEVICE` | .NET | CUDA device index, default 0 |
| `QWEN3TTS_DTYPE` | .NET | weight residency `bf16` (default) / `fp16` / `fp32` |
| `QWEN3TTS_OUTPUT` | .NET | output directory for audio and character profiles |
| `QWEN3TTS_CUDA_BIN` | .NET | CUDA runtime DLL directory (auto-detected by default; preloads cublas on Windows) |
| `QWEN3TTS_NATIVE_LIB` | .NET | explicit native library path |
| `QTTS_WEIGHT_DTYPE` | engine | `bf16` / `fp16` / `fp32` residency when no explicit config is given |
| `QTTS_WEIGHT_F32` | engine, compat | `=1` is equivalent to `QTTS_WEIGHT_DTYPE=fp32` |
| `QTTS_PROFILE_TIME` | engine, debug | `=1` prints frame-loop and vocoder timings |
| `QTTS_DUMP_CODES` | engine, debug | path to dump the generated codec token sequence |
| `QTTS_DUMP_LOGITS` / `QTTS_DUMP_PAST` | engine, debug | dump post-prefill logits / hidden states |

---

## Correctness checks

Token-level comparison, not listening tests:

```bash
python .parity_codes.py "文本" Chinese serena custom_voice     # native vs torch reference
```

- greedy: **40 frames x 16 code groups match exactly** (`EXACT_MATCH=True`).
- Layer-wise tensors: prompt correlation 1.000000 (maxdiff 1.2e-07), past hidden
  1.000000 (2.0e-05), logits 1.000000 (2.3e-05).
- Voice cloning: x-vector cosine **0.9896** against the reference audio (unrelated female
  0.9294, unrelated male 0.9666); 44.1 kHz input through the resampler gives **0.9914**.
- `dotnet test`: 32/32 passed.
- Feature tests added: `qtts_subtalker_test` (independent predictor sampling),
  `qtts_min_tokens_test` (no early EOS), `qtts_dtype_test` (three residency dtypes),
  `qtts_codec_test` (Mimi encoder layer-wise + codes parity),
  `qtts_icl_prompt_test` + `scripts/verify_icl_prompt.py` (ICL prompt element-wise, maxdiff
  5.96e-08), `qtts_prompt_test` (.qprompt round-trip + voice parity),
  `qtts_repeat_test` (in-handle bit-exactness, frame/EOS stats vs audio length, truncation
  signal), `qtts_path_test` (non-ASCII/space paths: .qprompt and WAV round-trip + actionable
  error strings), `scripts/smoke_icl.py` (end-to-end ICL), `samples/Qwen3TTS.BatchSmoke`
  (end-to-end per-line batch).

The offline parity scripts are development tools and are not distributed in the repository
(they need a Python environment with `torch` and `safetensors`): `.ref_talker.py`,
`.spk_cmp.py` / `.spk_seg_cmp.py`, `.conv_probe.py`, `.bench_py.py` / `.bench_native.py`,
`.spk_sim.py`.

---

## Cross-platform validation

Same source, two runners, both C ABI smoke tests at **0 failures**:

| Check | Windows (MSVC 14.51 + CUDA 13.3) | Linux (WSL2 Debian 12, gcc 12.2 + CUDA 13.0) |
|---|---|---|
| `qtts_smoke` | 6 checks PASS | 6 checks PASS |
| Output WAV sizes | 222764 / 115244 / 88364 / 122924 bytes | identical |
| Package consumer smoke | 4 cases PASS | 4 cases PASS |
| Native build warnings | 0 (C4819 eliminated) | 0 |

The byte-identical WAVs demonstrate deterministic cross-platform output, not just similar
audio. In WSL, .NET lives in `/opt/dotnet`; use `DOTNET_ROOT=/opt/dotnet dotnet <dll>` when
the apphost cannot find the runtime.

---

## Known limitations

- **Base is for cloning only.** Base + no speaker produces long leading silence because the
  prompt has no codec semantic hint — this is upstream behaviour. Use CustomVoice or
  VoiceDesign for plain TTS.
- **Streaming is implemented** — see [Feature parity](#feature-parity). In ICL mode always pass
  a short, punctuation-light `ref_text` (long text with fullwidth punctuation can make greedy
  decoding run to the frame limit — a text-front-end issue). When generation hits
  `max_new_tokens` without an EOS, the engine warns on stderr and reports
  `truncated=true` / `frames=N` in the result (C ABI `qtts_last_stats()`); the WebUI flags it in
  red. Such audio is usually the "never-ending babble" case and must not be treated as valid.
- **No bit-exact replay across engine rebuilds.** Within one handle, same seed and same reference
  audio are bit-identical; after a handle rebuild cuBLAS summation order follows the memory
  layout, and a 1 ulp difference forks the sampler (numerical, not a defect).
  `qtts_repeat_test` asserts the in-handle case and prints the cross-handle case as INFO.
- **Paths are always UTF-8.** Every file open inside the engine goes through `qtts_path_*`:
  on Windows the UTF-8 path is converted to UTF-16 and opened with `_wfopen` / `_wmkdir`,
  never with the ANSI-code-page `fopen`. With the old implementation a Chinese character
  name got GBK-pair-decoded, swallowing the path separator, which surfaced as
  "save succeeds but reuse fails with `rc=2 EIO`" (`qtts_path_test` guards this).
- **CUDA only.** There is no CPU backend; `qtts_gpu_stub.c` only keeps the C ABI linkable.
- **Cold start is slow, steady state is fast.** With a newly replaced DLL, the first process
  took 48.9 s / 57.3 s for `qtts_create`; a second call in the same process took 1.66 s, and
  subsequent processes 1.5-1.7 s. Likely 3.4 GB weight cold-read plus first CUDA context
  creation; the two components were not separated experimentally.
- **WSL `/mnt/d` (9p) cold read** took ~31 s for the first `qtts_create` with 3.4 GB of
  weights; this is filesystem cost, not engine cost.

---

## References

- `Faster-Qwen3-tts` — functional and performance baseline.
- `D:/AI/convert/QwenZImage.NET` — architecture reference for C + CUDA + .NET packaging.
