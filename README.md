# Qwen3TTS.NET

Qwen3-TTS 的**纯 native（C + CUDA）实现**，.NET 负责封装与 WebUI。不嵌入 Python、不依赖 libtorch。

## 架构

```
engine/            纯 C + CUDA 推理引擎
  src/qtts.h       引擎内部 API
  src/qtts_safetensors.c   权重加载（mmap，跨平台）
  src/qtts_config.c        config.json 解析
  src/qtts_tokenizer.c     Qwen2 BPE 分词
  src/qtts_kernels.cu      RMSNorm / RoPE / GQA / 采样 CUDA kernels
  src/qtts_gpu.cu          设备管理与权重上传
  src/qtts_model.c         talker 28 层 + predictor 5 层权重加载
  src/qtts_pipeline.c      端到端编排 + WAV 写入
  reference/               qwen-tts 上游源码（规格参考，不参与编译）
native/            C ABI 动态库（Qwen3TTSNative.dll / .so）
src/               .NET P/Invoke + Core + WebUI
scripts/           Windows/Linux 构建脚本
```

## 状态（2026-12-06）

| 模块 | 状态 |
|---|---|
| C 层（safetensors/config/tokenizer/C ABI/WAV） | 已编译链接通过（GCC，196 KB DLL） |
| CUDA kernels（RMSNorm/RoPE/GQA/采样） | 源码完成，待 GPU 环境编译验证 |
| 模型权重加载（33 层 + 头） | 源码完成，待 GPU 环境验证 |
| 自回归 decode 循环 | 进行中 |
| 12Hz 声码器解码 | 进行中 |
| .NET 绑定 / WebUI | 骨架存在，需适配新 C ABI |

## 构建

当前会话沙箱禁止 `reg.exe`，nvcc 在 Windows 上无法运行。请在**真实终端**执行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-native-cuda.bat
```

Linux:

```bash
bash scripts/build-native-linux.sh
```

## 功能与性能目标

- 功能：四页签（音色设计 / 角色复用 / 复制音色 / 预置音色 TTS）
- 性能：对齐 Faster-Qwen3-tts 基准（稳态 5.58 s / 11 s 音频）
- 平台：Windows x64 + Linux x64

## 参考

- `D:/AI/convert/QwenZImage.NET`：纯 C + CUDA + .NET 的架构范式
- `docs/`：可行性分析与性能实测基线（从 Qwen3TTS 工作台迁移）
