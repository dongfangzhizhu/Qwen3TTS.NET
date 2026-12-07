# Qwen3TTS.NET 功能缺口与实现难度评估

日期：2026-12-07
对照基准：`Faster-Qwen3-tts`（CLI + WebUI）、`Qwen3TTS`（Studio WebUI / CLI / characters）、`qwen-tts` 上游模型接口。

## 难度口径

| 级别 | 含义（一名熟悉本代码库的开发者，含对拍验证） |
|---|---|
| 低 | ≤ 1 人日，改动集中在 1–2 个文件，无新算子 |
| 中 | 2–4 人日，跨 C ABI / .NET / WebUI 多层，或需新增中等规模算子 |
| 高 | 5–10 人日，需新增完整推理分支（新权重加载 + CUDA kernel + 逐层对拍） |
| 很高 | > 10 人日，或架构性重写，投入产出比低 |

## 实现状态（2026-12-07）

| # | 能力 | 状态 | commit |
|---|---|---|---|
| 1 | ICL 音色复制（语义 token 提示） | ✅ 已实现：native Mimi encoder + ref_code prompt + 声码器拼接裁剪，逐层/逐元素对拍通过 | `61ac6a4` `993d80d` `9b34fba` |
| 2 | 流式生成 | ✅ 已实现：分块声码器 + 增量 PCM 回调 + C ABI/.NET/Web/CLI 全链路，与 Python golden 逐元素对拍通过 | `001ebf1` `a2e0ca3` `0770979` `d9363f3` |
| 4 | dtype 选择 | ✅ 已实现 | `9ecac62` |
| 5 | subtalker 独立采样参数 | ✅ 已实现 | `14abda5` |
| 6 | `min_new_tokens` | ✅ 已实现 | `4a87c60` |
| 7 | 真批量推理 | ⏸ 仍按原计划未做（已用应用层逐句循环覆盖 #12） | — |
| 9 | 多候选音色设计 | ✅ 已实现 | `e54e244` |
| 11 | CLI / stdin serve | ✅ 已实现 | `c90b76b` |
| 12 | 按行批量输出 | ✅ 已实现 | `1b8d28a` |
| 17 | `max_new_tokens` 默认值 | ✅ 已实现 | `1072e35` |
| 10 | 角色 prompt 固化 | ✅ 已实现：.qprompt 二进制（ref_code + x-vector）+ 目录化角色档案，CLI/Web 固化与复用全链路，与直编音色逐样本一致 | `f8fe77e` `e8a1175` `beb5827` |

剩余优先项：#3 CPU 后端仍不建议投入。ICL、#2 streaming、#10 角色 prompt 持久化均已全部完成。

## 缺陷修复（2026-12-07 第二轮）

| 现象 | 根因 | 修复 |
|---|---|---|
| 音色设计保存成功，复用时报「角色不存在」 | ① 设计保存走 `POST /api/characters` 只写 `character.json`，没有 `reference.wav`/`prompt.qprompt`；② `/api/reuse/speak` 用 `ListCharacters()`（含旧版扁平 `characters/<name>.json`）校验存在性，而 `SynthesizeWithCharacterAsync` 只认目录格式，旧档案必然落到「角色不存在」 | `POST /api/characters` 带样音时**强制固化**（复制样音为 `reference.wav` + `qtts_save_prompt` 生成 `prompt.qprompt`，`refText` 取试听文本），同名保存改为覆盖；新增 `TryResolveCharacter` 统一解析「目录优先、旧扁平兼容」；旧档案与只存元数据的角色返回可操作提示而非「角色不存在」；前端改用后端返回的实际角色名并标注「未固化，不可复用」 |
| 复刻音色偶发「乱的音频」，难以复现 | ① 生成没命中 EOS 时静默跑满 `max_new_tokens`（1024 帧 ≈ 82 s 的连续乱码）；② `speaker/codec encoder` 缓存在进程级静态变量里，`qtts_destroy` 不释放，重建 handle 后显存布局与首次不同；③ 模型切换先建新引擎再销毁旧引擎，峰值显存翻倍 | 新增 `qtts_last_stats()`（帧数 + `hit_eos`），`.NET AudioInfo.Truncated/Frames` 全链路透出，WebUI 对截断结果直接标红提示；`qtts_destroy` 调 `qtts_pipeline_release_caches()` 释放编码器缓存；`SwitchModelLocked` 改为先销毁再装载（失败回滚旧模型）；WAV 写入与 `ToPcm16` 对 NaN/Inf 静音，避免数值发散变成爆音；复刻页填了逐字稿即走 ICL（x-vector 单独复刻在 Base 上不稳） |

验证：`qtts_repeat_test`（同 handle 逐字节一致 + 帧数/EOS 与 WAV 长度自洽 + greedy 截断信号）、Web 端到端（设计 → 保存 `frozen_audio=true` → 复用 2.8 s / `frames=34` / 未截断 → 批量 2 句 → 旧档案给可操作提示 → 覆盖保存成功）、CLI `speak`/`character --rebuild`、单元测试 32/32。

## 缺陷修复（2026-12-07 第三轮）

| 现象 | 根因 | 修复 |
|---|---|---|
| 复用已保存角色仍报 `角色合成失败 (rc=2): generation failed: EIO`（中文角色名必现） | MSVC 的 `fopen` 按 **ANSI 代码页（中文环境 CP936/GBK）** 解释 `char*` 路径，而全链路（C ABI / .NET / JSON）传的都是 UTF-8。`characters/二十五岁女性/prompt.qprompt` 的 UTF-8 字节被两两配成 GBK 汉字，末字节还把 `\` 一起吃掉 → 文件被写到上一级目录（实测生成了 `characters/浜屽崄浜斿瞾濂虫€\xE2\x82\xACprompt.qprompt`）；读回时真路径不存在，`fopen` 返回 NULL → `QTTS_E_IO`。`reference.wav` 回退路径同理失败 | 新增 `engine/src/qtts_path.{h,c}`：统一 `qtts_path_fopen` / `qtts_path_mkdir` / `qtts_path_ensure_parent`，Windows 下 `MultiByteToWideChar(CP_UTF8)` → `_wfopen` / `_wmkdir`，POSIX 直接用原生 UTF-8；替换 `qtts_prompt.c`、`qtts_audio_io.c`、`qtts_pipeline.c`、`qtts_config.c`、`qtts_tokenizer.c`、`qtts_safetensors.c`（含 `CreateFileA` → `CreateFileW`）中所有 ANSI 调用 |
| 出错只知道 `EIO`，不知道哪个文件、为什么打不开 | native 层只把状态码拼进 `qtts_last_error`；细节（路径 + 系统错误码）只打到 stderr | 新增 `qtts_pipeline_last_error()`，`qtts_native.c` 改由 `set_generate_error()` 组装 `generation failed: EIO (<路径>: cannot open ... (errno=2, Win32 error 3))`；`.qprompt` 写入增加 `fflush` + 短写/`ferror` 检查；.NET 在 `SavePrompt` 返回 0 后二次校验目标文件存在，防止"假成功" |
| 保存的角色无法删除 / 删除无反馈 | `DeleteCharacter` 目录分支删除后不再处理同名旧扁平 json；`DELETE /api/characters/{name}` 返回 `deleted=false` 而不报错；前端 `api()` 抛异常未捕获 | `DeleteCharacter` 同时清理目录与旧扁平 json、空名抛 `ArgumentException`；Web 端角色不存在时抛 `FileNotFoundException`；前端两处删除入口加 try/catch + 状态提示，新增①音色设计「删除同名角色」按钮；CLI 新增 `character --delete` |

验证：`qtts_path_test` 13/13（中文+空格+全角括号路径下 `.qprompt` / WAV 落盘与读回、错误串含路径）、`qtts_prompt_test` bit-exact 零差异、`qtts_repeat_test` 同 handle 三次哈希一致、Web 端到端（中文角色名 `二十五岁女性`：设计 37.4 s → 保存 `has_prompt=true` 且文件正确落在角色目录 → 复用 **2.31 s** `frames=66` 未截断 → 删除 `deleted=true` 目录消失 → 重复删除返回「角色不存在」）、CLI（中文角色名 + 中文输出目录：固化 → `speak` 6.64 s `frames=82` → `--delete` → 再删报错）、仅剩 `reference.wav` 时回退 ICL 正常出声、损坏 prompt 时错误串含完整路径与原因、`dotnet test` 32/32。


## 构建可移植性修复（2026-12-07 第四轮）

| 现象 | 根因 | 修复 |
|---|---|---|
| `release` 流水线的 `native (ubuntu-latest)` 连续 3 次失败，annotation 只有一句 `Process completed with exit code 2`，`publish` 被跳过，0.2.0 发不出去 | ① `qtts_pipeline.c` 里 `qtts_bpe_encode` 的 `extern` 只写在 `if (prompt_file)` 块内，ICL 分支（第 729 行）落到了声明作用域外 → 隐式声明；**GCC 14 起 `-Wimplicit-function-declaration` 默认是 error**，而 MSVC 与 WSL 的 GCC 12 只是 warning，所以本地一直是绿的。② `ubuntu-latest` 已换成 **Ubuntu 26.04 / GCC 15**。③ 上一轮加的"失败时把日志打进 annotation"根本没执行到：GitHub 的 bash 默认 `-e -o pipefail`，构建一失败就中止，诊断代码永远走不到 | 新增 `engine/src/qtts_tokenizer.h` 集中声明，删掉 3 处块作用域 `extern`；`native/CMakeLists.txt` 对 C 源显式加 `-Werror=implicit-function-declaration/-implicit-int/-int-conversion/-incompatible-pointer-types`（用 `$<COMPILE_LANGUAGE:C>` 生成表达式，避免污染 nvcc）；CI 的 Linux 构建步骤改 `set +e` 自行判 rc，失败时打两条单行 annotation（错误行 + 日志尾部，规避每级 10 条上限）；新增 `Ensure CMake >= 4.5 (Linux)` 兜底（镜像若回退，CUDA 13.3 会和 Windows 的 3.31 一样识别失败） |

验证：`scripts/check-strict-c.sh`（按 GCC 14+ 严格度检查 25 个 C 源，语法级、不需 GPU）全绿；WSL 全量重建 0 error，`libQwen3TTSNative.so` 仍为 1,367,376 字节；`qtts_path_test` 13/13 PASS（顺带把 `qtts_path_mkdir(dir) == 0 || 1` 这个恒真断言改成"建目录后真的能打开一个探针文件"）。


## 清单

| # | 缺失能力 | 上游依据 | 当前状态 | 难度 | 关键工作与风险 |
|---|---|---|---|---|---|
| 1 | ICL 音色复制（语义 token 提示） | `clone` 默认模式；`create_voice_clone_prompt(x_vector_only_mode=False)` | ✅ 已实现（见实现状态表） | **高** | 已实现：native Mimi encoder（conv + ResNet + transformer + split-RVQ）逐层对拍 maxdiff < 1e-3、codes 完全一致；ICL prompt 逐元素对拍 maxdiff 5.96e-08；声码器 ref_code 前置解码并按 `ref_len/total_len` 裁剪；C ABI/Core/Web/CLI 全链路暴露 `icl_mode`。 |
| 2 | 流式生成（`--streaming --chunk-size`） | `faster_qwen3_tts/streaming.py`，按 chunk yield codec | ✅ 已实现（见实现状态表） | **高** | 已实现：host 编排滑动窗口分块声码器（对齐上游混合策略，无需新 CUDA 算子），生成循环逐块回调 PCM；C ABI `qtts_synthesize_stream` + .NET `IAsyncEnumerable<AudioChunk>` + CLI `--streaming` + HTTP `POST /api/tts/stream` 全链路贯通。分块输出与 Python golden 逐元素对拍 maxdiff 4.2e-4（tol 2e-3），native 增量路径与分块解码器逐样本完全一致。 |
| 3 | CPU 后端（`--device cpu`） | CLI `--device cuda/cpu` | 仅 CUDA；`qtts_gpu_stub.c` 不产音频 | **很高** | 全部算子为手写 CUDA + cuBLAS + CUDA graph，CPU 路径需重写 talker / predictor / vocoder / speaker encoder，且 1.7B 模型 CPU 推理性能不可接受。建议不做。 |
| 4 | dtype 选择（bf16 / fp16 / fp32） | CLI `--dtype` | BF16 驻留 + FP32 计算；`QTTS_WEIGHT_F32=1` 可退回 FP32 | **低** | 在 `qtts_gpu_upload` 增加 fp16 转换分支并透传配置项即可；上游对拍仍以 bf16/fp32 为主。 |
| 5 | subtalker 独立采样参数 | `subtalker_dosample/top_k/top_p/temperature` | talker 与 predictor 共用同一组采样参数 | **低** | 请求结构体 + `qtts_decode_set_sampling` + `qtts_gpu_sample_dev` 调用点（predictor 段）各加 4 个字段；.NET DTO / WebUI 同步暴露。 |
| 6 | `min_new_tokens` | `generate.py` / `streaming.py` 默认 2 | 未暴露；首帧即允许 EOS | **低** | 在采样前按已生成帧数屏蔽 EOS；注意 CUDA graph 内种子状态与屏蔽掩码的同步。 |
| 7 | 批量合成（多文本 / 多说话人） | `generate_voice_*` 接受 `List[str]` | 单条请求、引擎串行 | **中–高** | 真批量需 padding mask、batch KV cache、CUDA graph 按 batch 重捕获；仅在 .NET 层循环调用是「低」成本但不节省推理时间。建议先做应用层循环。 |
| 8 | 逐步喂文本（模拟 streaming 文本输入） | `--no-non-streaming-mode` | 固定整段 prefill，逐帧补 `tts_pad` | **中** | 上游文档明确这只是模拟流式文本输入，并非真流式；需在 `trailing_text_hiddens` 上按步替换 pad，收益有限。 |
| 9 | 多候选音色设计 + 试听挑选 | Studio WebUI `①音色设计` 候选数 1–5 | 每次只生成 1 条 | **低–中** | VoiceDesign 推理已通；只需不同 seed / temperature / top_p 循环生成、落盘候选、前端选择。 |
| 10 | 角色 prompt 固化与复用（Voice Design then Clone） | Studio `characters.py`：`prompt.pt` + `reference.wav` + 候选目录 | ✅ 已实现（见实现状态表） | **中（依赖 #1 则为高）** | 已实现：native `.qprompt` 格式（ref_code + x-vector，小端二进制，对应上游 `prompt.pt`），`qtts_save_prompt` 从参考音频提取；角色目录 `characters/<name>/{character.json,reference.wav,prompt.qprompt}`；合成时 `prompt_file` 跳过 codec/speaker encoder；CLI `character`/`speak`，Web `/api/characters/create`、`{name}/rebuild`、`/api/reuse/speak` 走固化 prompt；native 测试验证固化与直编音色 bit-exact（841004 字节零差异）。旧扁平 `characters/<name>.json` 仍可读。 |
| 11 | CLI 工具 | Studio `cli.py`、参考 `serve`（stdin 协议） | 仅 WebUI + NuGet smoke sample | **低** | 新建一个 `dotnet` 控制台项目复用 `Qwen3TtsClient`，实现 `list/design/clone/tts/serve`；serve 用 stdin JSON 行协议。 |
| 12 | 长文本按行批量输出 | Studio WebUI「每行一句」 | WebUI 单次单条文本 | **低** | 在 WebUI/API 层按行拆分并逐句调用，返回多个音频 URL；无需改 native。 |
| 13 | 非 WAV 参考音频输入（MP3/FLAC/m4a） | 上游通过 torchaudio/ffmpeg 解码 | `qtts_wav_read` 仅支持 WAV（PCM 8/16/24/32 + float32/64） | **中** | native 侧引入 libav 会破坏「无第三方运行依赖」的设计；建议在 .NET 上传阶段转码为 WAV 再交给引擎，需处理转码组件分发。 |
| 14 | 进度反馈 / 取消 / 任务队列 | 上游 CLI 流式输出耗时信息 | 同步请求，仅 `QTTS_PROFILE_TIME` 写 stderr | **低–中** | 增加 job id + 进度轮询端点；引擎是单实例串行，取消需协作式检查点（在帧循环里检查标志）。 |
| 15 | 多模型常驻 / 显存保护 | Studio 限制最多驻留 2 个 1.7B 模型 | 一个进程一个模型，切换需重载 3.4 GB | **中–高** | 需要多 handle LRU、显存预算与并发互斥；当前冷启动 1.5–1.7 s（热盘）尚可接受，优先级低。 |
| 16 | native 单元测试与 CI GPU 对拍 | 上游有 benchmark / parity 脚本 | 仅 3 个 NUnit 测试（WAV 解析、配置序列化） | **中** | 把 golden codes/logits 对拍脚本固化为可在有 GPU 的机器上运行的测试；CI 当前无 GPU runner，只能做无 GPU 的 C ABI 冒烟。 |
| 17 | `max_new_tokens` 默认值一致性 | CLI / native 默认 2048 | .NET `SynthesisArgs` 默认 1024 | **低** | 一处常量修改 + 测试断言。 |
| 18 | `language=Auto` 语义一致性 | CLI 默认 `Auto` | native 查表失败后走 nothink 提示，与上游等价 | **低** | 已等价，仅需补一条对拍测试确认；不算真正缺口。 |

## 建议顺序（性价比优先）

1. **第一批（低风险、立即可做）**：#17、#5、#6、#4、#9、#12、#11 —— 全部不触碰推理内核，改动集中且可快速验证。
2. **第二批（产品体验）**：#10 已实现；#14、#13 仍待推进 —— 需要 WebUI / API / 分发层面的设计。
3. **第三批（核心能力，投入大）**：#1 ICL 与 #2 streaming 均已完成；streaming 按 golden 导出 → 分块声码器 → C ABI 回调 → .NET/Web/CLI 四步提交，每步均有对拍或测试。
4. **不建议投入**：#3 CPU 后端；#15 多模型常驻在当前冷启动已可接受的情况下收益有限。
5. **工程补强**：#16 可与第一批并行，先把已有 golden 数据固化为回归测试。

## 备注

- 上述「人日」是相对工作量估计，用于排序，不是交付承诺；实际耗时取决于对拍严格程度。
- #1 所需权重已在本机存在：`models/Qwen3-TTS-12Hz-1.7B-Base/speech_tokenizer/model.safetensors`（682 MB），无需额外下载。
- #2 的关键验证点是分块声码器与整段声码器输出的边界一致性；若无法对齐，只能退化为「逐块 yield codec、整段结束后一次性播放」，产品价值会明显下降。
