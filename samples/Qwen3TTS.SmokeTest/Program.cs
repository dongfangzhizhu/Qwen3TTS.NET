// NuGet 包消费示例 / 验收测试。
//
// 只依赖 nuget 包 Qwen3TTS（PackageReference，不引 ProjectReference）——
// 用来证明发布的包里「托管层 + 原生库」自洽可用，并逐项校验功能正确性。
//
// 用法：
//   dotnet run --project samples/Qwen3TTS.SmokeTest -c Release -- \
//       --models D:\AI\Faster-Qwen3-tts\models \
//       --out    D:\AI\convert\TTS\.nupkg_smoke \
//       --ref    <可选：参考音频 wav；不给则用 custom_voice 现场合成一条>
//
// 覆盖：doctor / catalog / 预置音色 / instruct / 可复现性 / 截断信号 /
//       逐行批量 / 音色设计 / 多候选 / x-vector 克隆 / ICL 克隆 /
//       角色固化（中文名）/ 角色复用 / 流式合成 / 角色删除。
// 退出码 0 表示全部通过。

using System.Diagnostics;
using System.Security.Cryptography;
using Qwen3TTS.Core;

string modelRoot = NonEmpty(GetArg("--models"))
                   ?? NonEmpty(Environment.GetEnvironmentVariable("QWEN3TTS_MODEL_ROOT")) ?? "";
string outRoot = NonEmpty(GetArg("--out")) ?? Path.Combine(Path.GetTempPath(), "qtts-smoke");
string? refWav = NonEmpty(GetArg("--ref"))
                 ?? NonEmpty(Environment.GetEnvironmentVariable("Qwen3TTS_SMOKE_REF"));

if (string.IsNullOrWhiteSpace(modelRoot) || !Directory.Exists(modelRoot))
{
    Console.Error.WriteLine($"模型根目录无效: '{modelRoot}'（用 --models 或 QWEN3TTS_MODEL_ROOT 指定）");
    return 2;
}

Directory.CreateDirectory(outRoot);
int failures = 0;
int checks = 0;
var rows = new List<(string Case, double Wall, AudioInfo? Info)>();

Console.WriteLine("=== Qwen3TTS NuGet 包验收测试 ===");
Console.WriteLine($"包版本     : {typeof(Qwen3TtsClient).Assembly.GetName().Version}");
Console.WriteLine($"模型根目录 : {modelRoot}");
Console.WriteLine($"输出目录   : {outRoot}");
Console.WriteLine($"原生库     : {Qwen3TtsClient.Version}");
Console.WriteLine();

static string GetArg(string name)
{
    string[] argv = Environment.GetCommandLineArgs();
    for (int i = 0; i < argv.Length - 1; i++)
    {
        if (string.Equals(argv[i], name, StringComparison.OrdinalIgnoreCase))
        {
            return argv[i + 1];
        }
    }
    return "";
}

// 命令行/环境变量缺省时返回空串而不是 null，直接 ?? 不会生效，这里统一归一化。
static string? NonEmpty(string? value) => string.IsNullOrWhiteSpace(value) ? null : value;

void Check(string label, bool condition, string detail = "")
{
    ++checks;
    if (condition)
    {
        Console.WriteLine($"  [  OK  ] {label}{(detail.Length > 0 ? "  " + detail : "")}");
    }
    else
    {
        ++failures;
        Console.WriteLine($"  [ FAIL ] {label}{(detail.Length > 0 ? "  " + detail : "")}");
    }
}

void Verify(string label, AudioInfo info, double wall, double minDuration = 0.3)
{
    rows.Add((label, wall, info));
    var problems = new List<string>();
    if (info.SampleRate != 24000) problems.Add($"采样率 {info.SampleRate} != 24000");
    if (info.DurationS < minDuration) problems.Add($"时长 {info.DurationS:F2}s < {minDuration:F2}s");
    if (info.SizeBytes < 1000) problems.Add($"文件仅 {info.SizeBytes} 字节");
    if (info.Peak <= 0.0 || info.Peak > 1.0) problems.Add($"峰值 {info.Peak:F4} 越界");
    if (info.Frames <= 0) problems.Add($"帧数 {info.Frames} 未上报");
    if (!File.Exists(info.Path)) problems.Add("文件不存在");

    if (problems.Count > 0)
    {
        ++failures;
        ++checks;
        Console.WriteLine($"  [ FAIL ] {label}: {string.Join("; ", problems)}");
        return;
    }
    ++checks;
    Console.WriteLine($"  [  OK  ] {label,-22} wall={wall,6:F2}s dur={info.DurationS,6:F2}s "
                      + $"frames={info.Frames,3} peak={info.Peak:F3} truncated={info.Truncated} "
                      + $"RTF={wall / info.DurationS:F3}");
}

async Task<AudioInfo?> TryAsync(string label, Func<Task<AudioInfo>> run)
{
    var sw = Stopwatch.StartNew();
    try
    {
        AudioInfo info = await run();
        sw.Stop();
        Verify(label, info, sw.Elapsed.TotalSeconds);
        return info;
    }
    catch (Exception ex)
    {
        sw.Stop();
        ++failures;
        ++checks;
        rows.Add((label, sw.Elapsed.TotalSeconds, null));
        Console.WriteLine($"  [ FAIL ] {label}: {ex.GetType().Name}: {ex.Message}");
        return null;
    }
}

static string Sha(string path) => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path)))[..16];

// ============================================================ custom_voice
using var client = new Qwen3TtsClient(new HostConfig
{
    ModelRoot = modelRoot,
    ModelKey = "custom_voice",
    OutputRoot = outRoot,
    Device = 0,
});

Console.WriteLine("[1] 诊断与目录");
DoctorInfo doc = await client.DoctorAsync();
Check("doctor 取到 GPU 与显存", doc.VramBytes > 0,
      $"gpu={doc.Gpu} vram={doc.VramBytes / (1024.0 * 1024 * 1024):F1}GiB model={doc.ModelKey}");
Check("doctor 指向本机模型目录", Directory.Exists(doc.ModelDir), $"dir={doc.ModelDir}");

CatalogInfo cat = client.Catalog();
Check("catalog 列出模型", cat.Models.Count > 0, $"models={cat.Models.Count}");
Check("catalog 列出预置音色", cat.Speakers.Count > 0, $"speakers={cat.Speakers.Count}");
Check("catalog 声明 clone 能力", cat.Capabilities.GetValueOrDefault("clone"), $"clone={cat.Capabilities.GetValueOrDefault("clone")}");

string? speaker = cat.Speakers.FirstOrDefault(s =>
    string.Equals(s.Name, "serena", StringComparison.OrdinalIgnoreCase))?.Name
    ?? cat.Speakers.FirstOrDefault()?.Name;
Check("选定预置音色", speaker is not null, $"speaker={speaker ?? "(无)"}");
Console.WriteLine();

Console.WriteLine("[2] 预置音色合成与参数正确性");
AudioInfo? baseVoice = await TryAsync("custom_voice 预置音色", () => client.SynthesizeAsync(new SynthesisRequest
{
    Text = "这是通过 NuGet 包调用的原生引擎验收测试。",
    Language = "Chinese",
    Speaker = speaker,
    Temperature = 0f,
    MaxNewTokens = 600,
}));

await TryAsync("custom_voice + instruct", () => client.SynthesizeAsync(new SynthesisRequest
{
    Text = "这句话用略快一点的语速念出来。",
    Language = "Chinese",
    Speaker = speaker,
    Instruct = "语速稍快，语气平静",
    Temperature = 0f,
    MaxNewTokens = 600,
}));

// 同 seed / 同参数必须逐字节一致（同 handle 内可复现）。
var reproReq = new SynthesisRequest
{
    Text = "可复现性校验。",
    Language = "Chinese",
    Speaker = speaker,
    Temperature = 0.9f,
    Seed = 2026,
    MaxNewTokens = 400,
};
AudioInfo? repro1 = await TryAsync("seed=2026 第一次", () => client.SynthesizeAsync(reproReq));
AudioInfo? repro2 = await TryAsync("seed=2026 第二次", () => client.SynthesizeAsync(reproReq));
if (repro1 is not null && repro2 is not null)
{
    string h1 = Sha(repro1.Path);
    string h2 = Sha(repro2.Path);
    Check("同 seed 同参数逐字节可复现", h1 == h2, $"{h1} vs {h2}");
}

// 换 seed 后应当产生不同波形（采样真的受 seed 控制）。
AudioInfo? other = await TryAsync("seed=777", () => client.SynthesizeAsync(new SynthesisRequest
{
    Text = "可复现性校验。",
    Language = "Chinese",
    Speaker = speaker,
    Temperature = 0.9f,
    Seed = 777,
    MaxNewTokens = 400,
}));
if (repro1 is not null && other is not null)
{
    Check("不同 seed 产生不同波形", Sha(repro1.Path) != Sha(other.Path),
          $"{Sha(repro1.Path)} vs {Sha(other.Path)}");
}

// 截断信号：帧上限 8 时必须命中上限并上报 truncated=true / frames=8。
AudioInfo? trunc = await TryAsync("max_new_tokens=8（截断）", () => client.SynthesizeAsync(new SynthesisRequest
{
    Text = "这句一定跑不满。",
    Language = "Chinese",
    Speaker = speaker,
    Temperature = 0f,
    MaxNewTokens = 8,
}));
if (trunc is not null)
{
    Check("截断时上报 frames=8", trunc.Frames == 8, $"frames={trunc.Frames}");
    Check("截断时上报 truncated=true", trunc.Truncated, $"truncated={trunc.Truncated}");
    Check("未截断时 truncated=false", baseVoice is not null && !baseVoice.Truncated,
          $"base truncated={baseVoice?.Truncated}");
}

// 逐行批量：3 行必须产出 3 个 WAV。
Console.WriteLine();
Console.WriteLine("[3] 逐行批量");
try
{
    var sw = Stopwatch.StartNew();
    IReadOnlyList<AudioInfo> many = await BatchText.GenerateAsync(
        "第一句，逐行批量。\n第二句，逐行批量。\n第三句，逐行批量。",
        line => client.SynthesizeAsync(new SynthesisRequest
        {
            Text = line,
            Language = "Chinese",
            Speaker = speaker,
            Temperature = 0f,
            MaxNewTokens = 400,
        }));
    sw.Stop();
    Check("批量产出 3 个文件", many.Count == 3, $"count={many.Count} wall={sw.Elapsed.TotalSeconds:F2}s");
    Check("批量每句均为 24 kHz 有效音频",
          many.All(a => a.SampleRate == 24000 && a.DurationS > 0.2 && File.Exists(a.Path)));
}
catch (Exception ex)
{
    ++failures;
    ++checks;
    Console.WriteLine($"  [ FAIL ] 逐行批量: {ex.GetType().Name}: {ex.Message}");
}

// 现场合成一条参考音频，供后面的克隆/固化用例使用（自包含，不依赖外部素材）。
Console.WriteLine();
Console.WriteLine("[4] 生成参考音频（供克隆与角色固化）");
const string refText = "这是一段用于音色复制的参考音频，请保持平静的语气。";
AudioInfo? refAudio = await TryAsync("参考音频", () => client.SynthesizeAsync(new SynthesisRequest
{
    Text = refText,
    Language = "Chinese",
    Speaker = speaker,
    Temperature = 0f,
    MaxNewTokens = 600,
}));
if (refWav is null && refAudio is not null) refWav = refAudio.Path;
Check("参考音频可用", refWav is not null && File.Exists(refWav), $"ref={refWav}");

// ============================================================ voice_design
Console.WriteLine();
Console.WriteLine("[5] 音色设计（语音描述生成）");
try
{
    var sw = Stopwatch.StartNew();
    await client.SwitchModelAsync("voice_design");
    sw.Stop();
    Check("切换到 voice_design", client.CurrentModel == "voice_design", $"{sw.Elapsed.TotalSeconds:F2}s");
}
catch (Exception ex)
{
    ++failures;
    ++checks;
    Console.WriteLine($"  [ FAIL ] 切换 voice_design: {ex.Message}");
}

var designReq = new SynthesisRequest
{
    Text = "音色设计的验收测试。",
    Language = "Chinese",
    Instruct = "一位年轻女性，声音清亮，语速适中",
    Temperature = 0f,
    MaxNewTokens = 600,
};
await TryAsync("voice_design 单条", () => client.SynthesizeAsync(designReq, "voice_design"));

// 多候选：3 条候选必须互不相同（说明 seed/参数确实在变）。
try
{
    var sw = Stopwatch.StartNew();
    IReadOnlyList<AudioInfo> cands = await DesignCandidates.GenerateAsync(
        designReq, 3, r => client.SynthesizeAsync(r, "voice_design"));
    sw.Stop();
    Check("候选数量为 3", cands.Count == 3, $"count={cands.Count} wall={sw.Elapsed.TotalSeconds:F2}s");
    int distinct = cands.Select(a => Sha(a.Path)).Distinct().Count();
    Check("3 条候选互不相同", distinct == 3, $"distinct={distinct}");
}
catch (Exception ex)
{
    ++failures;
    ++checks;
    Console.WriteLine($"  [ FAIL ] 多候选: {ex.GetType().Name}: {ex.Message}");
}

// ============================================================ base / clone
Console.WriteLine();
Console.WriteLine("[6] 音色复制（base 模型）");
try
{
    var sw = Stopwatch.StartNew();
    await client.SwitchModelAsync("base");
    sw.Stop();
    Check("切换到 base", client.CurrentModel == "base", $"{sw.Elapsed.TotalSeconds:F2}s");
}
catch (Exception ex)
{
    ++failures;
    ++checks;
    Console.WriteLine($"  [ FAIL ] 切换 base: {ex.Message}");
}

bool canClone = refWav is not null && File.Exists(refWav);
if (canClone)
{
    AudioInfo? xvec = await TryAsync("clone x-vector", () => client.SynthesizeAsync(new SynthesisRequest
    {
        Text = "这是 x-vector 音色复制的验收用例。",
        Language = "Chinese",
        RefAudio = refWav,
        Temperature = 0.9f,   /* .NET 侧默认采样；greedy 在 base 上容易跑满帧上限 */
        Seed = 2026,
        MaxNewTokens = 600,
    }));
    Check("x-vector 用例正常结束（未截断）", xvec is not null && !xvec.Truncated,
          $"truncated={xvec?.Truncated} frames={xvec?.Frames}");

    AudioInfo? icl = await TryAsync("clone ICL", () => client.SynthesizeAsync(new SynthesisRequest
    {
        Text = "这是 ICL 语义提示音色复制的验收用例",
        Language = "Chinese",
        RefAudio = refWav,
        RefText = refText,
        IclMode = true,
        Temperature = 0.9f,   /* ICL + greedy + 全角标点容易跑满帧上限，用默认采样 */
        Seed = 2026,
        MaxNewTokens = 600,
    }));
    Check("ICL 用例正常结束（未截断）", icl is not null && !icl.Truncated,
          $"truncated={icl?.Truncated} frames={icl?.Frames}");
}
else
{
    Check("clone 用例（缺参考音频）", false, "ref 为空，已跳过");
}

// ============================================================ 角色固化/复用/删除
Console.WriteLine();
Console.WriteLine("[7] 角色档案：固化 → 复用 → 流式 → 删除");
string charName = "验收角色-" + DateTime.Now.ToString("HHmmss");
CharacterProfile? profile = null;
try
{
    var sw = Stopwatch.StartNew();
    profile = await client.SaveCharacterFromAudioAsync(
        charName, refWav!, refText,
        instruct: "平静的年轻女声", language: "Chinese",
        source: "voice_clone", modelKey: "base",
        overwrite: true, sampleText: refText);
    sw.Stop();
    Check("固化角色（中文名）", profile.HasPrompt, $"name={profile.Name} {sw.Elapsed.TotalSeconds:F2}s");

    // 关键回归点：固化文件必须真的落在 characters/<中文名>/ 下。
    string promptPath = Path.Combine(client.CharacterDir, profile.Name, "prompt.qprompt");
    string refPath = Path.Combine(client.CharacterDir, profile.Name, "reference.wav");
    Check("prompt.qprompt 落在中文角色目录", File.Exists(promptPath), promptPath);
    Check("reference.wav 落在中文角色目录", File.Exists(refPath), refPath);
    Check("prompt 文件非空", File.Exists(promptPath) && new FileInfo(promptPath).Length > 20,
          $"{(File.Exists(promptPath) ? new FileInfo(promptPath).Length : 0)} bytes");
}
catch (Exception ex)
{
    ++failures;
    ++checks;
    Console.WriteLine($"  [ FAIL ] 固化角色: {ex.GetType().Name}: {ex.Message}");
}

if (profile is not null)
{
    await TryAsync("复用角色（固化 prompt）", () => client.SynthesizeWithCharacterAsync(
        profile.Name, "复用已固化音色的验收用例。"));

    // 流式：用角色的固化 prompt 走真实用法，避免 base 纯文本的前导静音边界；
    // 同时校验「块数 > 1」与「PCM 字节数 == WAV data 字节数」。
    try
    {
        string promptPath = Path.Combine(client.CharacterDir, profile.Name, "prompt.qprompt");
        string streamPath = Path.Combine(outRoot, "stream_" + DateTime.Now.ToString("HHmmss") + ".wav");
        int chunks = 0;
        long samples = 0;
        var sw = Stopwatch.StartNew();
        IAsyncEnumerable<AudioChunk> source = client.SynthesizeStreamAsync(new SynthesisRequest
        {
            Text = "流式合成的验收用例，边生成边输出。",
            Language = "Chinese",
            RefText = refText,
            PromptFile = promptPath,
            IclMode = true,
            Temperature = 0.9f,
            Seed = 2026,
            MaxNewTokens = 600,
        }, chunkSize: 8, context: 25);

        async IAsyncEnumerable<AudioChunk> Tap(IAsyncEnumerable<AudioChunk> src)
        {
            await foreach (AudioChunk c in src)
            {
                ++chunks;
                samples += c.Count;
                yield return c;
            }
        }

        AudioInfo streamed = await Qwen3TtsClient.SaveStreamAsync(streamPath, Tap(source));
        sw.Stop();
        Verify("流式合成", streamed, sw.Elapsed.TotalSeconds);
        Check("流式正常结束（未截断）", !streamed.Truncated,
              $"truncated={streamed.Truncated} frames={streamed.Frames}");
        Check("流式分多块交付", chunks >= 2, $"chunks={chunks} samples={samples}");
        Check("流式样本数与 WAV 自洽",
              samples * 2 == streamed.SizeBytes - 44,
              $"pcm={samples * 2}B wave={streamed.SizeBytes - 44}B");
    }
    catch (Exception ex)
    {
        ++failures;
        ++checks;
        Console.WriteLine($"  [ FAIL ] 流式合成: {ex.GetType().Name}: {ex.Message}");
    }

    // 删除：目录必须消失，二次删除返回 false。
    try
    {
        bool deleted = client.DeleteCharacter(profile.Name);
        Check("删除角色返回 true", deleted);
        Check("角色目录已消失",
              !Directory.Exists(Path.Combine(client.CharacterDir, profile.Name)),
              Path.Combine(client.CharacterDir, profile.Name));
        Check("角色列表不再包含该角色",
              client.ListCharacters().All(c => c.Name != profile.Name));
        Check("二次删除返回 false", !client.DeleteCharacter(profile.Name));
    }
    catch (Exception ex)
    {
        ++failures;
        ++checks;
        Console.WriteLine($"  [ FAIL ] 删除角色: {ex.GetType().Name}: {ex.Message}");
    }
}

// ============================================================ 汇总
Console.WriteLine();
Console.WriteLine("用例                      wall(s)   音频(s)   RTF");
foreach ((string c, double w, AudioInfo? i) in rows)
{
    Console.WriteLine($"{c,-24} {w,7:F3}  {(i?.DurationS ?? 0),8:F2}  {(i is null ? "-" : (w / i.DurationS).ToString("F3"))}");
}
Console.WriteLine();
Console.WriteLine($"检查项 {checks} 个，失败 {failures} 个");
Console.WriteLine(failures == 0 ? "=== PASS（全部通过）===" : $"=== FAIL（{failures} 项失败）===");
return failures == 0 ? 0 : 1;
