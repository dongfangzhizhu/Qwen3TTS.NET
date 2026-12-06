// 独立的 NuGet 包消费示例 / 冒烟测试。
//
// 只依赖 nuget 包 Qwen3TTS（不引 ProjectReference），用本机模型跑一遍
// 所有对外能力，并校验产出音频的采样率、时长、峰值。
//
// 用法：
//   dotnet run --project samples/Qwen3TTS.SmokeTest -c Release -- \
//       --models D:\AI\convert\TTS\Faster-Qwen3-tts\models \
//       --out    D:\AI\convert\TTS\.nupkg_smoke \
//       --ref    D:\AI\convert\TTS\.synth_probe.wav
//
// 未给 --models 时读 QWEN3TTS_MODEL_ROOT；未给 --ref 时跳过 clone 用例。
// 退出码 0 表示全部通过。

using System.Diagnostics;
using Qwen3TTS.Core;

string modelRoot = GetArg("--models") ?? Environment.GetEnvironmentVariable("QWEN3TTS_MODEL_ROOT") ?? "";
string outRoot = GetArg("--out") ?? Path.Combine(Path.GetTempPath(), "qtts-smoke");
string? refWav = GetArg("--ref") ?? Environment.GetEnvironmentVariable("Qwen3TTS_SMOKE_REF");

if (string.IsNullOrWhiteSpace(modelRoot) || !Directory.Exists(modelRoot))
{
    Console.Error.WriteLine($"模型根目录无效: '{modelRoot}'（用 --models 或 QWEN3TTS_MODEL_ROOT 指定）");
    return 2;
}

Directory.CreateDirectory(outRoot);
int failures = 0;
var rows = new List<(string Case, double Wall, AudioInfo? Info)>();

Console.WriteLine("=== Qwen3TTS NuGet 包冒烟测试 ===");
Console.WriteLine($"模型根目录 : {modelRoot}");
Console.WriteLine($"输出目录   : {outRoot}");
Console.WriteLine($"原生库版本 : {Qwen3TtsClient.Version}");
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

void Verify(string label, AudioInfo? info, double wall)
{
    rows.Add((label, wall, info));
    if (info is null)
    {
        failures++;
        return;
    }
    var problems = new List<string>();
    if (info.SampleRate != 24000) problems.Add($"采样率 {info.SampleRate} != 24000");
    if (info.DurationS <= 0.3) problems.Add($"时长 {info.DurationS:F2}s 过短");
    if (info.SizeBytes < 1000) problems.Add($"文件仅 {info.SizeBytes} 字节");
    if (info.Peak <= 0.0 || info.Peak > 1.0) problems.Add($"峰值 {info.Peak:F4} 越界");
    if (!File.Exists(info.Path)) problems.Add("文件不存在");

    if (problems.Count > 0)
    {
        failures++;
        Console.WriteLine($"  [FAIL] {label}: {string.Join("; ", problems)}");
    }
    else
    {
        Console.WriteLine($"  [ OK ] {label,-14} wall={wall,6:F3}s dur={info.DurationS,6:F2}s "
                          + $"sr={info.SampleRate} peak={info.Peak:F4} RTF={(wall / info.DurationS),6:F3}");
    }
}

async Task RunAsync(Qwen3TtsClient client, string label, SynthesisRequest req)
{
    var sw = Stopwatch.StartNew();
    try
    {
        AudioInfo info = await client.SynthesizeAsync(req);
        sw.Stop();
        Verify(label, info, sw.Elapsed.TotalSeconds);
    }
    catch (Exception ex)
    {
        sw.Stop();
        failures++;
        rows.Add((label, sw.Elapsed.TotalSeconds, null));
        Console.WriteLine($"  [FAIL] {label}: {ex.GetType().Name}: {ex.Message}");
    }
}

// ---------------------------------------------------------------- 1. 诊断
using (var client = new Qwen3TtsClient(new HostConfig
{
    ModelRoot = modelRoot,
    ModelKey = "custom_voice",
    OutputRoot = outRoot,
    Device = 0,
}))
{
    DoctorInfo doc = await client.DoctorAsync();
    Console.WriteLine($"doctor: gpu={doc.Gpu} vram={doc.VramBytes / (1024.0 * 1024 * 1024):F1} GiB "
                      + $"model={doc.ModelKey} dir={doc.ModelDir}");
    if (doc.VramBytes <= 0) { failures++; Console.WriteLine("  [FAIL] 未取到显存信息"); }

    CatalogInfo cat = client.Catalog();
    Console.WriteLine($"catalog: models={cat.Models.Count} speakers={cat.Speakers.Count} "
                      + $"languages={cat.Languages.Count} clone={cat.Capabilities.GetValueOrDefault("clone")}");
    if (cat.Models.Count == 0) { failures++; Console.WriteLine("  [FAIL] 目录里没有任何模型"); }

    string? speaker = cat.Speakers.FirstOrDefault(s =>
        string.Equals(s.Name, "serena", StringComparison.OrdinalIgnoreCase))?.Name
        ?? cat.Speakers.FirstOrDefault()?.Name;
    Console.WriteLine($"使用预置音色: {speaker ?? "(无)"}");
    Console.WriteLine();

    // 2. custom_voice 预置音色
    await RunAsync(client, "custom_voice", new SynthesisRequest
    {
        Text = "这是通过 NuGet 包调用的原生引擎冒烟测试。",
        Language = "Chinese",
        Speaker = speaker,
        Temperature = 0f,
        MaxNewTokens = 600,
    });

    // 3. custom_voice + instruct
    await RunAsync(client, "custom+instr", new SynthesisRequest
    {
        Text = "这句话用略快一点的语速念出来。",
        Language = "Chinese",
        Speaker = speaker,
        Instruct = "语速稍快，语气平静",
        Temperature = 0f,
        MaxNewTokens = 600,
    });
}

// ---------------------------------------------------------------- 4. voice_design
using (var design = new Qwen3TtsClient(new HostConfig
{
    ModelRoot = modelRoot,
    ModelKey = "voice_design",
    OutputRoot = outRoot,
}))
{
    await RunAsync(design, "voice_design", new SynthesisRequest
    {
        Text = "音色设计的冒烟测试。",
        Language = "Chinese",
        Instruct = "一位年轻女性，声音清亮，语速适中",
        Temperature = 0f,
        MaxNewTokens = 600,
    });
}

// ---------------------------------------------------------------- 5. clone
if (!string.IsNullOrWhiteSpace(refWav) && File.Exists(refWav))
{
    using var clone = new Qwen3TtsClient(new HostConfig
    {
        ModelRoot = modelRoot,
        ModelKey = "base",
        OutputRoot = outRoot,
    });
    await RunAsync(clone, "clone", new SynthesisRequest
    {
        Text = "这是音色复制的冒烟测试。",
        Language = "Chinese",
        RefAudio = refWav,
        Temperature = 0f,
        MaxNewTokens = 600,
    });
}
else
{
    Console.WriteLine($"  [SKIP] clone：未提供参考音频（--ref / Qwen3TTS_SMOKE_REF），当前值 '{refWav}'");
}

// ---------------------------------------------------------------- 汇总
Console.WriteLine();
Console.WriteLine("用例           wall(s)   音频(s)   RTF");
foreach ((string c, double w, AudioInfo? i) in rows)
{
    Console.WriteLine($"{c,-14} {w,7:F3}  {(i?.DurationS ?? 0),8:F2}  {(i is null ? "-" : (w / i.DurationS).ToString("F3"))}");
}
Console.WriteLine();
Console.WriteLine(failures == 0 ? "=== PASS（全部用例通过）===" : $"=== FAIL（{failures} 项失败）===");
return failures == 0 ? 0 : 1;
