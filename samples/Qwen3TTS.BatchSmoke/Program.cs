// 逐句批量合成的端到端冒烟：两行文本必须产出两个有效 WAV。
// 用法：QWEN3TTS_MODEL_ROOT=... QWEN3TTS_OUTPUT=... dotnet run --project samples/Qwen3TTS.BatchSmoke
using Qwen3TTS.Core;

string modelRoot = Environment.GetEnvironmentVariable("QWEN3TTS_MODEL_ROOT") ?? "";
if (string.IsNullOrWhiteSpace(modelRoot) || !Directory.Exists(modelRoot))
{
    Console.Error.WriteLine("请设置 QWEN3TTS_MODEL_ROOT 指向模型目录");
    return 2;
}

int failures = 0;
void Check(bool cond, string what)
{
    Console.WriteLine($"  [{(cond ? " OK " : "FAIL")}] {what}");
    if (!cond) failures++;
}

Console.WriteLine("=== 逐句批量合成冒烟 ===");
var client = new Qwen3TtsClient();
IReadOnlyList<AudioInfo> audios = await BatchText.GenerateAsync(
    "今天天气很好。\n我们来测试批量输出。",
    line => client.SynthesizeAsync(new SynthesisRequest
    {
        Text = line,
        Language = "Chinese",
        Speaker = "serena",
        Temperature = 0.0f,
        MaxNewTokens = 400,
    }, "custom_voice"));

Check(audios.Count == 2, "两行文本产出两个音频");
foreach ((AudioInfo audio, int i) in audios.Select((a, i) => (a, i)))
{
    Console.WriteLine($"  第 {i + 1} 句: {audio.DurationS:F2}s peak={audio.Peak:F3} {audio.Name}");
    Check(audio.SampleRate == 24000, $"第 {i + 1} 句采样率 24 kHz");
    Check(audio.DurationS > 0.3 && audio.DurationS < 10.0, $"第 {i + 1} 句时长在 0.3–10s 之间（未跑飞）");
    Check(audio.Peak > 0.01, $"第 {i + 1} 句非静音");
    Check(File.Exists(Path.Combine(client.AudioDir, audio.Name)), $"第 {i + 1} 句文件落盘");
}

Console.WriteLine($"=== {(failures == 0 ? "PASS" : "FAIL")}（失败 {failures} 项）===");
return failures == 0 ? 0 : 1;
