// Qwen3TTS 命令行入口。stdout 只输出 JSON 行，诊断信息走 stderr，
// 因此既可直接交互使用，也可通过 stdin JSON 行协议常驻服务（serve）。
using System.Text.Json;
using Qwen3TTS.Cli;
using Qwen3TTS.Core;

var jsonOptions = new JsonSerializerOptions
{
    PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
};

if (args.Length == 1 && (args[0] == "--help" || args[0] == "-h" || args[0] == "help"))
{
    Console.Error.WriteLine("""
        用法:
          qwen3tts list
          qwen3tts tts     --text "你好" [--speaker serena] [--language Chinese]
          qwen3tts design  --text "试听句" --instruct "清亮女声"
          qwen3tts clone   --text "你好" --ref-audio /path/ref.wav [--ref-text "..."]
          qwen3tts character --name 角色名 --ref-audio /path/ref.wav --ref-text "逐字稿"
          qwen3tts character --name 角色名 --rebuild   # 替换 reference.wav 后重建 prompt
          qwen3tts character --name 角色名 --delete    # 删除角色档案（目录 + prompt）
          qwen3tts speak   --name 角色名 --text "你好"  # 用固化 prompt 合成
          qwen3tts serve   # 从 stdin 逐行读 JSON 请求，逐行输出 JSON 结果

        通用参数: --model-key --temperature --top-k --top-p --repetition-penalty
                  --max-new-tokens --min-new-tokens --seed
                  --streaming [--chunk-size 8] [--context 25]   # 边生成边写 WAV
        环境变量: QWEN3TTS_MODEL_ROOT / QWEN3TTS_MODEL_KEY / QWEN3TTS_OUTPUT / QWEN3TTS_DTYPE
        """);
    return 0;
}

CliOptions parsed;
try
{
    parsed = CliOptions.ParseArgs(args);
}
catch (Exception exc)
{
    Console.Error.WriteLine($"参数错误: {exc.Message}");
    return 2;
}

Qwen3TtsClient client;
try
{
    client = new Qwen3TtsClient();
}
catch (Exception exc)
{
    Console.Error.WriteLine($"引擎初始化失败: {exc.Message}");
    return 1;
}

async Task<object?> ExecuteAsync(CliOptions options)
{
    if (options.Command == "list")
    {
        return client.Catalog();
    }
    if (options.Command == "character")
    {
        if (string.IsNullOrWhiteSpace(options.Name))
        {
            throw new ArgumentException("character 需要 --name");
        }
        if (options.Delete)
        {
            if (!client.DeleteCharacter(options.Name))
            {
                throw new FileNotFoundException($"角色不存在: {options.Name}");
            }
            return new { deleted = true, name = options.Name };
        }
        if (options.Rebuild)
        {
            CharacterProfile rebuilt = await client.RebuildCharacterPromptAsync(options.Name);
            return new { profile = rebuilt, has_prompt = rebuilt.HasPrompt };
        }
        if (string.IsNullOrWhiteSpace(options.RefAudio) || string.IsNullOrWhiteSpace(options.RefText))
        {
            throw new ArgumentException("character create 需要 --ref-audio 与 --ref-text");
        }
        CharacterProfile profile = await client.SaveCharacterFromAudioAsync(
            options.Name, options.RefAudio, options.RefText, options.Instruct, options.Language);
        return new { profile, has_prompt = profile.HasPrompt };
    }
    if (options.Command == "speak")
    {
        if (string.IsNullOrWhiteSpace(options.Name))
        {
            throw new ArgumentException("speak 需要 --name");
        }
        AudioInfo spoken = await client.SynthesizeWithCharacterAsync(options.Name, options.Text);
        return new
        {
            spoken.Name, spoken.Url, spoken.Path, spoken.DurationS,
            spoken.SampleRate, spoken.Peak, spoken.Truncated, spoken.Frames,
        };
    }
    if (options.Command == "design" && string.IsNullOrWhiteSpace(options.Instruct))
    {
        throw new ArgumentException("design 需要 --instruct");
    }
    if (options.Command == "clone" && string.IsNullOrWhiteSpace(options.RefAudio))
    {
        throw new ArgumentException("clone 需要 --ref-audio");
    }
    string modelKey = options.ModelKey ?? options.Command switch
    {
        "design" => "voice_design",
        "clone" => "base",
        _ => "custom_voice",
    };
    AudioInfo audio;
    if (options.Streaming)
    {
        string path = Path.Combine(client.AudioDir,
            $"{DateTime.Now:yyyyMMdd_HHmmss_fff}_{Guid.NewGuid():N}.wav");
        audio = await Qwen3TtsClient.SaveStreamAsync(path,
            client.SynthesizeStreamAsync(options.ToSynthesisRequest(),
                                         options.ChunkSize, options.Context, modelKey));
    }
    else
    {
        audio = await client.SynthesizeAsync(options.ToSynthesisRequest(), modelKey);
    }
    return new
    {
        audio.Name,
        audio.Url,
        audio.Path,
        audio.DurationS,
        audio.SampleRate,
        audio.Peak,
        audio.Truncated,
        audio.Frames,
        model = modelKey,
        streaming = options.Streaming,
    };
}

static void WriteResult(TextWriter writer, JsonSerializerOptions opts, bool ok, object? data, string? error)
{
    object payload = ok
        ? new { ok = true, data }
        : new { ok = false, error };
    writer.WriteLine(JsonSerializer.Serialize(payload, opts));
    writer.Flush();
}

if (parsed.Command != "serve")
{
    try
    {
        WriteResult(Console.Out, jsonOptions, true, await ExecuteAsync(parsed), null);
        return 0;
    }
    catch (Exception exc)
    {
        WriteResult(Console.Out, jsonOptions, false, null, exc.Message);
        return 1;
    }
}

Console.Error.WriteLine("[serve] 就绪：每行一个 JSON 请求，quit/exit 退出");
string? line;
while ((line = Console.In.ReadLine()) is not null)
{
    string trimmed = line.Trim();
    if (trimmed.Length == 0) continue;
    if (trimmed is "quit" or "exit") break;
    try
    {
        CliOptions request = CliOptions.ParseServeLine(trimmed);
        WriteResult(Console.Out, jsonOptions, true, await ExecuteAsync(request), null);
    }
    catch (Exception exc)
    {
        WriteResult(Console.Out, jsonOptions, false, null, exc.Message);
    }
}
return 0;
