using System.Text.Json;
using Qwen3TTS.Core;

var builder = WebApplication.CreateBuilder(args);

// 参考音频上传上限（后续接入复制音色时使用）。
builder.WebHost.ConfigureKestrel(options =>
{
    options.Limits.MaxRequestBodySize = 64L * 1024 * 1024;
});

// 引擎是单实例、GPU 串行，注册为单例；并发由客户端内部信号量串行化。
Qwen3TtsClient client;
try
{
    client = new Qwen3TtsClient();
}
catch (Exception exc)
{
    Console.Error.WriteLine($"[启动失败] 引擎初始化失败: {exc.Message}");
    throw;
}

builder.Services.AddSingleton(client);
var app = builder.Build();

var jsonOptions = new JsonSerializerOptions
{
    PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
    PropertyNameCaseInsensitive = true,
};

app.UseDefaultFiles();
app.UseStaticFiles();

// 生成音频按文件名映射到输出目录，前端直接用 <audio src> 播放。
app.MapGet("/audio/{name}", (string name) =>
{
    if (name.Contains('/') || name.Contains('\\') || name.Contains(".."))
    {
        return Results.BadRequest(new { ok = false, error = "非法文件名" });
    }
    string path = Path.Combine(client.AudioDir, name);
    return File.Exists(path) ? Results.File(path, "audio/wav") : Results.NotFound();
});

/// <summary>统一错误处理：把异常转成结构化 JSON，前端可直接显示。</summary>
async Task<IResult> Run(Func<Task<object?>> action)
{
    try
    {
        object? result = await action();
        return Results.Json(new { ok = true, data = result }, jsonOptions);
    }
    catch (Exception exc)
    {
        return Results.Json(new
        {
            ok = false,
            error = exc.Message,
            error_type = exc.GetType().Name,
        }, jsonOptions, statusCode: 500);
    }
}

/// <summary>把 /audio/xxx.wav 这样的播放地址映射回输出目录里的真实文件。</summary>
string? ResolveAudioFile(string? url)
{
    if (string.IsNullOrWhiteSpace(url)) return null;
    string name = url;
    int slash = name.LastIndexOf('/');
    if (slash >= 0) name = name[slash..];
    name = Uri.UnescapeDataString(name.TrimStart('/'));
    if (name.Length == 0 || name.Contains("..") || name.Contains('/') || name.Contains('\\'))
    {
        return null;
    }
    string path = Path.Combine(client.AudioDir, name);
    return File.Exists(path) ? path : null;
}

app.MapGet("/api/health", () =>
{
    VersionInfo? version = JsonSerializer.Deserialize<VersionInfo>(Qwen3TtsClient.Version, jsonOptions);
    return Results.Json(new { ok = true, native = version, model = client.CurrentModel }, jsonOptions);
});

app.MapGet("/api/doctor", () => Run(async () => await client.DoctorAsync()));

app.MapGet("/api/catalog", () => Run(() => Task.FromResult<object?>(client.Catalog())));

app.MapPost("/api/model/switch", (SwitchModelRequest req) =>
    Run(async () => new { model = await client.SwitchModelAsync(req.ModelKey) }));

// 文本转语音：CustomVoice 预置音色（可叠加 instruct 风格提示）。
app.MapPost("/api/tts", (TtsRequest req) =>
    Run(async () =>
    {
        var request = req.ToSynthesisRequest();
        string model = req.ModelKey ?? "custom_voice";
        AudioInfo audio = await client.SynthesizeAsync(request, model);
        return audio;
    }));

// 流式文本转语音：生成过程中逐块输出 16-bit PCM WAV 字节，浏览器可边下边播。
app.MapPost("/api/tts/stream", async Task<IResult> (HttpContext context, TtsRequest req) =>
{
    try
    {
        var request = req.ToSynthesisRequest();
        string model = req.ModelKey ?? "custom_voice";
        context.Response.StatusCode = StatusCodes.Status200OK;
        context.Response.ContentType = "audio/wav";
        context.Response.Headers.CacheControl = "no-store";
        // 未知总长度：先写 RIFF 头（data 长度 = 0xFFFFFFFF），随后逐块 flush。
        await context.Response.Body.WriteAsync(
            Qwen3TtsClient.StreamingWavHeader(24000), context.RequestAborted);
        await context.Response.Body.FlushAsync(context.RequestAborted);

        long samples = 0;
        await foreach (AudioChunk chunk in client.SynthesizeStreamAsync(
                           request, req.ChunkSize, req.Context, model, context.RequestAborted)
                           .ConfigureAwait(false))
        {
            byte[] pcm = chunk.ToPcm16();
            await context.Response.Body.WriteAsync(pcm, context.RequestAborted);
            await context.Response.Body.FlushAsync(context.RequestAborted);
            samples += chunk.Count;
        }
        Console.Error.WriteLine($"[stream] 完成: {samples} samples, chunk={req.ChunkSize}, context={req.Context}");
    }
    catch (Exception exc) when (!context.Response.HasStarted)
    {
        context.Response.StatusCode = StatusCodes.Status500InternalServerError;
        return Results.Json(new { ok = false, error = exc.Message }, jsonOptions);
    }
    catch (Exception exc)
    {
        // 响应已开始，无法改写状态码；仅记录中断原因并结束流。
        Console.Error.WriteLine($"[stream] 中断: {exc.Message}");
    }
    return Results.Empty;
});

// 逐句批量：每行一句，一行一个 WAV（与 Studio WebUI 语义一致）。
app.MapPost("/api/tts/batch", (TtsRequest req) =>
    Run(async () =>
    {
        SynthesisRequest template = req.ToSynthesisRequest();
        string modelKey = req.ModelKey ?? "custom_voice";
        IReadOnlyList<AudioInfo> audios = await BatchText.GenerateAsync(
            template.Text,
            line =>
            {
                var one = new SynthesisRequest
                {
                    Text = line,
                    Language = template.Language,
                    Speaker = template.Speaker,
                    Instruct = template.Instruct,
                    Temperature = template.Temperature,
                    TopK = template.TopK,
                    TopP = template.TopP,
                    RepetitionPenalty = template.RepetitionPenalty,
                    MaxNewTokens = template.MaxNewTokens,
                    MinNewTokens = template.MinNewTokens,
                    Seed = template.Seed,
                    SubtalkerDoSample = template.SubtalkerDoSample,
                    SubtalkerTopK = template.SubtalkerTopK,
                    SubtalkerTopP = template.SubtalkerTopP,
                    SubtalkerTemperature = template.SubtalkerTemperature,
                };
                return client.SynthesizeAsync(one, modelKey);
            });
        return (object)new { audios, count = audios.Count };
    }));

// 音色设计：VoiceDesign 模型 + instruct，无预置音色。
app.MapPost("/api/design", (DesignRequest req) =>
    Run(async () =>
    {
        if (string.IsNullOrWhiteSpace(req.Instruct))
        {
            throw new ArgumentException("instruct 不能为空：音色设计需要自然语言描述");
        }
        var request = req.ToSynthesisRequest();
        request.Speaker = null;
        AudioInfo audio = await client.SynthesizeAsync(request, req.ModelKey ?? "voice_design");
        return audio;
    }));

// 多候选音色设计：同一 instruct 生成 1..5 条样音，供前端试听挑选。
app.MapPost("/api/design/candidates", (DesignRequest req) =>
    Run(async () =>
    {
        if (string.IsNullOrWhiteSpace(req.Instruct))
        {
            throw new ArgumentException("instruct 不能为空：音色设计需要自然语言描述");
        }
        SynthesisRequest baseRequest = req.ToSynthesisRequest();
        string modelKey = req.ModelKey ?? "voice_design";
        IReadOnlyList<AudioInfo> audios = await DesignCandidates.GenerateAsync(
            baseRequest, req.Count,
            candidate => client.SynthesizeAsync(candidate, modelKey));
        return (object)new { candidates = audios, count = audios.Count };
    }));

// 复用音色：按已保存角色档案重建请求（instruct / 语言 / 模型固化在档案里）。
app.MapPost("/api/reuse/speak", (ReuseSpeakRequest req) =>
    Run(async () =>
    {
        CharacterProfile profile = client.ListCharacters()
            .FirstOrDefault(c => string.Equals(c.Name, req.Name, StringComparison.OrdinalIgnoreCase))
            ?? throw new ArgumentException($"角色不存在: {req.Name}");
        return await client.SynthesizeWithCharacterAsync(req.Name, req.Text);
    }));

// 角色复用同样支持「每行一句」批量合成，逐句一个 WAV。
app.MapPost("/api/reuse/speak/batch", (ReuseSpeakRequest req) =>
    Run(async () =>
    {
        CharacterProfile profile = client.ListCharacters()
            .FirstOrDefault(c => string.Equals(c.Name, req.Name, StringComparison.OrdinalIgnoreCase))
            ?? throw new ArgumentException($"角色不存在: {req.Name}");
        IReadOnlyList<AudioInfo> audios = await BatchText.GenerateAsync(
            req.Text,
            line => client.SynthesizeWithCharacterAsync(req.Name, line));
        return (object)new { audios, count = audios.Count };
    }));

app.MapGet("/api/characters", () => Run(() => Task.FromResult<object?>(new
{
    characters = client.ListCharacters().Select(p => new
    {
        p.Name, p.Instruct, p.Language, p.ModelKey, p.CreatedAt, p.RefText,
        p.ReferenceWav, p.PromptFile, p.Candidates, p.Source, p.SampleRate,
        p.SampleText, p.SampleUrl, has_prompt = p.HasPrompt,
        has_reference = p.HasReference, legacy = p.IsLegacy, reusable = p.IsReusable,
    }).ToList(),
    count = client.ListCharacters().Count,
})));

// 保存角色。带样音（音色设计选中的候选）时**必须**同时固化 ICL prompt，
// 否则角色只有元数据，下次"复用音色"必然失败——这正是"保存成功但复用报错"的根源。
app.MapPost("/api/characters", (CharacterRequest req) =>
    Run(async () =>
    {
        string? sampleFile = ResolveAudioFile(req.SampleUrl);
        string refText = (req.SampleText ?? "").Trim();
        if (sampleFile is not null && refText.Length > 0)
        {
            CharacterProfile frozen = await client.SaveCharacterFromAudioAsync(
                req.Name, sampleFile, refText, req.Instruct,
                string.IsNullOrWhiteSpace(req.Language) ? "Chinese" : req.Language,
                "voice_design",
                string.IsNullOrWhiteSpace(req.ModelKey) ? "voice_design" : req.ModelKey,
                overwrite: true, sampleText: refText, sampleUrl: req.SampleUrl);
            return (object)new
            {
                profile = frozen,
                name = frozen.Name,
                has_prompt = frozen.HasPrompt,
                frozen_audio = true,
            };
        }

        // 没有样音：只能存元数据。返回 frozen_audio=false，前端据此提示不可复用。
        var profile = new CharacterProfile
        {
            Name = req.Name,
            Instruct = req.Instruct,
            Language = string.IsNullOrWhiteSpace(req.Language) ? "Chinese" : req.Language,
            ModelKey = string.IsNullOrWhiteSpace(req.ModelKey) ? "voice_design" : req.ModelKey,
            SampleText = req.SampleText ?? "",
            SampleUrl = req.SampleUrl ?? "",
        };
        CharacterProfile saved = client.SaveCharacter(profile);
        return (object)new
        {
            profile = saved,
            name = saved.Name,
            has_prompt = saved.HasPrompt,
            frozen_audio = false,
        };
    }));

// 删除角色：目录档案（含 prompt.qprompt / reference.wav）与旧扁平 json 一并清掉。
// 不存在时抛错，避免前端"点了没反应"。
app.MapDelete("/api/characters/{name}", (string name) =>
    Run(() =>
    {
        if (!client.DeleteCharacter(name))
        {
            throw new FileNotFoundException($"角色不存在: {name}");
        }
        return Task.FromResult<object?>(new { deleted = true, name });
    }));

// 从参考音频固化角色：复制 reference.wav + 提取 ICL prompt 落盘为 prompt.qprompt。
app.MapPost("/api/characters/create", (CreateCharacterRequest req) =>
    Run(async () =>
    {
        if (string.IsNullOrWhiteSpace(req.RefAudio))
        {
            throw new ArgumentException("refAudio 不能为空：固化角色需要参考音频");
        }
        if (!File.Exists(req.RefAudio))
        {
            throw new ArgumentException($"参考音频不存在: {req.RefAudio}");
        }
        if (string.IsNullOrWhiteSpace(req.RefText))
        {
            throw new ArgumentException("refText 不能为空：固化 ICL prompt 需要参考文本");
        }
        CharacterProfile profile = await client.SaveCharacterFromAudioAsync(
            req.Name, req.RefAudio, req.RefText, req.Instruct,
            string.IsNullOrWhiteSpace(req.Language) ? "Chinese" : req.Language,
            string.IsNullOrWhiteSpace(req.Source) ? "voice_clone" : req.Source);
        return (object)new { profile, has_prompt = profile.HasPrompt };
    }));

// 替换 reference.wav 后重建固化 prompt。
app.MapPost("/api/characters/{name}/rebuild", (string name) =>
    Run(async () =>
    {
        CharacterProfile profile = await client.RebuildCharacterPromptAsync(name);
        return (object)new { profile, has_prompt = profile.HasPrompt };
    }));

// 复制音色（Base 模型）：iclMode=false 走 x-vector 路线；
// iclMode=true 走 ICL ref_code 路线，必须提供 refText（参考音频逐字稿）。
app.MapPost("/api/clone", (CloneRequest req) =>
    Run(async () =>
    {
        if (string.IsNullOrWhiteSpace(req.RefAudio))
        {
            throw new ArgumentException("refAudio 不能为空：复制音色需要参考音频");
        }
        if (!File.Exists(req.RefAudio))
        {
            throw new ArgumentException($"参考音频不存在: {req.RefAudio}");
        }
        if (req.IclMode && string.IsNullOrWhiteSpace(req.RefText))
        {
            throw new ArgumentException("ICL 模式必须提供 refText（参考音频逐字稿）");
        }
        var request = req.ToSynthesisRequest();
        request.RefAudio = req.RefAudio;
        request.RefText = string.IsNullOrWhiteSpace(req.RefText) ? null : req.RefText;
        request.IclMode = req.IclMode;
        request.Speaker = null;
        return await client.SynthesizeAsync(request, req.ModelKey ?? "base");
    }));

// 参考音频上传：保存到临时目录，供后续复制音色使用。
app.MapPost("/api/upload", async (IFormFile file) =>
{
    if (file.Length == 0)
    {
        return Results.BadRequest(new { ok = false, error = "空文件" });
    }
    string uploadRoot = Path.Combine(client.Config.OutputRoot, "uploads");
    Directory.CreateDirectory(uploadRoot);
    string ext = Path.GetExtension(file.FileName);
    if (string.IsNullOrEmpty(ext))
    {
        ext = ".wav";
    }
    string path = Path.Combine(uploadRoot, $"{Guid.NewGuid():N}{ext}");
    await using (var stream = File.Create(path))
    {
        await file.CopyToAsync(stream);
    }
    return Results.Json(new { ok = true, data = new { path } }, jsonOptions);
}).DisableAntiforgery();

string url = app.Urls.FirstOrDefault() ?? "http://localhost:7860";
Console.WriteLine($"[Qwen3TTS Web] {url}  model={client.CurrentModel}");
Console.WriteLine($"[Qwen3TTS Web] model_root={client.Config.ModelRoot}");
Console.WriteLine($"[Qwen3TTS Web] output={client.Config.OutputRoot}");
app.Run();

// ---------------------------------------------------------------- 请求 DTO
public sealed record SwitchModelRequest(string ModelKey);

/// <summary>合成通用参数。Temperature=0 表示 greedy。</summary>
public record SynthesisArgs
{
    public string Text { get; init; } = "";
    public string? Language { get; init; } = "Chinese";
    public float Temperature { get; init; } = 0.9f;
    public int TopK { get; init; } = 50;
    public float TopP { get; init; } = 1.0f;
    public float RepetitionPenalty { get; init; } = 1.05f;
    public int MaxNewTokens { get; init; } = SynthesisRequest.DefaultMaxNewTokens;
    public int MinNewTokens { get; init; } = 2;
    public long Seed { get; init; } = 2026;
    /// <summary>流式参数：每块 codec 帧数 / 滑窗左上下文帧数。</summary>
    public int ChunkSize { get; init; } = 8;
    public int Context { get; init; } = 25;
    public bool? SubtalkerDoSample { get; init; }
    public int? SubtalkerTopK { get; init; }
    public float? SubtalkerTopP { get; init; }
    public float? SubtalkerTemperature { get; init; }

    public SynthesisRequest ToSynthesisRequest() => new()
    {
        Text = Text,
        Language = string.IsNullOrWhiteSpace(Language) ? "Chinese" : Language!,
        Temperature = Temperature,
        TopK = TopK,
        TopP = TopP,
        RepetitionPenalty = RepetitionPenalty,
        MaxNewTokens = MaxNewTokens <= 0 ? SynthesisRequest.DefaultMaxNewTokens : MaxNewTokens,
        MinNewTokens = MinNewTokens,
        Seed = Seed,
        SubtalkerDoSample = SubtalkerDoSample,
        SubtalkerTopK = SubtalkerTopK,
        SubtalkerTopP = SubtalkerTopP,
        SubtalkerTemperature = SubtalkerTemperature,
    };
}

public sealed record TtsRequest : SynthesisArgs
{
    public string? Speaker { get; init; }
    public string? Instruct { get; init; }
    public string? ModelKey { get; init; }

    public new SynthesisRequest ToSynthesisRequest()
    {
        SynthesisRequest request = base.ToSynthesisRequest();
        request.Speaker = string.IsNullOrWhiteSpace(Speaker) ? null : Speaker;
        request.Instruct = string.IsNullOrWhiteSpace(Instruct) ? null : Instruct;
        return request;
    }
}

public sealed record DesignRequest : SynthesisArgs
{
    public string? Instruct { get; init; }
    public string? ModelKey { get; init; }
    public int Count { get; init; } = 1;

    public new SynthesisRequest ToSynthesisRequest()
    {
        SynthesisRequest request = base.ToSynthesisRequest();
        request.Instruct = Instruct;
        return request;
    }
}

public sealed record ReuseSpeakRequest : SynthesisArgs
{
    public string Name { get; init; } = "";
}

public sealed record CharacterRequest(
    string Name,
    string Instruct,
    string? Language,
    string? ModelKey,
    string? SampleText,
    string? SampleUrl);

public sealed record CloneRequest : SynthesisArgs
{
    public string? RefAudio { get; init; }
    public string? RefText { get; init; }
    /// <summary>true 启用 ICL ref_code 复刻；false（默认）为 x-vector。</summary>
    public bool IclMode { get; init; }
    public string? ModelKey { get; init; }
}

/// <summary>从参考音频固化角色（对齐上游 characters.py create_from_audio）。</summary>
public sealed record CreateCharacterRequest
{
    public string Name { get; init; } = "";
    public string RefAudio { get; init; } = "";
    public string RefText { get; init; } = "";
    public string? Instruct { get; init; }
    public string? Language { get; init; } = "Chinese";
    public string? Source { get; init; }
}
