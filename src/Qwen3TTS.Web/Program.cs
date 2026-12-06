using System.Text.Json;
using Qwen3TTS.Core;

var builder = WebApplication.CreateBuilder(args);

// 允许大体积 base64 wav 通过（单条 11 秒 wav 约 500 KB，批量最多 5 条）。
builder.WebHost.ConfigureKestrel(options =>
{
    options.Limits.MaxRequestBodySize = 64 * 1024 * 1024;
});

// native 宿主是单实例、GPU 串行的，注册为单例并由显式锁保护并发调用。
Qwen3TtsClient client;
try
{
    client = new Qwen3TtsClient();
}
catch (Exception exc)
{
    Console.Error.WriteLine($"[启动失败] native 宿主初始化失败: {exc.Message}");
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

/// <summary>统一错误处理：把 native 异常转成结构化 JSON，前端可直接显示。</summary>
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

app.MapGet("/api/health", () => Results.Json(new
{
    ok = true,
    native = Qwen3TtsClient.Version,
}, jsonOptions));

app.MapGet("/api/doctor", () => Run(async () => await client.DoctorAsync()));

app.MapPost("/api/backend", (BackendRequest req) =>
    Run(async () => await client.SetBackendAsync(req.Backend)));

app.MapPost("/api/design/generate", (DesignRequest req) =>
    Run(async () => await client.DesignGenerateAsync(req.RefText, req.Instruct, req.Language, req.Count)));

app.MapPost("/api/design/preview", (IndexRequest req) =>
    Run(async () => await client.DesignPreviewAsync(req.Index)));

app.MapPost("/api/design/finalize", (FinalizeRequest req) =>
    Run(async () => await client.DesignFinalizeAsync(req.Name, req.Index)));

app.MapGet("/api/characters", () => Run(async () => await client.ListCharactersAsync()));

app.MapPost("/api/reuse/speak", (SpeakRequest req) =>
    Run(async () => await client.ReuseSpeakAsync(req.Role, req.Text)));

app.MapPost("/api/clone/speak", (CloneSpeakRequest req) =>
    Run(async () => await client.CloneSpeakAsync(req.RefAudio, req.RefText, req.Text, req.Language)));

app.MapPost("/api/clone/finalize", (CloneFinalizeRequest req) =>
    Run(async () => await client.CloneFinalizeAsync(req.Name, req.RefAudio, req.RefText, req.Instruct, req.Language)));

app.MapPost("/api/tts/generate", (TtsRequest req) =>
    Run(async () => await client.TtsGenerateAsync(req.Text, req.Speaker, req.Language, req.Instruct)));

// 上传参考音频：保存到临时目录，返回绝对路径供 native 侧读取。
app.MapPost("/api/upload", async (IFormFile file) =>
{
    if (file.Length == 0)
    {
        return Results.BadRequest(new { ok = false, error = "空文件" });
    }
    string uploadRoot = Path.Combine(Path.GetTempPath(), "qwen3tts-net-uploads");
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
Console.WriteLine($"[Qwen3TTS Web] {url}");
app.Run();

// ---------------------------------------------------------------- 请求 DTO
public sealed record BackendRequest(string Backend);
public sealed record DesignRequest(string RefText, string Instruct, string Language, int Count);
public sealed record IndexRequest(int Index);
public sealed record FinalizeRequest(string Name, int Index);
public sealed record SpeakRequest(string Role, string Text);
public sealed record CloneSpeakRequest(string RefAudio, string RefText, string Text, string Language);
public sealed record CloneFinalizeRequest(string Name, string RefAudio, string RefText, string Instruct, string Language);
public sealed record TtsRequest(string Text, string Speaker, string Language, string Instruct);
