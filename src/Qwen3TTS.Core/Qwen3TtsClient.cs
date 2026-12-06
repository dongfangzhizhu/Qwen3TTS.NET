using System.Text.Json;
using Qwen3TTS.Native;

namespace Qwen3TTS.Core;

/// <summary>
/// Qwen3TTS 强类型客户端。所有能力经 native 宿主执行，
/// 方法名与 Python bridge 一一对应。
/// </summary>
public sealed class Qwen3TtsClient : IDisposable
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
    };

    private readonly NativeHost _host;

    public Qwen3TtsClient(HostConfig? config = null)
    {
        config ??= HostConfig.AutoDetect();
        _host = new NativeHost(config.ToJson());
    }

    /// <summary>native 运行时版本。</summary>
    public static string Version => NativeHost.GetVersion();

    public Task<DoctorInfo?> DoctorAsync() => CallAsync<DoctorInfo>("doctor");

    public Task<BackendResult?> SetBackendAsync(string backend) =>
        CallAsync<BackendResult>("set_backend", new { backend });

    public Task<DesignResult?> DesignGenerateAsync(
        string refText, string instruct, string language, int count) =>
        CallAsync<DesignResult>("design_generate", new
        {
            ref_text = refText,
            instruct,
            language,
            count,
        });

    public Task<PreviewResult?> DesignPreviewAsync(int index) =>
        CallAsync<PreviewResult>("design_preview", new { index });

    public Task<CharacterResult?> DesignFinalizeAsync(string name, int index) =>
        CallAsync<CharacterResult>("design_finalize", new { name, index });

    public Task<CharacterListResult?> ListCharactersAsync() =>
        CallAsync<CharacterListResult>("list_characters");

    public Task<SynthesisResult?> ReuseSpeakAsync(string role, string text) =>
        CallAsync<SynthesisResult>("reuse_speak", new { role, text });

    public Task<AudioResult?> CloneSpeakAsync(
        string refAudio, string refText, string text, string language) =>
        CallAsync<AudioResult>("clone_speak", new
        {
            ref_audio = refAudio,
            ref_text = refText,
            text,
            language,
        });

    public Task<CharacterResult?> CloneFinalizeAsync(
        string name, string refAudio, string refText, string instruct, string language) =>
        CallAsync<CharacterResult>("clone_finalize", new
        {
            name,
            ref_audio = refAudio,
            ref_text = refText,
            instruct,
            language,
        });

    public Task<AudioResult?> TtsGenerateAsync(
        string text, string speaker, string language, string instruct) =>
        CallAsync<AudioResult>("tts_generate", new
        {
            text,
            speaker,
            language,
            instruct,
        });

    /// <summary>调用 native 方法并把结果反序列化为强类型；失败时抛出带完整错误的异常。</summary>
    private async Task<T?> CallAsync<T>(string method, object? args = null)
    {
        string argsJson = args is null ? "{}" : JsonSerializer.Serialize(args);
        string raw = await Task.Run(() => _host.CallRaw(method, argsJson));
        BridgeResponse<T>? response = JsonSerializer.Deserialize<BridgeResponse<T>>(raw, JsonOptions);
        if (response is null)
        {
            throw new InvalidOperationException($"native 返回无法解析的 JSON: {Truncate(raw)}");
        }
        if (!response.Ok)
        {
            string detail = string.IsNullOrEmpty(response.Traceback)
                ? response.Error ?? "未知错误"
                : $"{response.Error}\n{response.Traceback}";
            throw new InvalidOperationException($"native 调用 {method} 失败: {detail}");
        }
        return response.Data;
    }

    private static string Truncate(string value) => value.Length <= 500 ? value : value[..500] + "...";

    public void Dispose() => _host.Dispose();
}
