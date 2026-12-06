using System.Text.Json.Serialization;

namespace Qwen3TTS.Core;

/// <summary>native bridge 的统一响应封装。</summary>
public sealed class BridgeResponse<T>
{
    [JsonPropertyName("ok")]
    public bool Ok { get; set; }

    [JsonPropertyName("data")]
    public T? Data { get; set; }

    [JsonPropertyName("error")]
    public string? Error { get; set; }

    [JsonPropertyName("error_type")]
    public string? ErrorType { get; set; }

    [JsonPropertyName("traceback")]
    public string? Traceback { get; set; }
}

/// <summary>环境诊断信息。</summary>
public sealed class DoctorInfo
{
    [JsonPropertyName("python")]
    public string Python { get; set; } = "";

    [JsonPropertyName("qwen_tts")]
    public string? QwenTts { get; set; }

    [JsonPropertyName("faster_qwen3_tts")]
    public string? FasterQwen3Tts { get; set; }

    [JsonPropertyName("torch")]
    public string? Torch { get; set; }

    [JsonPropertyName("device")]
    public string Device { get; set; } = "";

    [JsonPropertyName("gpu")]
    public string Gpu { get; set; } = "";

    [JsonPropertyName("vram_gib")]
    public double VramGib { get; set; }

    [JsonPropertyName("dtype")]
    public string Dtype { get; set; } = "";

    [JsonPropertyName("attn")]
    public string Attn { get; set; } = "";

    [JsonPropertyName("backend")]
    public string Backend { get; set; } = "";

    [JsonPropertyName("models")]
    public Dictionary<string, string?> Models { get; set; } = new();

    [JsonPropertyName("languages")]
    public List<string> Languages { get; set; } = new();

    [JsonPropertyName("speakers")]
    public List<string> Speakers { get; set; } = new();
}

/// <summary>音频文件元数据。</summary>
public sealed class AudioInfo
{
    [JsonPropertyName("path")]
    public string Path { get; set; } = "";

    [JsonPropertyName("name")]
    public string Name { get; set; } = "";

    [JsonPropertyName("duration_s")]
    public double DurationS { get; set; }

    [JsonPropertyName("sample_rate")]
    public int SampleRate { get; set; }

    [JsonPropertyName("peak")]
    public double Peak { get; set; }

    [JsonPropertyName("size_bytes")]
    public long SizeBytes { get; set; }
}

/// <summary>带音频播放 URL 的结果。</summary>
public sealed class AudioResult
{
    [JsonPropertyName("audio")]
    public AudioInfo? Audio { get; set; }

    [JsonPropertyName("url")]
    public string Url { get; set; } = "";
}

/// <summary>音色设计结果。</summary>
public sealed class DesignResult
{
    [JsonPropertyName("draft_id")]
    public string DraftId { get; set; } = "";

    [JsonPropertyName("candidates")]
    public List<AudioInfo> Candidates { get; set; } = new();

    [JsonPropertyName("message")]
    public string Message { get; set; } = "";
}

/// <summary>预听结果。</summary>
public sealed class PreviewResult
{
    [JsonPropertyName("audio")]
    public AudioInfo? Audio { get; set; }

    [JsonPropertyName("url")]
    public string Url { get; set; } = "";
}

/// <summary>角色固化结果。</summary>
public sealed class CharacterResult
{
    [JsonPropertyName("character")]
    public string Character { get; set; } = "";

    [JsonPropertyName("dir")]
    public string Dir { get; set; } = "";

    [JsonPropertyName("prompt_file")]
    public string PromptFile { get; set; } = "";

    [JsonPropertyName("reference_wav")]
    public string? ReferenceWav { get; set; }
}

/// <summary>角色列表结果。</summary>
public sealed class CharacterListResult
{
    [JsonPropertyName("characters")]
    public List<Dictionary<string, object>> Characters { get; set; } = new();

    [JsonPropertyName("count")]
    public int Count { get; set; }
}

/// <summary>批量合成结果。</summary>
public sealed class SynthesisResult
{
    [JsonPropertyName("files")]
    public List<AudioInfo> Files { get; set; } = new();

    [JsonPropertyName("urls")]
    public List<string> Urls { get; set; } = new();
}

/// <summary>后端切换结果。</summary>
public sealed class BackendResult
{
    [JsonPropertyName("backend")]
    public string Backend { get; set; } = "";

    [JsonPropertyName("message")]
    public string Message { get; set; } = "";
}
