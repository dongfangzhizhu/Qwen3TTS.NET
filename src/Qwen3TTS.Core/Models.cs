using System.Text.Json.Serialization;

namespace Qwen3TTS.Core;

/// <summary>引擎诊断信息（来自 native qtts_doctor）。</summary>
public sealed class DoctorInfo
{
    [JsonPropertyName("ok")]
    public bool Ok { get; set; }

    [JsonPropertyName("gpu")]
    public string Gpu { get; set; } = "";

    [JsonPropertyName("vram_bytes")]
    public long VramBytes { get; set; }

    [JsonPropertyName("model_dir")]
    public string ModelDir { get; set; } = "";

    [JsonPropertyName("model_key")]
    public string ModelKey { get; set; } = "";

    [JsonPropertyName("weight_dtype")]
    public string WeightDtype { get; set; } = "";

    /// <summary>显存 GiB，便于前端显示。</summary>
    [JsonIgnore]
    public double VramGib => VramBytes / 1024.0 / 1024.0 / 1024.0;
}

/// <summary>引擎版本信息（来自 native qtts_version）。</summary>
public sealed class VersionInfo
{
    [JsonPropertyName("ok")]
    public bool Ok { get; set; }

    [JsonPropertyName("version")]
    public string Version { get; set; } = "";

    [JsonPropertyName("abi")]
    public int Abi { get; set; }

    [JsonPropertyName("description")]
    public string Description { get; set; } = "";

    [JsonPropertyName("python")]
    public bool Python { get; set; }
}

/// <summary>一次合成产出的音频文件信息。</summary>
public sealed class AudioInfo
{
    [JsonPropertyName("path")]
    public string Path { get; set; } = "";

    [JsonPropertyName("name")]
    public string Name { get; set; } = "";

    [JsonPropertyName("url")]
    public string Url { get; set; } = "";

    [JsonPropertyName("duration_s")]
    public double DurationS { get; set; }

    [JsonPropertyName("sample_rate")]
    public int SampleRate { get; set; }

    [JsonPropertyName("peak")]
    public double Peak { get; set; }

    [JsonPropertyName("size_bytes")]
    public long SizeBytes { get; set; }

    /// <summary>本次生成是否跑满 max_new_tokens 而没有生成 EOS（音频被截断）。</summary>
    [JsonPropertyName("truncated")]
    public bool Truncated { get; set; }

    /// <summary>生成的 codec 帧数（不含 EOS 帧）。</summary>
    [JsonPropertyName("frames")]
    public int Frames { get; set; }
}

/// <summary>流式合成吐出的一段 PCM（float32 mono）。</summary>
public sealed record AudioChunk(float[] Samples, int SampleRate)
{
    public int Count => Samples.Length;

    /// <summary>转换为 16-bit PCM 字节，供 WAV/HTTP 流式写入。</summary>
    public byte[] ToPcm16()
    {
        var bytes = new byte[Samples.Length * 2];
        for (int i = 0; i < Samples.Length; ++i)
        {
            float v = Samples[i];
            // NaN/Inf 来自声码器发散，转换到 short 是未定义行为，直接静音
            if (!float.IsFinite(v)) v = 0f;
            if (v > 1f) v = 1f; else if (v < -1f) v = -1f;
            short s = (short)(v < 0 ? v * 32768 : v * 32767);
            bytes[2 * i] = (byte)(s & 0xff);
            bytes[2 * i + 1] = (byte)((s >> 8) & 0xff);
        }
        return bytes;
    }
}

/// <summary>合成请求。temperature 为 0 表示 greedy（确定性，便于复现）。</summary>
public sealed class SynthesisRequest
{
    /// <summary>与上游 CLI 及 native C ABI 保持一致的最大帧数默认值。</summary>
    public const int DefaultMaxNewTokens = 2048;

    public string Text { get; set; } = "";
    public string Language { get; set; } = "Chinese";
    public string? Speaker { get; set; }
    public string? Instruct { get; set; }
    /// <summary>参考音频路径（voice clone）。仅 Base 模型支持。</summary>
    public string? RefAudio { get; set; }
    /// <summary>参考音频对应文本（ICL 模式必填；x-vector 模式可留空）。</summary>
    public string? RefText { get; set; }
    /// <summary>true 时启用 ICL ref_code 音色复刻（需 ref_audio + ref_text，且仅 Base 模型支持）；false（默认）为 x-vector 克隆。</summary>
    public bool IclMode { get; set; }
    /// <summary>固化的角色 prompt（.qprompt）；非空时跳过 ref_audio 的特征提取。</summary>
    public string? PromptFile { get; set; }
    public float Temperature { get; set; } = 0.9f;
    public int TopK { get; set; } = 50;
    public float TopP { get; set; } = 1.0f;
    public float RepetitionPenalty { get; set; } = 1.05f;
    public int MaxNewTokens { get; set; } = DefaultMaxNewTokens;
    public long Seed { get; set; } = 2026;
    /// <summary>前 N 帧禁止输出 EOS，缺省 2 与上游一致。</summary>
    public int MinNewTokens { get; set; } = 2;
    /// <summary>code predictor 独立采样参数；null 表示继承 talker 的同名参数。</summary>
    public bool? SubtalkerDoSample { get; set; }
    public int? SubtalkerTopK { get; set; }
    public float? SubtalkerTopP { get; set; }
    public float? SubtalkerTemperature { get; set; }
}

/// <summary>
/// 角色档案：把一次音色设计/复制固化为可复用条目。
/// 目录结构对齐上游 characters.py：characters/&lt;name&gt;/character.json +
/// reference.wav + prompt.qprompt（native 格式，对应上游 prompt.pt）+ candidates/。
/// 旧的扁平 characters/&lt;name&gt;.json 仍可读取，但没有 prompt。
/// </summary>
public sealed class CharacterProfile
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = "";

    [JsonPropertyName("instruct")]
    public string Instruct { get; set; } = "";

    [JsonPropertyName("language")]
    public string Language { get; set; } = "Chinese";

    [JsonPropertyName("model_key")]
    public string ModelKey { get; set; } = "voice_design";

    [JsonPropertyName("created_at")]
    public string CreatedAt { get; set; } = "";

    [JsonPropertyName("sample_text")]
    public string SampleText { get; set; } = "";

    [JsonPropertyName("sample_url")]
    public string SampleUrl { get; set; } = "";

    /// <summary>参考音频逐字稿（ICL 模式必需，合成时用于分词文本段）。</summary>
    [JsonPropertyName("ref_text")]
    public string RefText { get; set; } = "";

    /// <summary>角色目录内的参考音频文件名（相对角色目录）。</summary>
    [JsonPropertyName("reference_wav")]
    public string ReferenceWav { get; set; } = "";

    /// <summary>角色目录内固化的 prompt 文件名（相对角色目录）。</summary>
    [JsonPropertyName("prompt_file")]
    public string PromptFile { get; set; } = "";

    /// <summary>候选音频文件名列表（相对角色目录的 candidates/）。</summary>
    [JsonPropertyName("candidates")]
    public List<string> Candidates { get; set; } = new();

    /// <summary>来源：voice_design（设计生成）或 voice_clone（上传参考音频）。</summary>
    [JsonPropertyName("source")]
    public string Source { get; set; } = "voice_design";

    [JsonPropertyName("sample_rate")]
    public int SampleRate { get; set; } = 24000;

    /// <summary>是否已固化 prompt（磁盘上实际存在 .qprompt，可跳过特征提取）。</summary>
    [JsonIgnore]
    public bool HasPrompt => HasPromptCache;

    [JsonIgnore]
    public bool HasReference => !string.IsNullOrWhiteSpace(ReferenceWav);

    /// <summary>旧版扁平档案（characters/&lt;name&gt;.json），只有元数据，不可直接复用。</summary>
    [JsonIgnore]
    public bool IsLegacy { get; set; }

    /// <summary>是否可直接复用：有固化 prompt，或有参考音频可以现算。</summary>
    [JsonIgnore]
    public bool IsReusable => HasPrompt || HasReference;

    /// <summary>由 ListCharacters 扫描磁盘填充，避免元数据与实际文件不同步。</summary>
    [JsonIgnore]
    public bool HasPromptCache { get; set; }
}

/// <summary>模型目录与能力清单。</summary>
public sealed class CatalogInfo
{
    [JsonPropertyName("model_root")]
    public string ModelRoot { get; set; } = "";

    [JsonPropertyName("current_model")]
    public string CurrentModel { get; set; } = "";

    [JsonPropertyName("models")]
    public List<ModelEntry> Models { get; set; } = new();

    [JsonPropertyName("languages")]
    public List<NamedId> Languages { get; set; } = new();

    [JsonPropertyName("speakers")]
    public List<NamedId> Speakers { get; set; } = new();

    [JsonPropertyName("capabilities")]
    public Dictionary<string, bool> Capabilities { get; set; } = new();
}

/// <summary>一个可加载的模型。</summary>
public sealed class ModelEntry
{
    [JsonPropertyName("key")]
    public string Key { get; set; } = "";

    [JsonPropertyName("dir_name")]
    public string DirName { get; set; } = "";

    [JsonPropertyName("available")]
    public bool Available { get; set; }

    [JsonPropertyName("supports_speakers")]
    public bool SupportsSpeakers { get; set; }

    [JsonPropertyName("supports_instruct")]
    public bool SupportsInstruct { get; set; }
}

/// <summary>名称与 id（语言、预置音色）。</summary>
public sealed class NamedId
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = "";

    [JsonPropertyName("id")]
    public int Id { get; set; }
}
