using System.Globalization;
using System.Text.Json.Serialization;
using Qwen3TTS.Core;

namespace Qwen3TTS.Cli;

/// <summary>CLI 与 stdin serve 共用的命令参数。命令行用 --key value，serve 用 JSON 行。</summary>
public sealed class CliOptions
{
    [JsonPropertyName("command")]
    public string Command { get; set; } = "";

    [JsonPropertyName("text")]
    public string Text { get; set; } = "";

    [JsonPropertyName("language")]
    public string Language { get; set; } = "Chinese";

    [JsonPropertyName("speaker")]
    public string? Speaker { get; set; }

    [JsonPropertyName("instruct")]
    public string? Instruct { get; set; }

    [JsonPropertyName("refAudio")]
    public string? RefAudio { get; set; }

    [JsonPropertyName("refText")]
    public string? RefText { get; set; }

    [JsonPropertyName("iclMode")]
    public bool IclMode { get; set; }

    [JsonPropertyName("modelKey")]
    public string? ModelKey { get; set; }

    [JsonPropertyName("temperature")]
    public float Temperature { get; set; } = 0.9f;

    [JsonPropertyName("topK")]
    public int TopK { get; set; } = 50;

    [JsonPropertyName("topP")]
    public float TopP { get; set; } = 1.0f;

    [JsonPropertyName("repetitionPenalty")]
    public float RepetitionPenalty { get; set; } = 1.05f;

    [JsonPropertyName("maxNewTokens")]
    public int MaxNewTokens { get; set; } = SynthesisRequest.DefaultMaxNewTokens;

    [JsonPropertyName("minNewTokens")]
    public int MinNewTokens { get; set; } = 2;

    [JsonPropertyName("seed")]
    public long Seed { get; set; } = 2026;

    [JsonPropertyName("streaming")]
    public bool Streaming { get; set; }

    [JsonPropertyName("chunkSize")]
    public int ChunkSize { get; set; } = 8;

    [JsonPropertyName("context")]
    public int Context { get; set; } = 25;

    [JsonPropertyName("name")]
    public string? Name { get; set; }

    [JsonPropertyName("rebuild")]
    public bool Rebuild { get; set; }

    /// <summary>character --delete：删除角色档案（目录 + 旧扁平 json）。</summary>
    [JsonPropertyName("delete")]
    public bool Delete { get; set; }

    public static readonly string[] Commands =
        { "list", "tts", "custom", "design", "clone", "serve", "character", "speak" };

    public SynthesisRequest ToSynthesisRequest() => new()
    {
        Text = Text,
        Language = string.IsNullOrWhiteSpace(Language) ? "Chinese" : Language,
        Speaker = string.IsNullOrWhiteSpace(Speaker) ? null : Speaker,
        Instruct = string.IsNullOrWhiteSpace(Instruct) ? null : Instruct,
        RefAudio = string.IsNullOrWhiteSpace(RefAudio) ? null : RefAudio,
        RefText = string.IsNullOrWhiteSpace(RefText) ? null : RefText,
        IclMode = IclMode,
        Temperature = Temperature,
        TopK = TopK,
        TopP = TopP,
        RepetitionPenalty = RepetitionPenalty,
        MaxNewTokens = MaxNewTokens,
        MinNewTokens = MinNewTokens,
        Seed = Seed,
    };

    public static CliOptions ParseArgs(string[] args)
    {
        if (args.Length == 0)
        {
            throw new ArgumentException("缺少命令；可用命令: " + string.Join(", ", Commands));
        }
        var options = new CliOptions { Command = args[0].ToLowerInvariant() };
        if (!Commands.Contains(options.Command))
        {
            throw new ArgumentException($"未知命令 '{args[0]}'；可用命令: {string.Join(", ", Commands)}");
        }

        for (int i = 1; i < args.Length; ++i)
        {
            string token = args[i];
            if (!token.StartsWith("--", StringComparison.Ordinal))
            {
                throw new ArgumentException($"参数必须以 -- 开头: {token}");
            }
            string body = token.Substring(2);
            string key;
            string? value = null;
            int eq = body.IndexOf('=');
            if (eq >= 0)
            {
                key = body.Substring(0, eq);
                value = body.Substring(eq + 1);
            }
            else
            {
                key = body;
                // 布尔开关允许省略取值：--icl-mode 等价于 --icl-mode=true。
                if (key.Equals("icl-mode", StringComparison.OrdinalIgnoreCase) ||
                    key.Equals("iclMode", StringComparison.OrdinalIgnoreCase) ||
                    key.Equals("streaming", StringComparison.OrdinalIgnoreCase) ||
                    key.Equals("rebuild", StringComparison.OrdinalIgnoreCase) ||
                    key.Equals("delete", StringComparison.OrdinalIgnoreCase))
                {
                    value = (i + 1 < args.Length && !args[i + 1].StartsWith("--", StringComparison.Ordinal))
                        ? args[++i] : "true";
                }
                else
                {
                    if (i + 1 >= args.Length) throw new ArgumentException($"参数 --{key} 缺少取值");
                    value = args[++i];
                }
            }
            Apply(options, key, value);
        }
        return options;
    }

    public static CliOptions ParseServeLine(string line)
    {
        var options = System.Text.Json.JsonSerializer.Deserialize<CliOptions>(line,
            new System.Text.Json.JsonSerializerOptions { PropertyNameCaseInsensitive = true })
            ?? throw new ArgumentException("空请求");
        options.Command = options.Command.ToLowerInvariant();
        string[] serveCommands = { "list", "tts", "custom", "design", "clone", "character", "speak" };
        if (!serveCommands.Contains(options.Command))
        {
            throw new ArgumentException($"serve 不支持命令 '{options.Command}'；可用: {string.Join(", ", serveCommands)}");
        }
        return options;
    }

    private static void Apply(CliOptions o, string key, string value)
    {
        switch (key.ToLowerInvariant().Replace("-", ""))
        {
            case "text": o.Text = value; break;
            case "language": o.Language = value; break;
            case "speaker": o.Speaker = value; break;
            case "instruct": o.Instruct = value; break;
            case "refaudio": o.RefAudio = value; break;
            case "reftext": o.RefText = value; break;
            case "icl":
            case "iclmode": o.IclMode = ParseBool(key, value); break;
            case "model":
            case "modelkey": o.ModelKey = value; break;
            case "temperature": o.Temperature = ParseFloat(key, value); break;
            case "topk": o.TopK = ParseInt(key, value); break;
            case "topp": o.TopP = ParseFloat(key, value); break;
            case "repetitionpenalty": o.RepetitionPenalty = ParseFloat(key, value); break;
            case "maxnewtokens": o.MaxNewTokens = ParseInt(key, value); break;
            case "minnewtokens": o.MinNewTokens = ParseInt(key, value); break;
            case "seed": o.Seed = long.Parse(value, CultureInfo.InvariantCulture); break;
            case "streaming": o.Streaming = ParseBool(key, value); break;
            case "chunksize": o.ChunkSize = ParseInt(key, value); break;
            case "context": o.Context = ParseInt(key, value); break;
            case "name": o.Name = value; break;
            case "rebuild": o.Rebuild = ParseBool(key, value); break;
            case "delete": o.Delete = ParseBool(key, value); break;
            default: throw new ArgumentException($"未知参数 --{key}");
        }
    }

    private static bool ParseBool(string key, string value) =>
        bool.TryParse(value, out bool v)
            ? v : throw new ArgumentException($"--{key} 需要 true/false，收到 '{value}'");

    private static int ParseInt(string key, string value) =>
        int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v)
            ? v : throw new ArgumentException($"--{key} 需要整数，收到 '{value}'");

    private static float ParseFloat(string key, string value) =>
        float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out float v)
            ? v : throw new ArgumentException($"--{key} 需要数字，收到 '{value}'");
}
