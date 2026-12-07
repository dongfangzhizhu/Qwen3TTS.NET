using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Threading.Channels;
using System.Text.Json.Nodes;
using Qwen3TTS.Native;

namespace Qwen3TTS.Core;

/// <summary>
/// Qwen3TTS 业务门面：模型生命周期、合成请求编解码、音频落盘、角色档案。
/// GPU 是串行的，所有合成/切换操作由单把信号量保护。
/// </summary>
public sealed class Qwen3TtsClient : IDisposable
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
    };

    /// <summary>model_key 与官方目录名、能力位。</summary>
    private static readonly ModelEntry[] s_knownModels =
    {
        new() { Key = "custom_voice", DirName = "Qwen3-TTS-12Hz-1.7B-CustomVoice", SupportsSpeakers = true, SupportsInstruct = true },
        new() { Key = "voice_design", DirName = "Qwen3-TTS-12Hz-1.7B-VoiceDesign", SupportsSpeakers = false, SupportsInstruct = true },
        new() { Key = "base", DirName = "Qwen3-TTS-12Hz-1.7B-Base", SupportsSpeakers = false, SupportsInstruct = false },
        new() { Key = "base_small", DirName = "Qwen3-TTS-12Hz-0.6B-Base", SupportsSpeakers = false, SupportsInstruct = false },
        new() { Key = "custom_voice_small", DirName = "Qwen3-TTS-12Hz-0.6B-CustomVoice", SupportsSpeakers = true, SupportsInstruct = true },
    };

    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly HostConfig _config;
    private NativeHost _host;
    private string _modelKey;
    private bool _disposed;

    public Qwen3TtsClient(HostConfig? config = null)
    {
        _config = config ?? HostConfig.AutoDetect();
        Directory.CreateDirectory(_config.OutputRoot);
        Directory.CreateDirectory(CharacterDir);
        Directory.CreateDirectory(AudioDir);
        _modelKey = _config.ModelKey;
        _host = new NativeHost(_config.ToJson(), _config.CudaBin);
    }

    /// <summary>引擎版本 JSON（触发 native 库加载）。</summary>
    public static string Version => NativeHost.GetVersion();

    public HostConfig Config => _config;
    public string CurrentModel => _modelKey;
    public string CharacterDir => Path.Combine(_config.OutputRoot, "characters");
    public string AudioDir => Path.Combine(_config.OutputRoot, "audio");

    /// <summary>诊断信息。</summary>
    public async Task<DoctorInfo> DoctorAsync()
    {
        await _gate.WaitAsync().ConfigureAwait(false);
        try
        {
            string raw = _host.Doctor();
            return JsonSerializer.Deserialize<DoctorInfo>(raw, JsonOptions)
                   ?? throw new InvalidOperationException("诊断返回无法解析: " + raw);
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>切换模型（会销毁并重建引擎，首次约需数秒）。</summary>
    public async Task<string> SwitchModelAsync(string modelKey)
    {
        await _gate.WaitAsync().ConfigureAwait(false);
        try
        {
            SwitchModelLocked(modelKey);
            return _modelKey;
        }
        finally
        {
            _gate.Release();
        }
    }

    private void SwitchModelLocked(string modelKey)
    {
        if (string.Equals(modelKey, _modelKey, StringComparison.OrdinalIgnoreCase))
        {
            return;
        }

        ModelEntry entry = s_knownModels.FirstOrDefault(m => m.Key == modelKey)
            ?? throw new ArgumentException($"未知模型: {modelKey}", nameof(modelKey));
        string dir = Path.Combine(_config.ModelRoot, entry.DirName);
        if (!Directory.Exists(dir))
        {
            throw new DirectoryNotFoundException($"模型目录不存在: {dir}");
        }

        var cfg = new HostConfig
        {
            ModelRoot = _config.ModelRoot,
            ModelKey = modelKey,
            Device = _config.Device,
            OutputRoot = _config.OutputRoot,
            CudaBin = _config.CudaBin,
        };

        NativeHost next = new(cfg.ToJson(), _config.CudaBin);
        NativeHost old = _host;
        _host = next;
        _modelKey = modelKey;
        old.Dispose();
    }

    /// <summary>合成语音。requiredModel 非空时会先确保该模型已加载。</summary>
    public async Task<AudioInfo> SynthesizeAsync(SynthesisRequest request, string? requiredModel = null)
    {
        if (string.IsNullOrWhiteSpace(request.Text))
        {
            throw new ArgumentException("text 不能为空", nameof(request));
        }

        await _gate.WaitAsync().ConfigureAwait(false);
        try
        {
            if (!string.IsNullOrWhiteSpace(requiredModel))
            {
                SwitchModelLocked(requiredModel);
            }

            string path = Path.Combine(AudioDir, $"{DateTime.Now:yyyyMMdd_HHmmss_fff}_{Guid.NewGuid():N}.wav");
            string requestJson = BuildRequestJson(request);
            int rc = _host.Synthesize(requestJson, path);
            if (rc != 0)
            {
                throw new InvalidOperationException($"合成失败 (rc={rc}): {NativeHost.LastError()}");
            }
            if (!File.Exists(path))
            {
                throw new InvalidOperationException("合成返回成功但未生成音频文件");
            }
            return DescribeWav(path);
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>
    /// 流式合成：native 每生成 chunkSize 帧即吐出一段 PCM，通过 IAsyncEnumerable 逐块交付。
    /// 引擎仍由单把信号量串行化；native 调用在线程池上运行，回调经无界 Channel 转交。
    /// </summary>
    public async IAsyncEnumerable<AudioChunk> SynthesizeStreamAsync(
        SynthesisRequest request,
        int chunkSize = 8,
        int context = 25,
        string? requiredModel = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(request.Text))
        {
            throw new ArgumentException("text 不能为空", nameof(request));
        }
        if (chunkSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(chunkSize), "chunkSize 必须为正数");
        }
        if (context < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(context), "context 不能为负数");
        }

        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        Task<int>? nativeTask = null;
        try
        {
            if (!string.IsNullOrWhiteSpace(requiredModel))
            {
                SwitchModelLocked(requiredModel);
            }

            string requestJson = BuildRequestJson(request);
            Channel<AudioChunk> channel = Channel.CreateUnbounded<AudioChunk>();
            nativeTask = Task.Run(() => _host.SynthesizeStream(
                requestJson, chunkSize, context,
                (samples, sampleRate) =>
                {
                    if (cancellationToken.IsCancellationRequested) return false;
                    return channel.Writer.TryWrite(new AudioChunk(samples, sampleRate));
                }), CancellationToken.None);

            // native 结束后关闭 channel，使枚举正常终止；失败则把异常带给消费者。
            _ = CompleteChannelAsync(nativeTask, channel.Writer);

            await foreach (AudioChunk chunk in channel.Reader.ReadAllAsync(cancellationToken)
                               .ConfigureAwait(false))
            {
                yield return chunk;
            }

            int rc = await nativeTask.ConfigureAwait(false);
            if (rc != 0)
            {
                throw new InvalidOperationException($"流式合成失败 (rc={rc}): {NativeHost.LastError()}");
            }
        }
        finally
        {
            if (nativeTask is not null)
            {
                try { await nativeTask.ConfigureAwait(false); } catch { /* 异常已由 channel 传播 */ }
            }
            _gate.Release();
        }
    }

    private static async Task CompleteChannelAsync(Task<int> task, ChannelWriter<AudioChunk> writer)
    {
        try
        {
            int rc = await task.ConfigureAwait(false);
            if (rc != 0)
            {
                writer.TryComplete(new InvalidOperationException(
                    $"流式合成失败 (rc={rc}): {NativeHost.LastError()}"));
            }
            else
            {
                writer.TryComplete();
            }
        }
        catch (Exception exc)
        {
            writer.TryComplete(exc);
        }
    }

    /// <summary>把流式块落盘为 16-bit PCM WAV（CLI 与需要文件的调用方使用）。</summary>
    public static async Task<AudioInfo> SaveStreamAsync(string path,
                                                        IAsyncEnumerable<AudioChunk> chunks)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        long dataBytes = 0;
        int sampleRate = 24000;
        using (var fs = File.Create(path))
        {
            fs.Write(new byte[44], 0, 44); // 预留 RIFF 头，收齐后回写
            await foreach (AudioChunk chunk in chunks.ConfigureAwait(false))
            {
                byte[] pcm = chunk.ToPcm16();
                fs.Write(pcm, 0, pcm.Length);
                dataBytes += pcm.Length;
                sampleRate = chunk.SampleRate;
            }
            // 回写 RIFF 头（长度只有全部块收齐后才知道）。
            byte[] header = BuildWavHeader(dataBytes, sampleRate);
            fs.Position = 0;
            await fs.WriteAsync(header, 0, header.Length).ConfigureAwait(false);
        }
        return DescribeWav(path); // 必须先关闭写入流再读取
    }

    /// <summary>流式 WAV 头：RIFF / data 长度均填 0xFFFFFFFF（未知长度约定），
    /// 便于浏览器边下载边播放，无需预知总时长。</summary>
    public static byte[] StreamingWavHeader(int sampleRate)
    {
        using var ms = new MemoryStream();
        using var w = new BinaryWriter(ms);
        w.Write(new[] { 'R', 'I', 'F', 'F' });
        w.Write(uint.MaxValue);
        w.Write(new[] { 'W', 'A', 'V', 'E' });
        w.Write(new[] { 'f', 'm', 't', ' ' });
        w.Write(16);
        w.Write((ushort)1);     // PCM
        w.Write((ushort)1);     // mono
        w.Write(sampleRate);
        w.Write(sampleRate * 2);
        w.Write((ushort)2);     // block align
        w.Write((ushort)16);    // bits per sample
        w.Write(new[] { 'd', 'a', 't', 'a' });
        w.Write(uint.MaxValue);
        w.Flush();
        return ms.ToArray();
    }

    private static byte[] BuildWavHeader(long dataBytes, int sampleRate)
    {
        using var ms = new MemoryStream();
        using var w = new BinaryWriter(ms);
        w.Write(new[] { 'R', 'I', 'F', 'F' });
        w.Write((uint)(36 + dataBytes));
        w.Write(new[] { 'W', 'A', 'V', 'E' });
        w.Write(new[] { 'f', 'm', 't', ' ' });
        w.Write(16);            // fmt chunk size
        w.Write((ushort)1);     // PCM
        w.Write((ushort)1);     // mono
        w.Write(sampleRate);
        w.Write(sampleRate * 2);
        w.Write((ushort)2);     // block align
        w.Write((ushort)16);    // bits per sample
        w.Write(new[] { 'd', 'a', 't', 'a' });
        w.Write((uint)dataBytes);
        w.Flush();
        return ms.ToArray();
    }

    internal static string BuildRequestJson(SynthesisRequest request)
    {
        var payload = new JsonObject
        {
            ["text"] = request.Text,
            ["language"] = string.IsNullOrWhiteSpace(request.Language) ? "Chinese" : request.Language,
            ["temperature"] = request.Temperature,
            ["top_k"] = request.TopK,
            ["top_p"] = request.TopP,
            ["repetition_penalty"] = request.RepetitionPenalty,
            ["max_new_tokens"] = request.MaxNewTokens,
            ["min_new_tokens"] = request.MinNewTokens,
            ["seed"] = request.Seed,
        };
        if (!string.IsNullOrWhiteSpace(request.Speaker))
        {
            payload["speaker"] = request.Speaker;
        }
        if (!string.IsNullOrWhiteSpace(request.Instruct))
        {
            payload["instruct"] = request.Instruct;
        }
        if (!string.IsNullOrWhiteSpace(request.RefAudio))
        {
            payload["ref_audio"] = request.RefAudio;
        }
        if (!string.IsNullOrWhiteSpace(request.RefText))
        {
            payload["ref_text"] = request.RefText;
        }
        if (request.IclMode)
        {
            payload["icl_mode"] = true;
        }
        if (request.SubtalkerDoSample.HasValue)
        {
            payload["subtalker_dosample"] = request.SubtalkerDoSample.Value;
        }
        if (request.SubtalkerTopK.HasValue)
        {
            payload["subtalker_top_k"] = request.SubtalkerTopK.Value;
        }
        if (request.SubtalkerTopP.HasValue)
        {
            payload["subtalker_top_p"] = request.SubtalkerTopP.Value;
        }
        if (request.SubtalkerTemperature.HasValue)
        {
            payload["subtalker_temperature"] = request.SubtalkerTemperature.Value;
        }
        return payload.ToJsonString();
    }

    /// <summary>模型清单、可用语言与预置音色。</summary>
    public CatalogInfo Catalog()
    {
        var models = new List<ModelEntry>();
        foreach (ModelEntry known in s_knownModels)
        {
            bool exists = Directory.Exists(Path.Combine(_config.ModelRoot, known.DirName));
            models.Add(new ModelEntry
            {
                Key = known.Key,
                DirName = known.DirName,
                Available = exists,
                SupportsSpeakers = known.SupportsSpeakers,
                SupportsInstruct = known.SupportsInstruct,
            });
        }

        var catalog = new CatalogInfo
        {
            ModelRoot = _config.ModelRoot,
            CurrentModel = _modelKey,
            Models = models,
            Capabilities = new Dictionary<string, bool>
            {
                ["custom_voice"] = models.Any(m => m.Key == "custom_voice" && m.Available),
                ["voice_design"] = models.Any(m => m.Key == "voice_design" && m.Available),
                ["reuse_voice"] = true,
                // 复制音色走 Base 模型的 speaker encoder（ECAPA-TDNN → 2048 维 x-vector）。
                // 0.6B / 1.7B 的 Base 权重都带这套张量，缺 Base 时才置 false。
                ["clone"] = models.Any(m => m.Key == "base" && m.Available),
            },
        };

        // 语言表与预置音色表来自 config.json。
        // 预置音色只在 CustomVoice 权重里存在，因此优先从该目录读取，避免切换模型后前端列表变空。
        ModelEntry? current = models.FirstOrDefault(m => m.Key == _modelKey);
        ModelEntry? speakerSource = models.FirstOrDefault(m => m.Key == "custom_voice" && m.Available)
                                    ?? current;
        if (current is not null)
        {
            ReadTalkerTables(Path.Combine(_config.ModelRoot, current.DirName, "config.json"),
                             catalog.Languages, catalog.Speakers);
        }
        if (speakerSource is not null && !string.Equals(speakerSource.Key, current?.Key, StringComparison.Ordinal))
        {
            ReadTalkerTables(Path.Combine(_config.ModelRoot, speakerSource.DirName, "config.json"),
                             catalog.Languages, catalog.Speakers);
        }

        catalog.Languages = catalog.Languages.GroupBy(l => l.Name).Select(g => g.First())
            .OrderBy(l => l.Name).ToList();
        catalog.Speakers = catalog.Speakers.GroupBy(s => s.Name).Select(g => g.First())
            .OrderBy(s => s.Name).ToList();
        return catalog;
    }

    /// <summary>读取 talker_config 下的语言表与预置音色表（缺失时保持为空，不影响目录接口）。</summary>
    private static void ReadTalkerTables(string configPath, List<NamedId> languages, List<NamedId> speakers)
    {
        if (!File.Exists(configPath))
        {
            return;
        }
        try
        {
            using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(configPath));
            if (!doc.RootElement.TryGetProperty("talker_config", out JsonElement talker))
            {
                return;
            }
            if (talker.TryGetProperty("codec_language_id", out JsonElement langs)
                && langs.ValueKind == JsonValueKind.Object)
            {
                foreach (JsonProperty lang in langs.EnumerateObject())
                {
                    languages.Add(new NamedId { Name = lang.Name, Id = lang.Value.GetInt32() });
                }
            }
            if (talker.TryGetProperty("spk_id", out JsonElement spks)
                && spks.ValueKind == JsonValueKind.Object)
            {
                foreach (JsonProperty spk in spks.EnumerateObject())
                {
                    speakers.Add(new NamedId { Name = spk.Name, Id = spk.Value.GetInt32() });
                }
            }
        }
        catch (JsonException)
        {
            // 配置异常不影响目录接口，前端会退化为静态列表
        }
        catch (InvalidOperationException)
        {
            // 字段类型异常（例如 id 不是数字）同样忽略
        }
    }

    // ------------------------------------------------------------ 角色档案
    public IReadOnlyList<CharacterProfile> ListCharacters()
    {
        var list = new List<CharacterProfile>();
        if (!Directory.Exists(CharacterDir))
        {
            return list;
        }
        foreach (string file in Directory.EnumerateFiles(CharacterDir, "*.json"))
        {
            try
            {
                CharacterProfile? profile = JsonSerializer.Deserialize<CharacterProfile>(
                    File.ReadAllText(file, Encoding.UTF8), JsonOptions);
                if (profile is not null)
                {
                    list.Add(profile);
                }
            }
            catch (JsonException)
            {
                // 跳过损坏的档案
            }
        }
        return list.OrderByDescending(c => c.CreatedAt).ToList();
    }

    public CharacterProfile SaveCharacter(CharacterProfile profile)
    {
        if (string.IsNullOrWhiteSpace(profile.Name))
        {
            throw new ArgumentException("角色名不能为空");
        }
        string safe = string.Concat(profile.Name.Where(ch => !Path.GetInvalidFileNameChars().Contains(ch))).Trim();
        if (safe.Length == 0)
        {
            throw new ArgumentException("角色名不含有效字符");
        }
        profile.Name = safe;
        profile.CreatedAt = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss");
        string file = Path.Combine(CharacterDir, safe + ".json");
        File.WriteAllText(file, JsonSerializer.Serialize(profile, new JsonSerializerOptions { WriteIndented = true }),
            Encoding.UTF8);
        return profile;
    }

    public bool DeleteCharacter(string name)
    {
        string safe = string.Concat(name.Where(ch => !Path.GetInvalidFileNameChars().Contains(ch))).Trim();
        string file = Path.Combine(CharacterDir, safe + ".json");
        if (!File.Exists(file))
        {
            return false;
        }
        File.Delete(file);
        return true;
    }

    // ------------------------------------------------------------ 音频工具
    /// <summary>解析 16-bit PCM WAV 的时长、采样率与峰值。</summary>
    public static AudioInfo DescribeWav(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        if (bytes.Length < 44 || bytes[0] != 'R' || bytes[1] != 'I' || bytes[8] != 'W')
        {
            throw new InvalidDataException("不是合法的 RIFF/WAVE 文件");
        }

        int channels = 0;
        int sampleRate = 0;
        int bitsPerSample = 0;
        int dataOffset = -1;
        int dataBytes = 0;

        int offset = 12;
        while (offset + 8 <= bytes.Length)
        {
            string id = System.Text.Encoding.ASCII.GetString(bytes, offset, 4);
            int size = BitConverter.ToInt32(bytes, offset + 4);
            int body = offset + 8;
            if (size < 0 || body + size > bytes.Length)
            {
                size = bytes.Length - body;
            }

            if (id == "fmt " && size >= 16)
            {
                channels = BitConverter.ToInt16(bytes, body + 2);
                sampleRate = BitConverter.ToInt32(bytes, body + 4);
                bitsPerSample = BitConverter.ToInt16(bytes, body + 14);
            }
            else if (id == "data")
            {
                dataOffset = body;
                dataBytes = size;
                break;
            }

            offset = body + size + (size & 1);
        }

        if (dataOffset < 0 || channels < 1 || bitsPerSample != 16)
        {
            throw new InvalidDataException($"暂不支持 {bitsPerSample} bit / {channels} 声道");
        }

        int frameBytes = 2 * channels;
        int frames = dataBytes / frameBytes;

        double peak = 0;
        for (int i = dataOffset; i + 1 < dataOffset + dataBytes; i += 2)
        {
            short sample = BitConverter.ToInt16(bytes, i);
            double value = Math.Abs(sample / 32768.0);
            if (value > peak)
            {
                peak = value;
            }
        }

        string name = Path.GetFileName(path);
        return new AudioInfo
        {
            Path = path,
            Name = name,
            Url = "/audio/" + name,
            SampleRate = sampleRate,
            DurationS = sampleRate > 0 ? Math.Round((double)frames / sampleRate, 3) : 0,
            Peak = Math.Round(peak, 4),
            SizeBytes = bytes.Length,
        };
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _host.Dispose();
        _gate.Dispose();
        _disposed = true;
    }
}
