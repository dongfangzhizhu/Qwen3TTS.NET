using System.Text;
using System.Text.Json;
using Qwen3TTS.Core;
using NUnit.Framework;

namespace Qwen3TTS.Tests;

/// <summary>
/// 纯托管侧的单元测试：WAV 解析与配置序列化。
/// 不构造 Qwen3TtsClient，避免测试进程加载 3.8 GB 权重。
/// </summary>
[TestFixture]
public sealed class AudioAndConfigTests
{
    private static string WriteWav(string path, int sampleRate, short[] samples)
    {
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);
        int dataBytes = samples.Length * 2;
        writer.Write(Encoding.ASCII.GetBytes("RIFF"));
        writer.Write(36 + dataBytes);
        writer.Write(Encoding.ASCII.GetBytes("WAVE"));
        writer.Write(Encoding.ASCII.GetBytes("fmt "));
        writer.Write(16);
        writer.Write((short)1);          // PCM
        writer.Write((short)1);          // mono
        writer.Write(sampleRate);
        writer.Write(sampleRate * 2);
        writer.Write((short)2);
        writer.Write((short)16);
        writer.Write(Encoding.ASCII.GetBytes("data"));
        writer.Write(dataBytes);
        foreach (short sample in samples)
        {
            writer.Write(sample);
        }
        return path;
    }

    [Test]
    public void DescribeWav_ReadsDurationAndPeak()
    {
        string path = Path.Combine(Path.GetTempPath(), $"qtts_test_{Guid.NewGuid():N}.wav");
        try
        {
            // 24000 Hz 下 0.5 秒 = 12000 个采样；峰值取 0.5 满量程
            short[] samples = new short[12000];
            samples[0] = 16384;
            WriteWav(path, 24000, samples);

            AudioInfo info = Qwen3TtsClient.DescribeWav(path);

            Assert.That(info.SampleRate, Is.EqualTo(24000));
            Assert.That(info.DurationS, Is.EqualTo(0.5).Within(0.01));
            Assert.That(info.Peak, Is.EqualTo(0.5).Within(0.01));
            Assert.That(info.Url, Is.EqualTo("/audio/" + Path.GetFileName(path)));
            Assert.That(info.SizeBytes, Is.GreaterThan(44));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Test]
    public void DescribeWav_RejectsNonRiff()
    {
        string path = Path.Combine(Path.GetTempPath(), $"qtts_bad_{Guid.NewGuid():N}.wav");
        try
        {
            File.WriteAllBytes(path, Encoding.ASCII.GetBytes("not a wav file at all, definitely long enough"));
            Assert.Throws<InvalidDataException>(() => Qwen3TtsClient.DescribeWav(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Test]
    public void SynthesisRequest_UsesUpstreamDefaultMaxNewTokens()
    {
        var request = new SynthesisRequest();

        Assert.That(SynthesisRequest.DefaultMaxNewTokens, Is.EqualTo(2048));
        Assert.That(request.MaxNewTokens, Is.EqualTo(2048));
        Assert.That(request.MinNewTokens, Is.EqualTo(2));
        Assert.That(Qwen3TtsClient.BuildRequestJson(request), Does.Contain("\"min_new_tokens\":2"));
    }

    [Test]
    public void BuildRequestJson_OmitsSubtalkerParamsWhenNotSet()
    {
        string json = Qwen3TtsClient.BuildRequestJson(new SynthesisRequest { Text = "测试" });

        Assert.That(json, Does.Not.Contain("subtalker_"));
    }

    [Test]
    public void BuildRequestJson_EmitsSubtalkerParamsWhenSet()
    {
        var request = new SynthesisRequest
        {
            Text = "测试",
            SubtalkerDoSample = false,
            SubtalkerTopK = 7,
            SubtalkerTopP = 0.8f,
            SubtalkerTemperature = 1.2f,
        };

        string json = Qwen3TtsClient.BuildRequestJson(request);

        Assert.That(json, Does.Contain("\"subtalker_dosample\":false"));
        Assert.That(json, Does.Contain("\"subtalker_top_k\":7"));
        Assert.That(json, Does.Contain("\"subtalker_top_p\":0.8"));
        Assert.That(json, Does.Contain("\"subtalker_temperature\":1.2"));
    }

    [Test]
    public void BuildRequestJson_IclMode()
    {
        var plain = new SynthesisRequest { Text = "测试", RefAudio = "a.wav", RefText = "你好" };
        string plainJson = Qwen3TtsClient.BuildRequestJson(plain);
        Assert.That(plainJson, Does.Not.Contain("icl_mode"));  // 默认 x-vector 路线

        var icl = new SynthesisRequest
        {
            Text = "测试", RefAudio = "a.wav", RefText = "这是参考文本", IclMode = true
        };
        string iclJson = Qwen3TtsClient.BuildRequestJson(icl);
        Assert.That(iclJson, Does.Contain("\"icl_mode\":true"));
        // System.Text.Json 默认把非 ASCII 转义为 \uXXXX，因此只断言字段存在。
        Assert.That(iclJson, Does.Contain("\"ref_text\":"));
    }

    [Test]
    public void HostConfig_ToJsonCarriesEngineFields()
    {
        var config = new HostConfig
        {
            ModelRoot = "/models",
            ModelKey = "custom_voice",
            Device = 1,
        };

        string json = config.ToJson();

        Assert.That(json, Does.Contain("\"model_root\":\"/models\""));
        Assert.That(json, Does.Contain("\"model_key\":\"custom_voice\""));
        Assert.That(json, Does.Contain("\"device\":1"));
        Assert.That(json, Does.Contain("\"dtype\":\"bf16\""));
    }

    [Test]
    public void HostConfig_HonorsDtypeOverride()
    {
        var config = new HostConfig { ModelRoot = "/models", Dtype = "fp16" };

        Assert.That(config.ToJson(), Does.Contain("\"dtype\":\"fp16\""));
    }

    [Test]
    public void AudioChunk_ToPcm16_ClampsAndLittleEndian()
    {
        var chunk = new AudioChunk(new[] { 0f, 1f, -1f, 2f, -2f }, 24000);
        byte[] pcm = chunk.ToPcm16();

        Assert.That(pcm.Length, Is.EqualTo(10));
        Assert.That(BitConverter.ToInt16(pcm, 0), Is.EqualTo(0));
        Assert.That(BitConverter.ToInt16(pcm, 2), Is.EqualTo(32767));
        Assert.That(BitConverter.ToInt16(pcm, 4), Is.EqualTo(-32768));
        Assert.That(BitConverter.ToInt16(pcm, 6), Is.EqualTo(32767));
        Assert.That(BitConverter.ToInt16(pcm, 8), Is.EqualTo(-32768));
        Assert.That(chunk.Count, Is.EqualTo(5));
    }

    [Test]
    public void StreamingWavHeader_HasUnknownDataLength()
    {
        byte[] header = Qwen3TtsClient.StreamingWavHeader(24000);

        Assert.That(header.Length, Is.EqualTo(44));
        Assert.That(Encoding.ASCII.GetString(header, 0, 4), Is.EqualTo("RIFF"));
        Assert.That(Encoding.ASCII.GetString(header, 8, 4), Is.EqualTo("WAVE"));
        Assert.That(Encoding.ASCII.GetString(header, 36, 4), Is.EqualTo("data"));
        Assert.That(BitConverter.ToUInt32(header, 4), Is.EqualTo(uint.MaxValue));
        Assert.That(BitConverter.ToUInt32(header, 40), Is.EqualTo(uint.MaxValue));
        Assert.That(BitConverter.ToInt32(header, 24), Is.EqualTo(24000));
    }

    [Test]
    public void CharacterProfile_RoundTripsPromptMetadata()
    {
        var profile = new CharacterProfile
        {
            Name = "demo_narrator",
            Instruct = "清亮女声",
            Language = "Chinese",
            RefText = "你好，今天想和你分享一个小小的发现。",
            ReferenceWav = "reference.wav",
            PromptFile = "prompt.qprompt",
            Source = "voice_design",
            Candidates = new List<string> { "01.wav", "02.wav" },
            SampleRate = 24000,
            CreatedAt = "2026-12-07 12:00:00",
        };

        string json = JsonSerializer.Serialize(profile);
        Assert.That(json, Does.Contain("\"ref_text\""));
        Assert.That(json, Does.Contain("\"prompt_file\":\"prompt.qprompt\""));
        Assert.That(json, Does.Contain("\"reference_wav\":\"reference.wav\""));

        CharacterProfile? restored = JsonSerializer.Deserialize<CharacterProfile>(json);
        Assert.That(restored, Is.Not.Null);
        Assert.That(restored!.RefText, Is.EqualTo(profile.RefText));
        Assert.That(restored.PromptFile, Is.EqualTo("prompt.qprompt"));
        Assert.That(restored.Candidates.Count, Is.EqualTo(2));
        Assert.That(restored.HasPrompt, Is.False); // 未扫描磁盘前不应假装已固化
        restored.HasPromptCache = true;
        Assert.That(restored.HasPrompt, Is.True);
    }

    [Test]
    public void BuildRequestJson_IncludesPromptFile()
    {
        string json = Qwen3TtsClient.BuildRequestJson(new SynthesisRequest
        {
            Text = "测试",
            RefText = "参考文本",
            IclMode = true,
            PromptFile = @"D:\chars\demo\prompt.qprompt",
        });

        Assert.That(json, Does.Contain("\"prompt_file\""));
        Assert.That(json, Does.Contain("prompt.qprompt"));
        Assert.That(json, Does.Contain("\"icl_mode\":true"));
    }

    [Test]
    public void AudioChunk_ToPcm16_SilencesNonFiniteSamples()
    {
        // 声码器偶发数值发散会产生 NaN/Inf，直接转 short 是未定义行为，会变成爆音
        var chunk = new AudioChunk(new[] { float.NaN, float.PositiveInfinity,
                                           float.NegativeInfinity, 0.5f }, 24000);
        byte[] pcm = chunk.ToPcm16();

        Assert.That(BitConverter.ToInt16(pcm, 0), Is.EqualTo(0));
        Assert.That(BitConverter.ToInt16(pcm, 2), Is.EqualTo(0));
        Assert.That(BitConverter.ToInt16(pcm, 4), Is.EqualTo(0));
        Assert.That(BitConverter.ToInt16(pcm, 6), Is.EqualTo(16383));
    }

    [Test]
    public void CharacterProfile_IsReusable_NeedsPromptOrReference()
    {
        // 只存元数据的角色（音色设计早期实现）不能复用，前端据此提示
        var metaOnly = new CharacterProfile { Name = "only_meta", Instruct = "x" };
        Assert.That(metaOnly.IsReusable, Is.False);

        var withRef = new CharacterProfile { Name = "with_ref", ReferenceWav = "reference.wav" };
        Assert.That(withRef.IsReusable, Is.True);

        var withPrompt = new CharacterProfile { Name = "with_prompt", PromptFile = "prompt.qprompt" };
        withPrompt.HasPromptCache = true;
        Assert.That(withPrompt.IsReusable, Is.True);

        var legacy = new CharacterProfile { Name = "legacy" };
        legacy.IsLegacy = true;
        Assert.That(legacy.IsReusable, Is.False);
    }

    [Test]
    public void AudioInfo_DefaultsToNotTruncated()
    {
        // 未跑满 max_new_tokens 的常规结果不应被误报为截断
        var info = new AudioInfo { Name = "a.wav", DurationS = 2.0 };
        Assert.That(info.Truncated, Is.False);
        Assert.That(info.Frames, Is.EqualTo(0));
    }
}
