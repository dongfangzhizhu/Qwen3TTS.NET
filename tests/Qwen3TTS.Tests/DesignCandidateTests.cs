using Qwen3TTS.Core;
using NUnit.Framework;

namespace Qwen3TTS.Tests;

/// <summary>多候选音色设计的参数规则：不加载模型，纯参数验证。</summary>
[TestFixture]
public sealed class DesignCandidateTests
{
    private static SynthesisRequest Base() => new()
    {
        Text = "试听文本",
        Language = "Chinese",
        Instruct = "清亮女声",
        Temperature = 0.9f,
        TopK = 50,
        TopP = 1.0f,
        Seed = 2026,
    };

    [Test]
    public void Build_SingleCandidateKeepsRequestUnchanged()
    {
        var list = DesignCandidates.Build(Base(), 1);

        Assert.That(list, Has.Count.EqualTo(1));
        Assert.That(list[0].Temperature, Is.EqualTo(0.9f));
        Assert.That(list[0].TopP, Is.EqualTo(1.0f));
        Assert.That(list[0].Seed, Is.EqualTo(2026));
        Assert.That(list[0].Speaker, Is.Null);
    }

    [Test]
    public void Build_LaterCandidatesRelaxSamplingAndAdvanceSeed()
    {
        var list = DesignCandidates.Build(Base(), 3);

        Assert.That(list, Has.Count.EqualTo(3));
        Assert.That(list.Select(r => r.Seed), Is.EqualTo(new long[] { 2026, 2027, 2028 }));
        Assert.That(list[1].Temperature, Is.EqualTo(0.85f).Within(1e-6));
        Assert.That(list[1].TopP, Is.EqualTo(0.9f).Within(1e-6));
        Assert.That(list[2].Temperature, Is.EqualTo(1.0f).Within(1e-6));
        Assert.That(list[2].TopP, Is.EqualTo(0.95f).Within(1e-6));
        Assert.That(list[2].MaxNewTokens, Is.EqualTo(2048));
    }

    [Test]
    public async Task GenerateAsync_CallsSynthesizerOncePerCandidate()
    {
        var seen = new List<SynthesisRequest>();
        var baseRequest = Base();

        IReadOnlyList<AudioInfo> audios = await DesignCandidates.GenerateAsync(
            baseRequest, 3,
            req =>
            {
                seen.Add(req);
                return Task.FromResult(new AudioInfo { Name = $"c{seen.Count}", Url = $"/audio/c{seen.Count}" });
            });

        Assert.That(audios, Has.Count.EqualTo(3));
        Assert.That(seen, Has.Count.EqualTo(3));
        Assert.That(seen.Select(r => r.Seed), Is.EqualTo(new long[] { 2026, 2027, 2028 }));
        Assert.That(audios.Select(a => a.Name), Is.EqualTo(new[] { "c1", "c2", "c3" }));
    }

    [Test]
    public void Build_RejectsOutOfRangeCount()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => DesignCandidates.Build(Base(), 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => DesignCandidates.Build(Base(), 6));
    }
}
