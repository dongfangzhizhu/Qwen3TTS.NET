using Qwen3TTS.Cli;
using Qwen3TTS.Core;
using NUnit.Framework;

namespace Qwen3TTS.Tests;

/// <summary>CLI 参数与 stdin serve 协议解析，不加载模型。</summary>
[TestFixture]
public sealed class CliParserTests
{
    [Test]
    public void ParseArgs_SupportsSpaceAndEqualsForms()
    {
        var options = CliOptions.ParseArgs(new[]
        {
            "tts", "--text", "你好。", "--speaker=serena", "--max-new-tokens=300",
            "--temperature", "0.5", "--ref-audio", "C:\\tmp\\a.wav"
        });

        Assert.That(options.Command, Is.EqualTo("tts"));
        Assert.That(options.Text, Is.EqualTo("你好。"));
        Assert.That(options.Speaker, Is.EqualTo("serena"));
        Assert.That(options.MaxNewTokens, Is.EqualTo(300));
        Assert.That(options.Temperature, Is.EqualTo(0.5f));
        Assert.That(options.RefAudio, Is.EqualTo("C:\\tmp\\a.wav"));
    }

    [Test]
    public void ParseArgs_MapsToSynthesisRequest()
    {
        var options = CliOptions.ParseArgs(new[] { "clone", "--text", "你好", "--min-new-tokens", "8" });

        SynthesisRequest request = options.ToSynthesisRequest();
        Assert.That(request.Text, Is.EqualTo("你好"));
        Assert.That(request.MinNewTokens, Is.EqualTo(8));
        Assert.That(request.MaxNewTokens, Is.EqualTo(2048));
    }

    [Test]
    public void ParseArgs_RejectsUnknownCommandAndBadNumber()
    {
        Assert.Throws<ArgumentException>(() => CliOptions.ParseArgs(new[] { "nope" }));
        Assert.Throws<ArgumentException>(() => CliOptions.ParseArgs(new[] { "tts", "--top-k", "abc" }));
        Assert.Throws<ArgumentException>(() => CliOptions.ParseArgs(new[] { "tts", "--unknown", "1" }));
    }

    [Test]
    public void ParseServeLine_AcceptsCamelCaseJson()
    {
        var options = CliOptions.ParseServeLine(
            "{\"command\":\"design\",\"text\":\"试听\",\"instruct\":\"女声\",\"topK\":12,\"seed\":7}");

        Assert.That(options.Command, Is.EqualTo("design"));
        Assert.That(options.Instruct, Is.EqualTo("女声"));
        Assert.That(options.TopK, Is.EqualTo(12));
        Assert.That(options.Seed, Is.EqualTo(7));
    }

    [Test]
    public void ParseArgs_IclModeSwitch()
    {
        var bare = CliOptions.ParseArgs(new[]
        {
            "clone", "--text", "你好", "--ref-audio", "a.wav", "--ref-text", "参考", "--icl-mode"
        });
        Assert.That(bare.IclMode, Is.True);
        Assert.That(bare.ToSynthesisRequest().IclMode, Is.True);

        var off = CliOptions.ParseArgs(new[] { "clone", "--text", "你好", "--icl-mode=false" });
        Assert.That(off.IclMode, Is.False);
    }

    [Test]
    public void ParseServeLine_AcceptsIclMode()
    {
        var options = CliOptions.ParseServeLine(
            "{\"command\":\"clone\",\"text\":\"你好\",\"iclMode\":true,\"refText\":\"参考\"}");

        Assert.That(options.IclMode, Is.True);
        Assert.That(options.ToSynthesisRequest().IclMode, Is.True);
    }

    [Test]
    public void ParseServeLine_RejectsServeCommand()
    {
        Assert.Throws<ArgumentException>(() => CliOptions.ParseServeLine("{\"command\":\"serve\"}"));
    }

    [Test]
    public void ParseArgs_StreamingOptions()
    {
        var bare = CliOptions.ParseArgs(new[] { "tts", "--text", "你好", "--streaming" });
        Assert.That(bare.Streaming, Is.True);
        Assert.That(bare.ChunkSize, Is.EqualTo(8));
        Assert.That(bare.Context, Is.EqualTo(25));

        var explicitValues = CliOptions.ParseArgs(new[]
        {
            "tts", "--text", "你好", "--streaming=false", "--chunk-size", "16", "--context", "40"
        });
        Assert.That(explicitValues.Streaming, Is.False);
        Assert.That(explicitValues.ChunkSize, Is.EqualTo(16));
        Assert.That(explicitValues.Context, Is.EqualTo(40));
    }

    [Test]
    public void ParseServeLine_AcceptsStreamingOptions()
    {
        var options = CliOptions.ParseServeLine(
            "{\"command\":\"tts\",\"text\":\"你好\",\"streaming\":true,\"chunkSize\":4,\"context\":10}");
        Assert.That(options.Streaming, Is.True);
        Assert.That(options.ChunkSize, Is.EqualTo(4));
        Assert.That(options.Context, Is.EqualTo(10));
    }
}
