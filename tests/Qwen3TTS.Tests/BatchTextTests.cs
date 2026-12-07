using Qwen3TTS.Core;
using NUnit.Framework;

namespace Qwen3TTS.Tests;

/// <summary>按行批量的拆分与编排，不加载模型。</summary>
[TestFixture]
public sealed class BatchTextTests
{
    [Test]
    public void Split_TrimsLinesAndIgnoresBlanks()
    {
        var lines = BatchText.Split("  第一句。  \r\n\r\n 第二句。 \n\n第三句。  ");

        Assert.That(lines, Is.EqualTo(new[] { "第一句。", "第二句。", "第三句。" }));
    }

    [Test]
    public void Split_EmptyTextReturnsEmpty()
    {
        Assert.That(BatchText.Split(null), Is.Empty);
        Assert.That(BatchText.Split("  \n \r\n "), Is.Empty);
    }

    [Test]
    public async Task GenerateAsync_CallsSynthesizerOncePerLineInOrder()
    {
        var seen = new List<string>();

        IReadOnlyList<AudioInfo> audios = await BatchText.GenerateAsync(
            "甲。\n乙。\n丙。",
            line =>
            {
                seen.Add(line);
                return Task.FromResult(new AudioInfo { Name = line, Url = "/audio/" + line });
            });

        Assert.That(seen, Is.EqualTo(new[] { "甲。", "乙。", "丙。" }));
        Assert.That(audios.Select(a => a.Name), Is.EqualTo(new[] { "甲。", "乙。", "丙。" }));
    }

    [Test]
    public void GenerateAsync_RejectsEmptyText()
    {
        Assert.ThrowsAsync<ArgumentException>(() =>
            BatchText.GenerateAsync(" \n ", _ => Task.FromResult(new AudioInfo())));
    }
}
