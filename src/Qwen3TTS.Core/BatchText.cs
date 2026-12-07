namespace Qwen3TTS.Core;

/// <summary>按行拆分文本：空行忽略，逐行 trim；与 Studio WebUI 的批量语义一致。</summary>
public static class BatchText
{
    public static IReadOnlyList<string> Split(string? text)
    {
        if (string.IsNullOrWhiteSpace(text)) return Array.Empty<string>();
        return text.Replace("\r\n", "\n").Replace('\r', '\n')
            .Split('\n')
            .Select(line => line.Trim())
            .Where(line => line.Length > 0)
            .ToList();
    }

    /// <summary>顺序调用合成器（引擎本身串行），返回与输入行一一对应的音频。</summary>
    public static async Task<IReadOnlyList<AudioInfo>> GenerateAsync(
        string? text,
        Func<string, Task<AudioInfo>> synthesizeAsync)
    {
        if (synthesizeAsync is null) throw new ArgumentNullException(nameof(synthesizeAsync));
        IReadOnlyList<string> lines = Split(text);
        if (lines.Count == 0) throw new ArgumentException("文本为空或只有空行", nameof(text));
        var audios = new List<AudioInfo>(lines.Count);
        foreach (string line in lines)
        {
            audios.Add(await synthesizeAsync(line).ConfigureAwait(false));
        }
        return audios;
    }
}
