namespace Qwen3TTS.Core;

/// <summary>
/// VoiceDesign 多候选参数生成：对齐 Studio WebUI 的做法——第一条用请求默认参数，
/// 后续候选放宽 temperature/top_p 并换 seed，便于人工试听挑选。
/// </summary>
public static class DesignCandidates
{
    public const int MaxCount = 5;

    public static IReadOnlyList<SynthesisRequest> Build(SynthesisRequest baseRequest, int count)
    {
        if (baseRequest is null) throw new ArgumentNullException(nameof(baseRequest));
        if (count < 1 || count > MaxCount)
        {
            throw new ArgumentOutOfRangeException(nameof(count), $"候选数量必须在 1..{MaxCount} 之间");
        }

        var result = new List<SynthesisRequest>(count);
        for (int i = 0; i < count; ++i)
        {
            var req = new SynthesisRequest
            {
                Text = baseRequest.Text,
                Language = baseRequest.Language,
                Instruct = baseRequest.Instruct,
                Speaker = null,
                Temperature = baseRequest.Temperature,
                TopK = baseRequest.TopK,
                TopP = baseRequest.TopP,
                RepetitionPenalty = baseRequest.RepetitionPenalty,
                MaxNewTokens = baseRequest.MaxNewTokens,
                MinNewTokens = baseRequest.MinNewTokens,
                Seed = baseRequest.Seed + i,
                SubtalkerDoSample = baseRequest.SubtalkerDoSample,
                SubtalkerTopK = baseRequest.SubtalkerTopK,
                SubtalkerTopP = baseRequest.SubtalkerTopP,
                SubtalkerTemperature = baseRequest.SubtalkerTemperature,
            };
            if (i > 0)
            {
                req.Temperature = Math.Min(0.7f + 0.15f * i, 1.2f);
                req.TopP = Math.Min(0.85f + 0.05f * i, 0.98f);
            }
            result.Add(req);
        }
        return result;
    }

    /// <summary>按候选逐条调用合成器；合成器由调用方提供（Web 层传入真实客户端），
     /// 便于在没有 GPU 的测试进程里严格验证编排与参数。</summary>
    public static async Task<IReadOnlyList<AudioInfo>> GenerateAsync(
        SynthesisRequest baseRequest,
        int count,
        Func<SynthesisRequest, Task<AudioInfo>> synthesizeAsync)
    {
        if (synthesizeAsync is null) throw new ArgumentNullException(nameof(synthesizeAsync));
        IReadOnlyList<SynthesisRequest> requests = Build(baseRequest, count);
        var audios = new List<AudioInfo>(requests.Count);
        foreach (SynthesisRequest request in requests)
        {
            audios.Add(await synthesizeAsync(request).ConfigureAwait(false));
        }
        return audios;
    }
}
