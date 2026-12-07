using System.Text.Json;

namespace Qwen3TTS.Core;

/// <summary>
/// 引擎配置。model_root 指向包含 Qwen3-TTS-12Hz-* 子目录的模型根目录，
/// model_key 决定加载哪套权重。所有项均可由环境变量覆盖。
/// </summary>
public sealed class HostConfig
{
    /// <summary>模型根目录（含 Qwen3-TTS-12Hz-1.7B-CustomVoice 等子目录）。</summary>
    public string ModelRoot { get; set; } = "";

    /// <summary>base | custom_voice | voice_design | base_small | custom_voice_small</summary>
    public string ModelKey { get; set; } = "custom_voice";

    /// <summary>CUDA 设备序号。</summary>
    public int Device { get; set; }

    /// <summary>权重驻留精度：bf16（默认）/ fp16 / fp32；计算始终 FP32。</summary>
    public string Dtype { get; set; } = "bf16";

    /// <summary>生成音频与角色档案的落盘目录。</summary>
    public string OutputRoot { get; set; } = "";

    /// <summary>CUDA 运行时 DLL 目录（Windows 下用于预加载 cublas）。</summary>
    public string CudaBin { get; set; } = "";

    /// <summary>传给 qtts_create 的 JSON。</summary>
    public string ToJson()
    {
        var payload = new Dictionary<string, object?>
        {
            ["model_root"] = ModelRoot,
            ["model_key"] = ModelKey,
            ["device"] = Device,
            ["dtype"] = string.IsNullOrWhiteSpace(Dtype) ? "bf16" : Dtype,
        };
        return JsonSerializer.Serialize(payload);
    }

    /// <summary>
    /// 自动探测：环境变量优先，其次从程序集位置向上寻找
    /// &lt;workspace&gt;/Faster-Qwen3-tts/models。
    /// </summary>
    public static HostConfig AutoDetect(string? workspaceRoot = null)
    {
        string? modelRoot = Environment.GetEnvironmentVariable("QWEN3TTS_MODEL_ROOT");
        if (string.IsNullOrWhiteSpace(modelRoot))
        {
            modelRoot = FindModelRoot(workspaceRoot);
        }
        if (string.IsNullOrWhiteSpace(modelRoot))
        {
            throw new InvalidOperationException(
                "未找到模型目录。请设置环境变量 QWEN3TTS_MODEL_ROOT 指向包含 Qwen3-TTS-12Hz-* 的目录。");
        }

        string outputRoot = Environment.GetEnvironmentVariable("QWEN3TTS_OUTPUT") ?? "";
        if (string.IsNullOrWhiteSpace(outputRoot))
        {
            string workspace = FindWorkspaceRoot() ?? Directory.GetCurrentDirectory();
            outputRoot = Path.Combine(workspace, "Qwen3TTS.NET", "artifacts", "output");
        }

        int device = 0;
        string? deviceEnv = Environment.GetEnvironmentVariable("QWEN3TTS_DEVICE");
        if (!string.IsNullOrWhiteSpace(deviceEnv) && int.TryParse(deviceEnv, out int parsed))
        {
            device = parsed;
        }

        return new HostConfig
        {
            ModelRoot = Path.GetFullPath(modelRoot.Replace('\\', '/')),
            ModelKey = Environment.GetEnvironmentVariable("QWEN3TTS_MODEL_KEY") ?? "custom_voice",
            Device = device,
            Dtype = Environment.GetEnvironmentVariable("QWEN3TTS_DTYPE") ?? "bf16",
            OutputRoot = Path.GetFullPath(outputRoot),
            CudaBin = Environment.GetEnvironmentVariable("QWEN3TTS_CUDA_BIN") ?? "",
        };
    }

    private static string? FindModelRoot(string? workspaceRoot)
    {
        if (!string.IsNullOrWhiteSpace(workspaceRoot))
        {
            string direct = Path.Combine(workspaceRoot, "Faster-Qwen3-tts", "models");
            if (Directory.Exists(direct))
            {
                return direct;
            }
        }

        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        for (int i = 0; i < 10 && dir != null; i++, dir = dir.Parent)
        {
            string candidate = Path.Combine(dir.FullName, "Faster-Qwen3-tts", "models");
            if (Directory.Exists(candidate))
            {
                return candidate;
            }
            // 模型就在当前目录下（例如直接部署到模型目录旁）
            if (Directory.Exists(Path.Combine(dir.FullName, "Qwen3-TTS-12Hz-1.7B-CustomVoice")))
            {
                return dir.FullName;
            }
        }
        return null;
    }

    private static string? FindWorkspaceRoot()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        for (int i = 0; i < 10 && dir != null; i++, dir = dir.Parent)
        {
            if (Directory.Exists(Path.Combine(dir.FullName, "Qwen3TTS.NET"))
                && Directory.Exists(Path.Combine(dir.FullName, "Faster-Qwen3-tts")))
            {
                return dir.FullName;
            }
        }
        return null;
    }
}
