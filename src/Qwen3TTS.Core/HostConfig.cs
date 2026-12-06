using System.Text.Json;

namespace Qwen3TTS.Core;

/// <summary>
/// native 宿主配置。默认值从环境变量与项目约定路径推导，
/// 也可由 appsettings.json 的 Qwen3TTS 节覆盖。
/// </summary>
public sealed class HostConfig
{
    public string PythonHome { get; set; } = "";
    public string PythonExe { get; set; } = "";
    public string VenvSite { get; set; } = "";
    public string ProjectRoot { get; set; } = "";
    public string FasterRoot { get; set; } = "";
    public string BridgePath { get; set; } = "";
    public string OutputRoot { get; set; } = "";
    public string LogPath { get; set; } = "";
    public List<string> ModelRoots { get; set; } = new();
    public string Device { get; set; } = "";
    public string Attn { get; set; } = "";

    /// <summary>生成传给 native q3t_create 的 JSON 配置。</summary>
    public string ToJson()
    {
        var payload = new Dictionary<string, object?>
        {
            ["python_home"] = PythonHome,
            ["python_exe"] = PythonExe,
            ["venv_site"] = VenvSite,
            ["project_root"] = ProjectRoot,
            ["faster_root"] = FasterRoot,
            ["bridge_path"] = BridgePath,
            ["output_root"] = OutputRoot,
            ["log_path"] = LogPath,
            ["model_roots"] = ModelRoots,
            ["device"] = Device,
            ["attn"] = Attn,
        };
        return JsonSerializer.Serialize(payload);
    }

    /// <summary>
    /// 自动探测配置：优先使用环境变量，其次从解决方案目录结构推导。
    /// 期望的仓库布局：
    ///   &lt;workspace&gt;/Qwen3TTS.NET/   本 .NET 项目
    ///   &lt;workspace&gt;/Qwen3TTS/        Python 工作台（含 .venv）
    ///   &lt;workspace&gt;/Faster-Qwen3-tts/  模型与 faster 包
    /// </summary>
    public static HostConfig AutoDetect(string? workspaceRoot = null)
    {
        string workspace = workspaceRoot
            ?? Environment.GetEnvironmentVariable("QWEN3TTS_WORKSPACE")
            ?? FindWorkspaceRoot()
            ?? Directory.GetCurrentDirectory();

        string projectRoot = Path.Combine(workspace, "Qwen3TTS");
        string fasterRoot = Path.Combine(workspace, "Faster-Qwen3-tts");
        string venvSite = Path.Combine(projectRoot, ".venv", "Lib", "site-packages");
        string bridgePath = LocateBridge(workspace);

        // Python home：环境变量优先；否则从 .venv/pyvenv.cfg 读取 home。
        string pythonHome = Environment.GetEnvironmentVariable("QWEN3TTS_PYTHON_HOME") ?? "";
        string pythonExe = Environment.GetEnvironmentVariable("QWEN3TTS_PYTHON_EXE") ?? "";
        if (string.IsNullOrEmpty(pythonHome))
        {
            string cfgPath = Path.Combine(projectRoot, ".venv", "pyvenv.cfg");
            if (File.Exists(cfgPath))
            {
                foreach (string line in File.ReadLines(cfgPath))
                {
                    if (line.StartsWith("home =", StringComparison.OrdinalIgnoreCase))
                    {
                        pythonHome = line["home =".Length..].Trim();
                        break;
                    }
                }
            }
        }
        if (string.IsNullOrEmpty(pythonExe) && !string.IsNullOrEmpty(pythonHome))
        {
            pythonExe = Path.Combine(pythonHome, OperatingSystem.IsWindows() ? "python.exe" : "bin/python3");
        }

        // Linux 上 venv 的 site-packages 在 lib/ 小写目录。
        if (!Directory.Exists(venvSite))
        {
            venvSite = Path.Combine(projectRoot, ".venv", "lib", "site-packages");
        }

        var modelRoots = new List<string> { Path.Combine(fasterRoot, "models") };
        string? envRoots = Environment.GetEnvironmentVariable("QWEN3TTS_MODEL_ROOTS");
        if (!string.IsNullOrEmpty(envRoots))
        {
            modelRoots.AddRange(envRoots.Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries));
        }

        // 读取项目自带的 models.paths（与 Python 工作台共用同一配置）。
        string pathsFile = Path.Combine(projectRoot, "models.paths");
        if (File.Exists(pathsFile))
        {
            foreach (string line in File.ReadLines(pathsFile))
            {
                string trimmed = line.Trim();
                if (!string.IsNullOrEmpty(trimmed) && !trimmed.StartsWith('#'))
                {
                    modelRoots.Add(trimmed.Replace('\\', '/'));
                }
            }
        }

        return new HostConfig
        {
            PythonHome = pythonHome,
            PythonExe = pythonExe,
            VenvSite = venvSite,
            ProjectRoot = projectRoot,
            FasterRoot = fasterRoot,
            BridgePath = bridgePath,
            OutputRoot = Path.Combine(projectRoot, "output"),
            LogPath = "",
            ModelRoots = modelRoots.Distinct().ToList(),
            Device = Environment.GetEnvironmentVariable("QWEN3TTS_DEVICE") ?? "",
            Attn = Environment.GetEnvironmentVariable("QWEN3TTS_ATTN") ?? "",
        };
    }

    private static string? FindWorkspaceRoot()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        for (int i = 0; i < 10 && dir != null; i++, dir = dir.Parent)
        {
            if (Directory.Exists(Path.Combine(dir.FullName, "Qwen3TTS"))
                && Directory.Exists(Path.Combine(dir.FullName, "Faster-Qwen3-tts")))
            {
                return dir.FullName;
            }
        }
        return null;
    }

    private static string LocateBridge(string workspace)
    {
        string[] candidates =
        {
            Path.Combine(AppContext.BaseDirectory, "qwen3tts_bridge.py"),
            Path.Combine(workspace, "Qwen3TTS.NET", "artifacts", "native",
                OperatingSystem.IsWindows() ? "win-x64" : "linux-x64", "qwen3tts_bridge.py"),
            Path.Combine(workspace, "Qwen3TTS.NET", "native", "python", "qwen3tts_bridge.py"),
        };
        return candidates.FirstOrDefault(File.Exists) ?? candidates[0];
    }
}
