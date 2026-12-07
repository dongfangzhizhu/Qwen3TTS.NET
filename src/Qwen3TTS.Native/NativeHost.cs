using System.Reflection;
using System.Runtime.InteropServices;

namespace Qwen3TTS.Native;

/// <summary>.qprompt 文件的元信息（native qtts_prompt_info）。</summary>
public sealed class PromptInfo
{
    /// <summary>读取是否成功。</summary>
    [System.Text.Json.Serialization.JsonPropertyName("ok")]
    public bool Ok { get; set; }

    /// <summary>固化的参考 codec 帧数。</summary>
    [System.Text.Json.Serialization.JsonPropertyName("ref_frames")]
    public int RefFrames { get; set; }

    /// <summary>每组 codec token 数（固定 16）。</summary>
    [System.Text.Json.Serialization.JsonPropertyName("code_groups")]
    public int CodeGroups { get; set; }

    /// <summary>x-vector 维度（通常 2048）。</summary>
    [System.Text.Json.Serialization.JsonPropertyName("xvec_dim")]
    public int XvecDim { get; set; }
}

/// <summary>最近一次合成的统计（native qtts_last_stats）。</summary>
public sealed class GenerationStats
{
    /// <summary>读取是否成功。</summary>
    [System.Text.Json.Serialization.JsonPropertyName("ok")]
    public bool Ok { get; set; }

    /// <summary>生成的 codec 帧数（不含 EOS 帧）。</summary>
    [System.Text.Json.Serialization.JsonPropertyName("frames")]
    public int Frames { get; set; }

    /// <summary>是否正常生成 EOS；false 表示被 max_new_tokens 截断。</summary>
    [System.Text.Json.Serialization.JsonPropertyName("hit_eos")]
    public bool HitEos { get; set; }
}

/// <summary>
/// 纯 C/CUDA 引擎的托管包装。
/// 负责定位 native 动态库、预加载 CUDA 运行时依赖、管理引擎句柄生命周期。
/// 进程内只有一个引擎（GPU 串行），并发由上层串行化。
/// </summary>
public sealed class NativeHost : IDisposable
{
    private static readonly object s_loadLock = new();
    private static int s_loaded;
    private static string s_loadError = "";

    private IntPtr _handle;
    private bool _disposed;

    /// <summary>首次使用前必须成功加载 native 库与 CUDA 依赖，否则抛出带原因的异常。</summary>
    public static void EnsureLoaded(string? cudaBin = null)
    {
        lock (s_loadLock)
        {
            if (s_loaded != 0)
            {
                if (s_loadError.Length > 0)
                {
                    throw new InvalidOperationException(s_loadError);
                }
                return;
            }

            try
            {
                PreloadCudaRuntime(cudaBin);
                NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, Resolve);
                // 立即触发一次加载，避免错误晚到第一次 create 才报。
                IntPtr probe = NativeMethods.Version();
                MarshalAndFree(probe);
                s_loaded = 1;
            }
            catch (Exception exc)
            {
                s_loaded = 1;
                s_loadError = $"native 引擎加载失败: {exc.Message}";
                throw new InvalidOperationException(s_loadError, exc);
            }
        }
    }

    /// <summary>引擎版本 JSON（无需创建实例）。</summary>
    public static string GetVersion()
    {
        EnsureLoaded();
        return MarshalAndFree(NativeMethods.Version());
    }

    /// <summary>用 JSON 配置创建引擎。config: {model_root, model_key, device}</summary>
    public NativeHost(string configJson, string? cudaBin = null)
    {
        EnsureLoaded(cudaBin);
        _handle = NativeMethods.Create(configJson);
        if (_handle == IntPtr.Zero)
        {
            throw new InvalidOperationException($"引擎初始化失败: {MarshalAndFree(NativeMethods.LastError())}");
        }
    }

    /// <summary>诊断 JSON（GPU、显存、模型目录）。</summary>
    public string Doctor()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        IntPtr ptr = NativeMethods.Doctor(_handle);
        if (ptr == IntPtr.Zero)
        {
            throw new InvalidOperationException($"诊断失败: {MarshalAndFree(NativeMethods.LastError())}");
        }
        return MarshalAndFree(ptr);
    }

    /// <summary>合成到指定 WAV 路径；返回 native 错误码。</summary>
    public int Synthesize(string requestJson, string outWavPath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return NativeMethods.Synthesize(_handle, requestJson, outWavPath);
    }

    /// <summary>流式 PCM 块回调：返回 true 继续，false 请求中止生成。</summary>
    public delegate bool AudioChunkCallback(float[] samples, int sampleRate);

    /// <summary>流式合成。native 回调在生成线程触发，此处复制样本后转交托管回调。</summary>
    public int SynthesizeStream(string requestJson, int chunkSize, int context,
                                AudioChunkCallback callback)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        NativeMethods.PcmChunkCallback nativeCb = (ptr, count, sampleRate, _) =>
        {
            if (count == 0 || count > int.MaxValue) return 0;
            var samples = new float[(int)count];
            Marshal.Copy(ptr, samples, 0, samples.Length);
            return callback(samples, sampleRate) ? 0 : 1;
        };
        int rc = NativeMethods.SynthesizeStream(_handle, requestJson, chunkSize,
                                                context, nativeCb, IntPtr.Zero);
        GC.KeepAlive(nativeCb); // 回调委托必须在 native 调用期间保持存活
        return rc;
    }

    /// <summary>从参考音频固化 ICL prompt；返回 native 错误码。</summary>
    public int SavePrompt(string refAudio, string outPath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return NativeMethods.SavePrompt(_handle, refAudio, outPath);
    }

    /// <summary>读取 .qprompt 元信息（ref_frames / code_groups / xvec_dim）。</summary>
    public static PromptInfo GetPromptInfo(string path)
    {
        EnsureLoaded();
        IntPtr ptr = NativeMethods.PromptInfo(path);
        if (ptr == IntPtr.Zero)
        {
            throw new InvalidOperationException($"读取 prompt 信息失败: {LastError()}");
        }
        string json = MarshalAndFree(ptr);
        return System.Text.Json.JsonSerializer.Deserialize<PromptInfo>(json)
               ?? throw new InvalidOperationException("prompt 信息无法解析: " + json);
    }

    /// <summary>最近一次 native 错误文本。</summary>
    public static string LastError() => MarshalAndFree(NativeMethods.LastError());

    /// <summary>最近一次合成的统计（帧数 + 是否命中 EOS）。</summary>
    public static GenerationStats LastStats()
    {
        EnsureLoaded();
        IntPtr ptr = NativeMethods.LastStats();
        if (ptr == IntPtr.Zero)
        {
            throw new InvalidOperationException($"读取生成统计失败: {LastError()}");
        }
        string json = MarshalAndFree(ptr);
        return System.Text.Json.JsonSerializer.Deserialize<GenerationStats>(json)
               ?? throw new InvalidOperationException("生成统计无法解析: " + json);
    }

    private static string MarshalAndFree(IntPtr ptr)
    {
        if (ptr == IntPtr.Zero)
        {
            return string.Empty;
        }
        try
        {
            return Marshal.PtrToStringUTF8(ptr) ?? string.Empty;
        }
        finally
        {
            NativeMethods.FreeString(ptr);
        }
    }

    /// <summary>
    /// Windows 下 native 库静态依赖 cublas64_13.dll（CUDA 13 运行时）。
    /// 依赖必须先于本库进入进程，否则 LoadLibrary 直接失败；因此按绝对路径预加载。
    /// </summary>
    private static void PreloadCudaRuntime(string? cudaBin)
    {
        if (!OperatingSystem.IsWindows())
        {
            return; // Linux 走 LD_LIBRARY_PATH / ldconfig
        }

        foreach (string dir in EnumerateCudaBinDirs(cudaBin))
        {
            foreach (string pattern in new[] { "cublas64_*.dll", "cublasLt64_*.dll", "cudart64_*.dll" })
            {
                foreach (string file in Directory.EnumerateFiles(dir, pattern))
                {
                    NativeLibrary.TryLoad(file, out _);
                }
            }
        }
    }

    private static IEnumerable<string> EnumerateCudaBinDirs(string? cudaBin)
    {
        if (!string.IsNullOrWhiteSpace(cudaBin) && Directory.Exists(cudaBin))
        {
            yield return cudaBin;
        }

        string? envPath = Environment.GetEnvironmentVariable("CUDA_PATH");
        if (!string.IsNullOrWhiteSpace(envPath))
        {
            foreach (string sub in new[] { Path.Combine(envPath, "bin", "x64"), Path.Combine(envPath, "bin") })
            {
                if (Directory.Exists(sub))
                {
                    yield return sub;
                }
            }
        }

        string toolkit = @"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA";
        if (!Directory.Exists(toolkit))
        {
            yield break;
        }

        // 版本目录按名称倒序，优先最新 CUDA（v13.3 > v13.2 > v12.x）
        foreach (string version in Directory.GetDirectories(toolkit)
                     .OrderByDescending(p => p, StringComparer.OrdinalIgnoreCase))
        {
            foreach (string sub in new[] { Path.Combine(version, "bin", "x64"), Path.Combine(version, "bin") })
            {
                if (Directory.Exists(sub))
                {
                    yield return sub;
                }
            }
        }
    }

    private static IntPtr Resolve(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (libraryName != "Qwen3TTSNative")
        {
            return IntPtr.Zero;
        }

        string rid = RuntimeInformation.ProcessArchitecture == Architecture.Arm64
            ? (OperatingSystem.IsWindows() ? "win-arm64" : "linux-arm64")
            : (OperatingSystem.IsWindows() ? "win-x64" : "linux-x64");
        // 本仓库 native 产物目录用大写平台名（Windows-AMD64 / Linux-AMD64），
        // 同时兼容 NuGet RID 命名（win-x64 / linux-x64）。
        string legacyRid = RuntimeInformation.ProcessArchitecture == Architecture.Arm64
            ? (OperatingSystem.IsWindows() ? "Windows-ARM64" : "Linux-ARM64")
            : (OperatingSystem.IsWindows() ? "Windows-AMD64" : "Linux-AMD64");
        string fileName = OperatingSystem.IsWindows() ? "Qwen3TTSNative.dll" : "libQwen3TTSNative.so";

        var candidates = new List<string>
        {
            Path.Combine(AppContext.BaseDirectory, "native", rid, fileName),
            Path.Combine(AppContext.BaseDirectory, "native", legacyRid, fileName),
            // NuGet 包布局：runtimes/<rid>/native/...，SDK 会原样拷到输出目录
            Path.Combine(AppContext.BaseDirectory, "runtimes", rid, "native", fileName),
            Path.Combine(AppContext.BaseDirectory, fileName),
        };

        // 开发期：从程序集位置向上找 artifacts/native/<rid|legacyRid>
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        for (int i = 0; i < 8 && dir != null; i++, dir = dir.Parent)
        {
            candidates.Add(Path.Combine(dir.FullName, "artifacts", "native", rid, fileName));
            candidates.Add(Path.Combine(dir.FullName, "artifacts", "native", legacyRid, fileName));
        }

        string? envOverride = Environment.GetEnvironmentVariable("QWEN3TTS_NATIVE_LIB");
        if (!string.IsNullOrWhiteSpace(envOverride))
        {
            candidates.Insert(0, envOverride);
        }

        foreach (string candidate in candidates)
        {
            if (File.Exists(candidate) && NativeLibrary.TryLoad(candidate, out IntPtr handle))
            {
                return handle;
            }
        }

        throw new DllNotFoundException(
            $"找不到 native 库 {fileName}，已尝试: {string.Join(" | ", candidates)}");
    }

    /// <summary>销毁引擎句柄并释放显存。</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        if (_handle != IntPtr.Zero)
        {
            NativeMethods.Destroy(_handle);
            _handle = IntPtr.Zero;
        }
        _disposed = true;
        GC.SuppressFinalize(this);
    }

    /// <summary>终结器兜底：句柄未显式释放时仍归还显存。</summary>
    ~NativeHost() => Dispose();
}
