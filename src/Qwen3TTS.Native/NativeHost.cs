using System.Reflection;
using System.Runtime.InteropServices;

namespace Qwen3TTS.Native;

/// <summary>
/// 嵌入式 CPython native 宿主的托管包装。
/// 负责按当前平台定位 native 库、管理句柄生命周期，并把 JSON 响应反序列化为强类型对象。
/// </summary>
public sealed class NativeHost : IDisposable
{
    private static int s_resolverInstalled;
    private IntPtr _handle;
    private bool _disposed;

    /// <summary>运行时版本信息。</summary>
    public static string GetVersion()
    {
        InstallResolver();
        IntPtr ptr = NativeMethods.Version();
        return MarshalAndFree(ptr);
    }

    /// <summary>用 JSON 配置字符串创建宿主。</summary>
    public NativeHost(string configJson)
    {
        InstallResolver();
        _handle = NativeMethods.Create(configJson);
        if (_handle == IntPtr.Zero)
        {
            IntPtr errPtr = NativeMethods.LastError();
            string error = MarshalAndFree(errPtr);
            throw new InvalidOperationException($"native 宿主初始化失败: {error}");
        }
    }

    /// <summary>调用 native 方法，返回 bridge 的原始 JSON 字符串。</summary>
    public string CallRaw(string method, string argsJson = "{}")
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        IntPtr ptr = NativeMethods.Call(_handle, method, argsJson);
        if (ptr == IntPtr.Zero)
        {
            IntPtr errPtr = NativeMethods.LastError();
            string error = MarshalAndFree(errPtr);
            throw new InvalidOperationException($"native 调用 {method} 返回空指针: {error}");
        }
        return MarshalAndFree(ptr);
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

    private static void InstallResolver()
    {
        if (Interlocked.Exchange(ref s_resolverInstalled, 1) != 0)
        {
            return;
        }

        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, Resolve);
    }

    private static IntPtr Resolve(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (libraryName != "qwen3tts_native")
        {
            return IntPtr.Zero;
        }

        string rid = RuntimeInformation.ProcessArchitecture == Architecture.Arm64
            ? (OperatingSystem.IsWindows() ? "win-arm64" : "linux-arm64")
            : (OperatingSystem.IsWindows() ? "win-x64" : "linux-x64");
        string fileName = OperatingSystem.IsWindows() ? "qwen3tts_native.dll" : "libqwen3tts_native.so";

        // 搜索顺序：应用基目录/native/<rid> → 应用基目录 → 解决方案 artifacts/native/<rid>
        var candidates = new List<string>
        {
            Path.Combine(AppContext.BaseDirectory, "native", rid, fileName),
            Path.Combine(AppContext.BaseDirectory, fileName),
        };

        // 开发期：从程序集位置向上找 artifacts/native/<rid>
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        for (int i = 0; i < 8 && dir != null; i++, dir = dir.Parent)
        {
            candidates.Add(Path.Combine(dir.FullName, "artifacts", "native", rid, fileName));
        }

        foreach (string candidate in candidates)
        {
            if (File.Exists(candidate) && NativeLibrary.TryLoad(candidate, out IntPtr handle))
            {
                return handle;
            }
        }
        return IntPtr.Zero;
    }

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

    ~NativeHost() => Dispose();
}
