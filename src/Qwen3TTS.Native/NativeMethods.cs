using System.Runtime.InteropServices;

namespace Qwen3TTS.Native;

/// <summary>
///  native 库 P/Invoke 声明。仅暴露 C ABI，不承载业务逻辑。
/// </summary>
internal static partial class NativeMethods
{
    private const string LibraryName = "qwen3tts_native";

    [LibraryImport(LibraryName, EntryPoint = "q3t_version", StringMarshalling = StringMarshalling.Utf8)]
    internal static partial IntPtr Version();

    [LibraryImport(LibraryName, EntryPoint = "q3t_create", StringMarshalling = StringMarshalling.Utf8)]
    internal static partial IntPtr Create(string configJson);

    [LibraryImport(LibraryName, EntryPoint = "q3t_destroy")]
    internal static partial void Destroy(IntPtr handle);

    [LibraryImport(LibraryName, EntryPoint = "q3t_call", StringMarshalling = StringMarshalling.Utf8)]
    internal static partial IntPtr Call(IntPtr handle, string method, string argsJson);

    [LibraryImport(LibraryName, EntryPoint = "q3t_last_error", StringMarshalling = StringMarshalling.Utf8)]
    internal static partial IntPtr LastError();

    [LibraryImport(LibraryName, EntryPoint = "q3t_free_string")]
    internal static partial void FreeString(IntPtr value);
}
