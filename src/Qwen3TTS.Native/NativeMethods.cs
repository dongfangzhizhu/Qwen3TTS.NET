using System.Runtime.InteropServices;

namespace Qwen3TTS.Native;

/// <summary>
/// native 引擎的 P/Invoke 声明，仅暴露 qtts_* C ABI，不含任何业务逻辑。
/// 对应 engine/native/include/qtts_native.h。
/// </summary>
internal static partial class NativeMethods
{
    private const string LibraryName = "Qwen3TTSNative";

    /// <summary>版本与能力探针（无需引擎实例）。返回 JSON 字符串。</summary>
    [LibraryImport(LibraryName, EntryPoint = "qtts_version")]
    internal static partial IntPtr Version();

    /// <summary>创建引擎；失败返回 IntPtr.Zero，细节取 LastError。</summary>
    [LibraryImport(LibraryName, EntryPoint = "qtts_create", StringMarshalling = StringMarshalling.Utf8)]
    internal static partial IntPtr Create(string configJson);

    /// <summary>销毁引擎并释放全部显存。</summary>
    [LibraryImport(LibraryName, EntryPoint = "qtts_destroy")]
    internal static partial void Destroy(IntPtr handle);

    /// <summary>诊断信息：GPU 名、显存、模型目录、模型 key。返回 JSON。</summary>
    [LibraryImport(LibraryName, EntryPoint = "qtts_doctor")]
    internal static partial IntPtr Doctor(IntPtr handle);

    /// <summary>合成语音并写出 16-bit PCM WAV；返回 0 表示成功。</summary>
    [LibraryImport(LibraryName, EntryPoint = "qtts_synthesize", StringMarshalling = StringMarshalling.Utf8)]
    internal static partial int Synthesize(IntPtr handle, string requestJson, string outWavPath);

    /// <summary>native 流式 PCM 回调。返回 0 继续，非 0 中止。</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int PcmChunkCallback(IntPtr samples, nuint count,
                                           int sampleRate, IntPtr userData);

    /// <summary>流式合成；回调在 native 生成线程上触发。</summary>
    [DllImport(LibraryName, EntryPoint = "qtts_synthesize_stream",
               CallingConvention = CallingConvention.Cdecl)]
    internal static extern int SynthesizeStream(
        IntPtr handle,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string requestJson,
        int chunkSize, int context, PcmChunkCallback cb, IntPtr userData);

    /// <summary>从参考音频固化 ICL prompt 到 .qprompt 文件；返回 0 成功。</summary>
    [LibraryImport(LibraryName, EntryPoint = "qtts_save_prompt",
                   StringMarshalling = StringMarshalling.Utf8)]
    internal static partial int SavePrompt(IntPtr handle, string refAudio, string outPath);

    /// <summary>读取 .qprompt 元信息，返回 JSON（需 FreeString 释放）。</summary>
    [LibraryImport(LibraryName, EntryPoint = "qtts_prompt_info",
                   StringMarshalling = StringMarshalling.Utf8)]
    internal static partial IntPtr PromptInfo(string promptPath);

    /// <summary>最近一次合成的统计，返回 JSON（需 FreeString 释放）。</summary>
    [LibraryImport(LibraryName, EntryPoint = "qtts_last_stats")]
    internal static partial IntPtr LastStats();

    /// <summary>最近一次错误文本（需 FreeString 释放）。</summary>
    [LibraryImport(LibraryName, EntryPoint = "qtts_last_error")]
    internal static partial IntPtr LastError();

    /// <summary>释放库返回的 UTF-8 字符串。</summary>
    [LibraryImport(LibraryName, EntryPoint = "qtts_free_string")]
    internal static partial void FreeString(IntPtr value);
}
