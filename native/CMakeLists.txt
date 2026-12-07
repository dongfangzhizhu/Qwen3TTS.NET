cmake_minimum_required(VERSION 3.20)

# Pure C host ABI + C/CUDA engine. C is enabled first so CMake's MSVC probe
# never compiles a C++ test program (avoids rc.exe/registry issues).
project(Qwen3TTSNative VERSION 1.0.0 LANGUAGES C
        DESCRIPTION "Qwen3-TTS pure C/CUDA native engine")

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(QTTS_WITH_CUDA "Build with the real CUDA engine" ON)
option(QTTS_BUILD_TESTS "Build ABI smoke tests" ON)

include(CheckLanguage)
check_language(CUDA)
if(QTTS_WITH_CUDA AND CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  set(QTTS_HAS_CUDA 1)
else()
  message(STATUS "CUDA compiler unavailable: building stub backend")
  set(QTTS_HAS_CUDA 0)
endif()

# 默认覆盖 Ampere/Ada/Hopper 的 SASS，并给最新架构留一份 PTX 以便在更新的卡上
# 由驱动 JIT。只跑本机时可传 -DQTTS_CUDA_ARCH=native 让 CMake 自动探测。
set(QTTS_CUDA_ARCH "80-real;86-real;89-real;90-virtual"
    CACHE STRING "CUDA compute capabilities (semicolon-separated, e.g. 89-real;90-virtual)")
if(QTTS_HAS_CUDA)
  set(CMAKE_CUDA_ARCHITECTURES "${QTTS_CUDA_ARCH}")
endif()

# ---------------------------------------------------------------- engine
set(QTTS_ENGINE_C
    ../engine/src/cJSON.c
    ../engine/src/qtts_path.c
    ../engine/src/qtts_safetensors.c
    ../engine/src/qtts_config.c
    ../engine/src/qtts_model.c
    ../engine/src/qtts_tokenizer.c
    ../engine/src/qtts_mel.c
    ../engine/src/qtts_audio_io.c
    ../engine/src/qtts_vocoder.c
    ../engine/src/qtts_stream.c
    ../engine/src/qtts_prompt.c
    ../engine/src/qtts_pipeline.c)
set(QTTS_ENGINE_CUDA
    ../engine/src/qtts_gpu.cu
    ../engine/src/qtts_kernels.cu
    ../engine/src/qtts_decode.cu
    ../engine/src/qtts_vocoder_kernels.cu
    ../engine/src/qtts_speaker.cu
    ../engine/src/qtts_codec_encoder.cu)

# 源码是 UTF-8，而 MSVC 在中文区域默认按 GBK(936) 解码源文件：轻则刷 C4819，
# 重则静默改写中文字符串。注意 add_compile_options 只作用于「之后创建」的目标，
# 所以必须用 target_compile_options 逐个目标加，不能靠目录属性。
if(MSVC)
  # 注意不能把 /utf-8 直接传给 nvcc（它不认这个选项，会 U1077 失败）。
  # 必须按编译语言分流：C 直传，CUDA 透过 -Xcompiler 交给宿主编译器。
  set(QTTS_UTF8_OPTS
      "$<$<COMPILE_LANGUAGE:C>:/utf-8>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>")
else()
  set(QTTS_UTF8_OPTS "")
endif()

# GCC 14 起 -Wimplicit-function-declaration 等几项默认就是 error，GCC 12/13 只是
# warning。0.2.0 首次发布就栽在这上面：本地(WSL gcc 12)能过，CI(ubuntu-latest,
# GCC 15)报 qtts_pipeline.c 隐式声明 qtts_bpe_encode 而失败。这里显式钉住，
# 让任何版本的编译器都按同一标准判定。
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  set(QTTS_STRICT_OPTS
      "$<$<COMPILE_LANGUAGE:C>:-Werror=implicit-function-declaration>"
      "$<$<COMPILE_LANGUAGE:C>:-Werror=implicit-int>"
      "$<$<COMPILE_LANGUAGE:C>:-Werror=int-conversion>"
      "$<$<COMPILE_LANGUAGE:C>:-Werror=incompatible-pointer-types>")
else()
  set(QTTS_STRICT_OPTS "")
endif()

add_library(qtts_engine OBJECT ${QTTS_ENGINE_C})
if(MSVC)
  target_compile_options(qtts_engine PRIVATE ${QTTS_UTF8_OPTS})
else()
  target_compile_options(qtts_engine PRIVATE ${QTTS_STRICT_OPTS})
endif()
target_include_directories(qtts_engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../engine/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(QTTS_HAS_CUDA)
  target_sources(qtts_engine PRIVATE ${QTTS_ENGINE_CUDA})
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(qtts_engine PUBLIC CUDA::cudart CUDA::cublas CUDA::cublasLt)
else()
  target_sources(qtts_engine PRIVATE ../engine/src/qtts_gpu_stub.c)
endif()

# mel / 重采样用了 sqrt/exp/log/cos/floor 等数学函数。
# glibc 2.34 起 libm 已并入 libc，但旧发行版仍需显式链接，统一加上更省事。
if(NOT MSVC)
  target_link_libraries(qtts_engine PUBLIC m)
endif()

if(WIN32)
  target_compile_definitions(qtts_engine PRIVATE _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN NOMINMAX)
endif()

# 源码编码统一由上面的 QTTS_UTF8_OPTS 处理，这里不再改目录级编译选项。

# ---------------------------------------------------------------- shared library
add_library(Qwen3TTSNative SHARED src/qtts_native.c)
if(MSVC)
  target_compile_options(Qwen3TTSNative PRIVATE ${QTTS_UTF8_OPTS})
endif()
target_include_directories(Qwen3TTSNative PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../engine/src)
target_link_libraries(Qwen3TTSNative PRIVATE qtts_engine)

if(WIN32)
  set_target_properties(Qwen3TTSNative PROPERTIES PREFIX "" OUTPUT_NAME "Qwen3TTSNative")
  if(NOT MSVC)
    target_link_options(Qwen3TTSNative PRIVATE -Wl,--exclude-all-symbols)
  endif()
else()
  set_target_properties(Qwen3TTSNative PROPERTIES OUTPUT_NAME "Qwen3TTSNative")
  find_package(Threads REQUIRED)
  target_link_libraries(Qwen3TTSNative PRIVATE Threads::Threads)
endif()

set(QTTS_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../artifacts/native/${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
set_target_properties(Qwen3TTSNative PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${QTTS_OUTPUT_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${QTTS_OUTPUT_DIR}"
    ARCHIVE_OUTPUT_DIRECTORY "${QTTS_OUTPUT_DIR}")
foreach(cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  set_target_properties(Qwen3TTSNative PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY_${cfg} "${QTTS_OUTPUT_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_${cfg} "${QTTS_OUTPUT_DIR}"
    ARCHIVE_OUTPUT_DIRECTORY_${cfg} "${QTTS_OUTPUT_DIR}")
endforeach()

# ---------------------------------------------------------------- ABI 冒烟测试
# 不经过 .NET，直接验证动态库本身：create/doctor/synthesize/错误路径。
if(QTTS_BUILD_TESTS)
  add_executable(qtts_smoke tests/qtts_smoke.c)
  if(MSVC)
    target_compile_options(qtts_smoke PRIVATE ${QTTS_UTF8_OPTS})
  endif()
  target_include_directories(qtts_smoke PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qtts_smoke PRIVATE Qwen3TTSNative)
  set_target_properties(qtts_smoke PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_DEBUG "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELEASE "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${QTTS_OUTPUT_DIR}")

  # subtalker_* 参数必须独立于 talker 生效；用导出的 codec 码流做严格对拍。
  add_executable(qtts_subtalker_test tests/qtts_subtalker_test.c)
  if(MSVC)
    target_compile_options(qtts_subtalker_test PRIVATE ${QTTS_UTF8_OPTS})
  endif()
  target_include_directories(qtts_subtalker_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qtts_subtalker_test PRIVATE Qwen3TTSNative)
  set_target_properties(qtts_subtalker_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_DEBUG "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELEASE "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${QTTS_OUTPUT_DIR}")

  # min_new_tokens 必须阻止前 N 帧 EOS；同样用 codec 码流做严格验证。
  add_executable(qtts_min_tokens_test tests/qtts_min_tokens_test.c)
  if(MSVC)
    target_compile_options(qtts_min_tokens_test PRIVATE ${QTTS_UTF8_OPTS})
  endif()
  target_include_directories(qtts_min_tokens_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qtts_min_tokens_test PRIVATE Qwen3TTSNative)
  set_target_properties(qtts_min_tokens_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_DEBUG "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELEASE "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${QTTS_OUTPUT_DIR}")

  # ICL codec encoder 逐层对拍：native 中间张量与 Python golden 必须一致。
  add_executable(qtts_codec_test tests/qtts_codec_test.c)
  if(MSVC)
    target_compile_options(qtts_codec_test PRIVATE ${QTTS_UTF8_OPTS})
  endif()
  target_include_directories(qtts_codec_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/../engine/src)
  target_link_libraries(qtts_codec_test PRIVATE qtts_engine)
  set_target_properties(qtts_codec_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_DEBUG "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELEASE "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${QTTS_OUTPUT_DIR}")

  # ICL prompt 构造：native build_prompt 与 Python golden 逐元素对拍。
  add_executable(qtts_icl_prompt_test tests/qtts_icl_prompt_test.c)
  if(MSVC)
    target_compile_options(qtts_icl_prompt_test PRIVATE ${QTTS_UTF8_OPTS})
  endif()
  target_include_directories(qtts_icl_prompt_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/../engine/src)
  target_link_libraries(qtts_icl_prompt_test PRIVATE qtts_engine)
  set_target_properties(qtts_icl_prompt_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_DEBUG "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELEASE "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${QTTS_OUTPUT_DIR}")

  # 流式声码器分块对拍：native chunk 输出与 Python golden 逐元素比对。
  add_executable(qtts_stream_test tests/qtts_stream_test.c)
  if(MSVC)
    target_compile_options(qtts_stream_test PRIVATE ${QTTS_UTF8_OPTS})
  endif()
  target_include_directories(qtts_stream_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/../engine/src)
  target_link_libraries(qtts_stream_test PRIVATE qtts_engine)
  set_target_properties(qtts_stream_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_DEBUG "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELEASE "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${QTTS_OUTPUT_DIR}")

  # 流式端到端：C ABI 回调 chunk vs 已验证的分块声码器输出。
  add_executable(qtts_stream_e2e_test tests/qtts_stream_e2e_test.c)
  if(MSVC)
    target_compile_options(qtts_stream_e2e_test PRIVATE ${QTTS_UTF8_OPTS})
  endif()
  target_include_directories(qtts_stream_e2e_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/../engine/src)
  target_link_libraries(qtts_stream_e2e_test PRIVATE Qwen3TTSNative qtts_engine)
  set_target_properties(qtts_stream_e2e_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_DEBUG "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELEASE "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${QTTS_OUTPUT_DIR}")

  # ICL prompt 固化：round-trip + ref_audio/prompt_file 音色一致性。
  add_executable(qtts_prompt_test tests/qtts_prompt_test.c)
  if(MSVC)
    target_compile_options(qtts_prompt_test PRIVATE ${QTTS_UTF8_OPTS})
  endif()
  target_include_directories(qtts_prompt_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/../engine/src)
  target_link_libraries(qtts_prompt_test PRIVATE Qwen3TTSNative qtts_engine)
  set_target_properties(qtts_prompt_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_DEBUG "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELEASE "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${QTTS_OUTPUT_DIR}")

  # dtype 配置项：bf16/fp16/fp32 三种驻留精度都要能合成有效音频。
  add_executable(qtts_dtype_test tests/qtts_dtype_test.c)
  if(MSVC)
    target_compile_options(qtts_dtype_test PRIVATE ${QTTS_UTF8_OPTS})
  endif()
  target_include_directories(qtts_dtype_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qtts_dtype_test PRIVATE Qwen3TTSNative)
  set_target_properties(qtts_dtype_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_DEBUG "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELEASE "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${QTTS_OUTPUT_DIR}")

  # UTF-8 路径：中文/空格目录下 .qprompt 与 WAV 必须能落盘并读回。
  add_executable(qtts_path_test tests/qtts_path_test.c)
  if(MSVC)
    target_compile_options(qtts_path_test PRIVATE ${QTTS_UTF8_OPTS})
  endif()
  target_include_directories(qtts_path_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/../engine/src)
  target_link_libraries(qtts_path_test PRIVATE qtts_engine)
  set_target_properties(qtts_path_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_DEBUG "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELEASE "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${QTTS_OUTPUT_DIR}")

  # 复刻可复现性：同 seed / 同参考音频下，跨请求与跨 handle 必须逐字节一致。
  add_executable(qtts_repeat_test tests/qtts_repeat_test.c)
  if(MSVC)
    target_compile_options(qtts_repeat_test PRIVATE ${QTTS_UTF8_OPTS})
  endif()
  target_include_directories(qtts_repeat_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qtts_repeat_test PRIVATE Qwen3TTSNative)
  set_target_properties(qtts_repeat_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_DEBUG "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELEASE "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${QTTS_OUTPUT_DIR}"
      RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${QTTS_OUTPUT_DIR}")
endif()
