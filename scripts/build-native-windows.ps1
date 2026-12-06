# 构建原生引擎动态库（Windows x64）。
#
# 产出：artifacts/native/Windows-AMD64/Qwen3TTSNative.dll
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts/build-native-windows.ps1
#   powershell -ExecutionPolicy Bypass -File scripts/build-native-windows.ps1 -Arch "89-real;90-virtual"
#   powershell -ExecutionPolicy Bypass -File scripts/build-native-windows.ps1 -Stub   # 不带 CUDA
#
# 需要：CMake >= 3.20、MSVC（VS/Build Tools 的 C++ 工具链）、CUDA Toolkit（非 -Stub 时）。
#
# 说明：本脚本不依赖 vcvars 或 Visual Studio 的 CMake 集成，而是自己定位
# cl.exe / Windows SDK / CUDA 并导出 INCLUDE/LIB/PATH，再用 NMake 生成器构建。
# 这样在只装了 Build Tools、或 VS 实例没注册 CMake 集成的机器上也能跑。

[CmdletBinding()]
param(
    [ValidateSet('Release', 'RelWithDebInfo', 'Debug')]
    [string]$Config = 'Release',
    [string]$Arch = '80-real;86-real;89-real;90-virtual',
    [switch]$Stub,
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$srcNative = Join-Path $root 'native'
$build = Join-Path $root "build/native-windows-$($Config.ToLower())"

function Find-MsvcTools {
    $bases = @(
        'C:\Program Files\Microsoft Visual Studio',
        'C:\Program Files (x86)\Microsoft Visual Studio'
    )
    $found = @()
    foreach ($b in $bases) {
        if (-not (Test-Path $b)) { continue }
        $found += Get-ChildItem -Path $b -Filter 'cl.exe' -Recurse -ErrorAction SilentlyContinue |
                  Where-Object { $_.FullName -match 'Hostx64\\x64' }
    }
    if ($found.Count -eq 0) { throw '找不到 cl.exe（需要 MSVC x64 工具链）' }
    # 版本号最大者优先
    return ($found | Sort-Object FullName -Descending | Select-Object -First 1).DirectoryName
}

function Find-SdkVersion {
    $inc = 'C:\Program Files (x86)\Windows Kits\10\Include'
    if (-not (Test-Path $inc)) { throw "找不到 Windows SDK: $inc" }
    return (Get-ChildItem $inc -Directory |
            Where-Object { $_.Name -match '^\d+\.\d+\.\d+\.\d+$' } |
            Sort-Object Name -Descending | Select-Object -First 1).Name
}

function Find-Cuda {
    $cands = @()
    if ($env:CUDA_PATH) { $cands += $env:CUDA_PATH }
    $tk = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA'
    if (Test-Path $tk) { $cands += (Get-ChildItem $tk -Directory | Sort-Object Name -Descending |
                                    ForEach-Object { $_.FullName }) }
    foreach ($c in $cands) { if (Test-Path (Join-Path $c 'bin\nvcc.exe')) { return $c } }
    return $null
}

$cmakeExe = (Get-Command cmake -ErrorAction SilentlyContinue).Source
if (-not $cmakeExe) { throw 'find cmake failed (need CMake >= 3.20 in PATH)' }

$msvcBin = Find-MsvcTools
# cl.exe 在 <VC root>\bin\Hostx64\x64 下，VC root 是 ...\VC\Tools\MSVC\<ver>
$msvcRoot = $msvcBin -replace '\\bin\\Hostx64\\x64$', ''
$sdkInc = 'C:\Program Files (x86)\Windows Kits\10\Include'
$sdkLib = 'C:\Program Files (x86)\Windows Kits\10\Lib'
$sdkVer = Find-SdkVersion
$cuda = if ($Stub) { $null } else { Find-Cuda }
if (-not $Stub -and -not $cuda) { throw 'find CUDA Toolkit failed (use -Stub to skip)' }

$env:INCLUDE = @(
    (Join-Path $msvcRoot 'include'),
    (Join-Path $sdkInc "$sdkVer\ucrt"),
    (Join-Path $sdkInc "$sdkVer\shared"),
    (Join-Path $sdkInc "$sdkVer\um")
) -join ';'
$env:LIB = @(
    (Join-Path $msvcRoot 'lib\x64'),
    (Join-Path $sdkLib "$sdkVer\ucrt\x64"),
    (Join-Path $sdkLib "$sdkVer\um\x64")
) -join ';'
# 只把工具链目录插到最前面，保留原有 PATH（cmake / nvcc 等还要用）
# rc.exe / mt.exe 在 SDK 的 bin 下，链接阶段生成清单要用到，缺了 CMake 会报
# 「rc failed ... no such file or directory」。
# CUDA 的运行时/工具链分布在 bin 与 bin\x64 两处（13.x 起 DLL 在 bin\x64），都插上。
$sdkBin = Join-Path 'C:\Program Files (x86)\Windows Kits\10\bin' "$sdkVer\x64"
$toolDirs = @($msvcBin, $sdkBin)
if ($cuda) {
    $toolDirs += (Join-Path $cuda 'bin')
    $toolDirs += (Join-Path $cuda 'bin\x64')
}
$env:PATH = ($toolDirs -join ';') + ';' + $env:PATH

Write-Host "==> MSVC   $msvcBin"
Write-Host "==> SDK    $sdkVer"
if ($cuda) { Write-Host "==> CUDA   $cuda" }

# ------------------------------------------------------------------ 诊断
# 失败时必须能从 GitHub 的公开 annotation 里读到原因，否则只能看到
# "exit code 1"，排查成本极高。所有关键信息都进 ::error::。
function Emit-Error([string]$msg) {
    $flat = ($msg -replace '\r?\n', ' ').Trim()
    if ($flat.Length -gt 400) { $flat = $flat.Substring(0, 400) }
    Write-Host "::error title=native-build::$flat"
}

function Get-Tail([string]$path, [int]$n = 12) {
    if (-not (Test-Path $path)) { return @() }
    return @(Get-Content -Path $path -Tail $n)
}

Write-Host '==> toolchain probe'
# cl.exe / nvcc 的版本文本走 stderr，在 'Stop' 下会被当成异常吞掉，故降级。
$prevEapProbe = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    $clVer = (& "$msvcBin\cl.exe" 2>&1 | Select-Object -First 1)
    Write-Host "    cl : $clVer"
} catch { Write-Host "    cl : (probe failed) $($_.Exception.Message)" }
try {
    $cmVer = (& $cmakeExe --version 2>&1 | Select-Object -First 1)
    Write-Host "    cmake : $cmVer"
} catch { Write-Host "    cmake : (probe failed)" }
if ($cuda) {
    try {
        $nv = (& "$cuda\bin\nvcc.exe" --version 2>&1 | Select-String 'release' | Select-Object -First 1)
        Write-Host "    nvcc : $nv"
    } catch { Write-Host "    nvcc : (probe failed) $($_.Exception.Message)" }
}
$ErrorActionPreference = $prevEapProbe

if ($Clean -and (Test-Path $build)) { Remove-Item -Recurse -Force $build }

$withCuda = if ($Stub) { 'OFF' } else { 'ON' }
$cmakeArgs = @(
    '-S', $srcNative,
    '-B', $build,
    '-G', 'NMake Makefiles',
    "-DCMAKE_BUILD_TYPE=$Config",
    "-DQTTS_WITH_CUDA=$withCuda",
    "-DCMAKE_C_COMPILER=$msvcBin\cl.exe"
)
if (-not $Stub) {
    $cmakeArgs += "-DQTTS_CUDA_ARCH=$Arch"
    $cmakeArgs += "-DCMAKE_CUDA_COMPILER=$cuda\bin\nvcc.exe"
    # nvcc 自己找宿主 cl.exe 依赖 PATH 与注册表，在 CI runner 上不可靠。
    # 显式给出来，CMake 的 CUDA compiler-id 探测会把它转成 -ccbin。
    $cmakeArgs += "-DCMAKE_CUDA_HOST_COMPILER=$msvcBin\cl.exe"
}

$logDir = Join-Path $root 'build/logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

Write-Host "==> configure ($Config, CUDA=$withCuda)"
$cfgLog = Join-Path $logDir 'configure.log'
# 注意：native 命令的 stderr 在 $ErrorActionPreference='Stop' 下被包成
# NativeCommandError，配合 2>&1 会直接终止脚本（cmake 的告警都走 stderr）。
# 所以这里临时降级为 Continue，只在事后看 $LASTEXITCODE。
$prevEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& $cmakeExe @cmakeArgs 2>&1 | Tee-Object -FilePath $cfgLog
$cfgRc = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($cfgRc -ne 0) {
    # 只抓「CMake Error」开头的骨架行，再补一段 nvcc 直探。CI 上没有任何
    # 额外通道可看日志，注解就是唯一出口，所以这里必须一次说清。
    $errLines = @(Select-String -Path $cfgLog -Pattern 'CMake Error|nvcc fatal|error :|Unsupported|not found' |
                  Select-Object -First 4 | ForEach-Object { $_.Line })
    foreach ($line in $errLines) { Emit-Error "configure: $line" }

    if ($cuda) {
        $probeCu = Join-Path $logDir 'probe.cu'
        $probeObj = Join-Path $logDir 'probe.obj'
        $probeLog = Join-Path $logDir 'probe.log'
        'extern "C" __global__ void qtts_probe_kernel(void) { }' |
            Set-Content -Path $probeCu -Encoding ascii
        $ErrorActionPreference = 'Continue'
        & "$cuda\bin\nvcc.exe" -ccbin "$msvcBin\cl.exe" -c $probeCu -o $probeObj 2>&1 |
            Tee-Object -FilePath $probeLog
        $probeRc = $LASTEXITCODE
        $ErrorActionPreference = $prevEap
        if ($probeRc -ne 0) {
            foreach ($line in (Get-Tail $probeLog 5)) { Emit-Error "nvcc probe: $line" }
            Emit-Error "nvcc -ccbin '$msvcBin\cl.exe' failed (exit $probeRc)"
        } else {
            Emit-Error "nvcc alone works, but CMake CUDA detection failed"
        }
    }
    if ($errLines.Count -eq 0) {
        foreach ($line in (Get-Tail $cfgLog 6)) { Emit-Error "configure tail: $line" }
    }
    Emit-Error "cmake configure failed (exit $cfgRc)"
    exit 1
}

Write-Host '==> build'
$bldLog = Join-Path $logDir 'build.log'
$ErrorActionPreference = 'Continue'
& $cmakeExe --build $build --parallel 2>&1 | Tee-Object -FilePath $bldLog
$bldRc = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($bldRc -ne 0) {
    $errs = @(Select-String -Path $bldLog -Pattern 'error|Error|错误' |
              Select-Object -Last 8 | ForEach-Object { $_.Line })
    if ($errs.Count -eq 0) { $errs = Get-Tail $bldLog 12 }
    foreach ($line in $errs) { Emit-Error "build: $line" }
    Emit-Error "cmake build failed (exit $bldRc)"
    exit 1
}

$dll = Join-Path $root 'artifacts/native/Windows-AMD64/Qwen3TTSNative.dll'
if (-not (Test-Path $dll)) {
    Emit-Error "artifact not found: $dll"
    exit 1
}
$item = Get-Item $dll
Write-Host ("==> OK {0} ({1:N0} bytes)" -f $item.FullName, $item.Length)

