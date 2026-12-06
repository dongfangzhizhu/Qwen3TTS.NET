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
#
# 机器上常同时装多个 MSVC 工具集（例如 VS2022 的 14.4x 与 VS2026 的 14.5x）。
# nvcc 的 cudafe++ 并不总能适配最新的工具集（实测 VS18 的 14.52 直接
# 0xC0000005 ACCESS_VIOLATION），所以这里不按"版本最大"盲选，而是**用 nvcc
# 实测每个候选**，取第一个能编译的。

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
$logDir = Join-Path $root 'build/logs'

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

# ------------------------------------------------------------------ 定位
function Find-MsvcCandidates {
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
    if ($found.Count -eq 0) { throw 'find cl.exe failed (need MSVC x64 toolchain)' }
    # 新版本优先；能不能用由下面的 nvcc 实测决定
    $dirs = @($found | Sort-Object FullName -Descending | ForEach-Object { $_.DirectoryName } | Select-Object -Unique)
    return $dirs
}

function Find-SdkVersion {
    $inc = 'C:\Program Files (x86)\Windows Kits\10\Include'
    if (-not (Test-Path $inc)) { throw "find Windows SDK failed: $inc" }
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

# 按选定工具集导出 INCLUDE / LIB / PATH。
# rc.exe / mt.exe 在 SDK 的 bin 下，链接阶段生成清单要用；CUDA 13.x 起运行时
# DLL 在 bin\x64，两个目录都要进 PATH。
function Set-ToolchainEnv([string]$msvcBin, [string]$sdkVer, [string]$cuda) {
    $msvcRoot = $msvcBin -replace '\\bin\\Hostx64\\x64$', ''
    $sdkInc = 'C:\Program Files (x86)\Windows Kits\10\Include'
    $sdkLib = 'C:\Program Files (x86)\Windows Kits\10\Lib'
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
    $toolDirs = @($msvcBin, (Join-Path 'C:\Program Files (x86)\Windows Kits\10\bin' "$sdkVer\x64"))
    if ($cuda) {
        $toolDirs += (Join-Path $cuda 'bin')
        $toolDirs += (Join-Path $cuda 'bin\x64')
    }
    $env:PATH = ($toolDirs -join ';') + ';' + $env:PATH
}

$cmakeExe = (Get-Command cmake -ErrorAction SilentlyContinue).Source
if (-not $cmakeExe) { throw 'find cmake failed (need CMake >= 3.20 in PATH)' }

$sdkVer = Find-SdkVersion
$cuda = if ($Stub) { $null } else { Find-Cuda }
if (-not $Stub -and -not $cuda) { throw 'find CUDA Toolkit failed (use -Stub to skip)' }

New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# ---------------------------------------------------------------- 选工具集
$prevEap = $ErrorActionPreference
$candidates = Find-MsvcCandidates
Write-Host "==> MSVC candidates ($($candidates.Count))"
foreach ($c in $candidates) { Write-Host "    $c" }

$msvcBin = $null
if ($Stub) {
    $msvcBin = $candidates[0]
    Set-ToolchainEnv $msvcBin $sdkVer $null
} else {
    $probeCu = Join-Path $logDir 'probe.cu'
    'extern "C" __global__ void qtts_probe_kernel(void) { }' |
        Set-Content -Path $probeCu -Encoding ascii
    $probeLog = Join-Path $logDir 'probe-toolset.log'
    foreach ($cand in $candidates) {
        Set-ToolchainEnv $cand $sdkVer $cuda
        $ErrorActionPreference = 'Continue'
        & "$cuda\bin\nvcc.exe" -ccbin "$cand\cl.exe" -c $probeCu `
            -o (Join-Path $logDir 'probe.obj') 2>&1 | Tee-Object -FilePath $probeLog
        $probeRc = $LASTEXITCODE
        $ErrorActionPreference = $prevEap
        if ($probeRc -eq 0) {
            $msvcBin = $cand
            Write-Host "==> toolset OK: $cand"
            break
        }
        Write-Host "==> toolset FAILED (exit $probeRc): $cand"
        foreach ($line in (Get-Tail $probeLog 2)) { Emit-Error "toolset ${cand}: $line" }
    }
    if (-not $msvcBin) {
        Emit-Error 'every MSVC toolset failed to drive nvcc (see toolset annotations)'
        exit 1
    }
    Set-ToolchainEnv $msvcBin $sdkVer $cuda
}

Write-Host "==> MSVC   $msvcBin"
Write-Host "==> SDK    $sdkVer"
if ($cuda) { Write-Host "==> CUDA   $cuda" }

# ------------------------------------------------------------------ 探针
Write-Host '==> toolchain probe'
# cl.exe / nvcc 的版本文本走 stderr，在 'Stop' 下会被当成异常吞掉，故降级。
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
$ErrorActionPreference = $prevEap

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

Write-Host "==> configure ($Config, CUDA=$withCuda)"
$cfgLog = Join-Path $logDir 'configure.log'
# 注意：native 命令的 stderr 在 $ErrorActionPreference='Stop' 下被包成
# NativeCommandError，配合 2>&1 会直接终止脚本（cmake 的告警都走 stderr）。
# 所以这里临时降级为 Continue，只在事后看 $LASTEXITCODE。
$ErrorActionPreference = 'Continue'
& $cmakeExe @cmakeArgs 2>&1 | Tee-Object -FilePath $cfgLog
$cfgRc = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($cfgRc -ne 0) {
    # CMake 的错误正文在 PowerShell 包装的 stderr 里会被拆成多行，第一梯队
    # 往往是 "CMake Error at ..." 而真正原因在后面几行。按块抓，并滤掉
    # CategoryInfo / 所在位置这些 PS 噪声。
    $lines = @(Get-Content -Path $cfgLog)
    $errBlocks = @()
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -notmatch 'CMake Error at|nvcc fatal|nvcc error') { continue }
        $end = [Math]::Min($i + 5, $lines.Count)
        for ($j = $i; $j -lt $end; $j++) {
            $line = $lines[$j].Trim()
            if (-not $line) { continue }
            if ($line -match 'CategoryInfo|FullyQualifiedErrorId|所在位置|^\+\s') { continue }
            $errBlocks += $line
        }
    }
    foreach ($line in ($errBlocks | Select-Object -First 6)) { Emit-Error "configure: $line" }
    if ($errBlocks.Count -eq 0) {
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
