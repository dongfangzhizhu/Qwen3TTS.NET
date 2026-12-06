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
if (-not $cmakeExe) { throw '找不到 cmake（需要 CMake >= 3.20 在 PATH 上）' }

$msvcBin = Find-MsvcTools
# cl.exe 在 <VC root>\bin\Hostx64\x64 下，VC root 是 ...\VC\Tools\MSVC\<ver>
$msvcRoot = $msvcBin -replace '\\bin\\Hostx64\\x64$', ''
$sdkInc = 'C:\Program Files (x86)\Windows Kits\10\Include'
$sdkLib = 'C:\Program Files (x86)\Windows Kits\10\Lib'
$sdkVer = Find-SdkVersion
$cuda = if ($Stub) { $null } else { Find-Cuda }
if (-not $Stub -and -not $cuda) { throw '找不到 CUDA Toolkit（可用 -Stub 跳过）' }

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
$sdkBin = Join-Path 'C:\Program Files (x86)\Windows Kits\10\bin' "$sdkVer\x64"
$toolDirs = @($msvcBin, $sdkBin)
if ($cuda) { $toolDirs += (Join-Path $cuda 'bin') }
$env:PATH = ($toolDirs -join ';') + ';' + $env:PATH

Write-Host "==> MSVC   $msvcBin"
Write-Host "==> SDK    $sdkVer"
if ($cuda) { Write-Host "==> CUDA   $cuda" }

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
}

Write-Host "==> configure ($Config, CUDA=$withCuda)"
& $cmakeExe @cmakeArgs
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed ($LASTEXITCODE)" }

Write-Host '==> build'
& $cmakeExe --build $build --parallel
if ($LASTEXITCODE -ne 0) { throw "cmake build failed ($LASTEXITCODE)" }

$dll = Join-Path $root 'artifacts/native/Windows-AMD64/Qwen3TTSNative.dll'
if (-not (Test-Path $dll)) { throw "未找到产物: $dll" }
$item = Get-Item $dll
Write-Host ("==> OK {0} ({1:N0} bytes)" -f $item.FullName, $item.Length)
