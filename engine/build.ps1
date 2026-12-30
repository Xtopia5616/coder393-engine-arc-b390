#Requires -Version 7.2
<#
Build the Windows x64 server from pinned upstream source. Run with pwsh -File
so the developer shell's environment stays local to the build process.
#>
[CmdletBinding()]
param(
    [switch]$PrepareOnly,
    [switch]$ConfigureOnly,
    [ValidateRange(1, 128)][int]$Jobs = 4,
    [string]$WorkDir = (Join-Path $PSScriptRoot '../build'),
    [string]$RuntimeDir = (Join-Path $PSScriptRoot '../runtime'),
    [string]$ShadercRoot,
    [string]$VulkanInclude,
    [string]$VulkanLibrary
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$tag = 'b13681'
$commit = '1d113fe07aaf9ab8cd2348b386df10c6df711374'
$upstream = 'https://github.com/ggml-org/llama.cpp.git'
$work = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($WorkDir)
$runtime = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RuntimeDir)
$source = Join-Path $work 'llama.cpp'
$build = Join-Path $work 'cmake'
$patch = Join-Path $PSScriptRoot 'llama.cpp.patch'
$overlay = Join-Path $PSScriptRoot 'src'

function Invoke-B390Tool {
    param([string]$Tool, [string[]]$Options)
    & $Tool @Options
    if ($LASTEXITCODE -ne 0) { throw "$Tool exited with code $LASTEXITCODE" }
}

function Set-B390Source {
    if (-not (Test-Path -LiteralPath $source)) {
        Invoke-B390Tool git @('clone', '--config', 'core.autocrlf=false', '--depth', '1',
            '--single-branch', '--branch', $tag, $upstream, $source)
    }
    if (-not (Test-Path -LiteralPath (Join-Path $source '.git'))) {
        throw "Expected the pinned llama.cpp Git checkout at $source. Choose another -WorkDir."
    }
    $head = Invoke-B390Tool git @('-C', $source, 'rev-parse', 'HEAD')
    if ($head -cne $commit) { throw "Wrong upstream commit $head (expected $commit)" }

    # Check for unexpected collisions before changing anything in a reused checkout.
    $files = Get-ChildItem -LiteralPath $overlay -File -Recurse
    $pending = foreach ($file in $files) {
        $relative = [IO.Path]::GetRelativePath($overlay, $file.FullName)
        $dest = Join-Path $source $relative
        if (-not (Test-Path -LiteralPath $dest)) {
            [pscustomobject]@{ Source = $file.FullName; Target = $dest }
        } elseif ((Get-FileHash -LiteralPath $dest).Hash -ne (Get-FileHash -LiteralPath $file.FullName).Hash) {
            throw "Refusing to overwrite different file $dest. Choose a fresh -WorkDir."
        }
    }

    $apply = @('-c', 'core.autocrlf=false', '-C', $source, 'apply', '--whitespace=error')
    & git @apply --reverse --check $patch 2>$null
    if ($LASTEXITCODE -ne 0) {
        Invoke-B390Tool git ($apply + @('--check', $patch))
        Invoke-B390Tool git ($apply + @($patch))
    }
    foreach ($file in $pending) {
        [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($file.Target))
        [IO.File]::Copy($file.Source, $file.Target, $false)
    }
    Write-Host "Prepared $source ($tag, $commit)"
}

function Enter-B390Tools {
    if (-not $IsWindows -or [Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'X64') {
        throw 'The server build requires Windows x64.'
    }
    $finder = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        if (-not (Test-Path -LiteralPath $finder)) { throw 'Install Visual Studio with the C++ desktop workload.' }
        $vs = Invoke-B390Tool $finder @('-latest', '-products', '*', '-requires',
            'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath')
        if (-not $vs) { throw 'No Visual Studio C++ x64 toolchain found.' }
        Import-Module (Join-Path $vs 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
        Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
    }
    if ($env:VSCMD_ARG_TGT_ARCH -and $env:VSCMD_ARG_TGT_ARCH -ne 'x64') {
        throw 'Open a fresh PowerShell or an x64 developer shell.'
    }
    if (-not (Get-Command ninja.exe -ErrorAction SilentlyContinue) -and $env:VSINSTALLDIR) {
        $ninja = Join-Path $env:VSINSTALLDIR 'Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja'
        $env:PATH = "$ninja;$env:PATH"
    }
    foreach ($tool in @('cl.exe','ninja.exe','cmake.exe','python.exe')) {
        if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "Missing build dependency $tool" }
    }
}

Set-B390Source
if ($PrepareOnly) { return }
Enter-B390Tools
$env:CMAKE_BUILD_PARALLEL_LEVEL = "$Jobs"
$options = @('-G', 'Ninja', '-S', $source, '-B', $build,
    "-DCMAKE_PROJECT_llama.cpp_INCLUDE:FILEPATH=$PSScriptRoot/msvc-includes.cmake",
    '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_SHARED_LIBS=ON', '-DGGML_BACKEND_DL=ON',
    '-DGGML_NATIVE=OFF', '-DGGML_VULKAN=ON', '-DGGML_VULKAN_SHADERC_SHARED=OFF',
    '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_APP=OFF',
    '-DLLAMA_OPENSSL=OFF', '-DLLAMA_USE_PREBUILT_UI=OFF', '-DLLAMA_BUILD_UI=OFF')
if ($ShadercRoot) {
    $ShadercRoot = (Resolve-Path -LiteralPath $ShadercRoot).Path
    foreach ($file in @('include/shaderc/shaderc.h', 'lib/Release/shaderc_combined.lib')) {
        if (-not (Test-Path -LiteralPath (Join-Path $ShadercRoot $file))) { throw "Missing $file in -ShadercRoot" }
    }
}
$options += "-DB390_SHADERC_ROOT:PATH=$ShadercRoot"
if ($VulkanInclude) { $options += "-DVulkan_INCLUDE_DIR:PATH=$((Resolve-Path -LiteralPath $VulkanInclude).Path)" }
if ($VulkanLibrary) { $options += "-DVulkan_LIBRARY:FILEPATH=$((Resolve-Path -LiteralPath $VulkanLibrary).Path)" }
Invoke-B390Tool cmake $options
if ($ConfigureOnly) { return }
Invoke-B390Tool cmake @('--build', $build, '--target', 'llama-server', 'ggml-vulkan', 'ggml-cpu', '--parallel', "$Jobs")

$bin = Join-Path $build 'bin'
$artifacts = @('llama-server.exe', 'llama-server-impl.dll', 'llama-common.dll', 'llama.dll',
    'ggml.dll', 'ggml-base.dll', 'ggml-cpu.dll', 'ggml-vulkan.dll', 'mtmd.dll')
foreach ($name in $artifacts) {
    if (-not (Test-Path -LiteralPath (Join-Path $bin $name) -PathType Leaf)) { throw "Missing built file $name" }
}
[void][IO.Directory]::CreateDirectory($runtime)
foreach ($name in $artifacts) {
    Copy-Item -LiteralPath (Join-Path $bin $name) -Destination $runtime -Force
}
Invoke-B390Tool (Join-Path $runtime 'llama-server.exe') @('--version')
Copy-Item -LiteralPath (Join-Path $PSScriptRoot '../VERSION') -Destination $runtime -Force
Write-Host "Built Coder393 backend in $runtime"
