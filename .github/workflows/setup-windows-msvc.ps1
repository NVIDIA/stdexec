param(
	# Which Visual Studio Build Tools to install: "2022" (MSVC 14.4x) or "2026" (MSVC 14.5x).
	[Parameter(Mandatory=$true)][ValidateSet("2022", "2026")][string]$VsYear,
	# Optional: a side-by-side MSVC toolset to install (a VS component id) and select (e.g. "14.43").
	[string]$ToolsetComponent="",
	[string]$Toolset="",
	[string]$InstallPath="C:\BuildTools"
)

# Installs the Visual Studio Build Tools on a runner that doesn't have them (NVIDIA's
# self-hosted Windows runners ship git and pwsh, but no Visual Studio), then makes the
# developer environment (cl, link, cmake, ninja, ...) available to the rest of the job.
#
# This is much smaller than the rapidsai/devcontainers Windows images, which bundle a
# CUDA toolkit this repo's CPU jobs don't need and take about 10 minutes to pull.

$ErrorActionPreference = "Stop"

# aka.ms names the channels differently: VS 2022's is "17/release", VS 2026's "18/stable".
# (An unknown channel redirects to a web page, not an error, so the download is checked below.)
$channel = @{ "2022" = "17/release"; "2026" = "18/stable" }[$VsYear]

# Just what the build needs: the compiler and libraries, a Windows SDK, the ASan runtime
# (the Windows job builds with /fsanitize=address), and the CMake and Ninja that come with
# Visual Studio.
$components = @(
	"Microsoft.VisualStudio.Component.Windows11SDK.26100",
	"Microsoft.VisualStudio.Component.VC.ASAN",
	"Microsoft.VisualStudio.Component.VC.CMake.Project"
)
if ($ToolsetComponent) {
	$components += $ToolsetComponent
} else {
	$components += "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
}

$installer = Join-Path $env:RUNNER_TEMP "vs_buildtools.exe"
Write-Host "::group::Installing the Visual Studio $VsYear Build Tools"
$sw = [System.Diagnostics.Stopwatch]::StartNew()
curl.exe -fSL --retry 3 --retry-all-errors -o $installer "https://aka.ms/vs/$channel/vs_buildtools.exe"
if ($LASTEXITCODE -ne 0) { throw "Failed to download vs_buildtools.exe (exit $LASTEXITCODE)" }
# Windows executables start with "MZ"; anything else is an error page.
$magic = [System.Text.Encoding]::ASCII.GetString([System.IO.File]::ReadAllBytes($installer)[0..1])
if ($magic -ne "MZ") { throw "https://aka.ms/vs/$channel/vs_buildtools.exe did not download an executable" }
Write-Host ("Downloaded the bootstrapper in {0:n0}s" -f $sw.Elapsed.TotalSeconds)

$arguments = @("--quiet", "--wait", "--norestart", "--nocache", "--installPath", $InstallPath)
foreach ($component in $components) { $arguments += "--add", $component }
$proc = Start-Process -FilePath $installer -ArgumentList $arguments -PassThru -Wait -NoNewWindow
Remove-Item -Force $installer -ErrorAction SilentlyContinue
Write-Host ("Installer finished with exit code {0} after {1:n0}s" -f $proc.ExitCode, $sw.Elapsed.TotalSeconds)
Write-Host "::endgroup::"

# 3010 means success, with a reboot pending; the tools are usable without one.
if ($proc.ExitCode -ne 0 -and $proc.ExitCode -ne 3010) {
	# The installer's own logs say what went wrong.
	Get-ChildItem -Path $env:TEMP -Filter "dd_*.log" -ErrorAction SilentlyContinue |
		Sort-Object LastWriteTime | Select-Object -Last 2 | ForEach-Object {
			Write-Host "::group::$($_.FullName)"
			Get-Content $_.FullName -Tail 100
			Write-Host "::endgroup::"
		}
	throw "vs_buildtools.exe failed with exit code $($proc.ExitCode)"
}

# Run VsDevCmd (unlike vcvarsall, it also puts Visual Studio's CMake and Ninja on PATH) in
# cmd, then carry the environment it set up over to this process and to the later steps.
$devCmdArgs = "-arch=x64 -host_arch=x64 -no_logo"
if ($Toolset) { $devCmdArgs += " -vcvars_ver=$Toolset" }
$vsDevCmd = Join-Path $InstallPath "Common7\Tools\VsDevCmd.bat"
$before = @{}
Get-ChildItem Env: | ForEach-Object { $before[$_.Name] = $_.Value }
$lines = cmd.exe /c "$vsDevCmd $devCmdArgs && set"
if ($LASTEXITCODE -ne 0) { throw "VsDevCmd.bat failed: $LASTEXITCODE`n$lines" }

foreach ($line in $lines) {
	if ($line -notmatch '^([^=]+)=(.*)$') { continue }
	$name, $value = $Matches[1], $Matches[2]
	if ($before[$name] -eq $value) { continue }
	if ($name -eq "Path") {
		# PATH goes to GITHUB_PATH, so the runner prepends the new entries itself.
		$old = @($before["Path"] -split ';')
		foreach ($dir in ($value -split ';')) {
			if ($dir -and $old -notcontains $dir) { Add-Content -Path $env:GITHUB_PATH -Value $dir }
		}
	} else {
		Add-Content -Path $env:GITHUB_ENV -Value "$name=$value"
	}
	[Environment]::SetEnvironmentVariable($name, $value)
}

# Show what we got.
Write-Host "::group::Toolchain"
$cl = & cl.exe 2>&1 | Select-Object -First 1
Write-Host $cl
cmake --version | Select-Object -First 1
Write-Host "ninja $(ninja --version)"
Write-Host "::endgroup::"
