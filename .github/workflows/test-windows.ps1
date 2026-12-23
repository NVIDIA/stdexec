param(
	[string]$BuildDirectory="build",
	[string]$Compiler="cl",
	[string]$Config="Debug"
)

function Invoke-NativeCommand($Command) {
	& $Command $Args

	if (!$?) {
		throw "${Command}: $LastExitCode"
	}
}

Set-Location -Path "$PSScriptRoot/../.." -PassThru

if (Test-Path -PathType Container $BuildDirectory) {
	Remove-Item -Recurse $BuildDirectory | Out-Null
}
New-Item -ItemType Directory $BuildDirectory | Out-Null

# Fetching dependencies at configure time fails now and then because of
# transient network errors (a 5xx from github.com, an empty download, ...).
# Retry the configure step when that is the cause; any other error is final.
# Same patterns as retry-configure.sh.
function Invoke-CMakeConfigure($Directory) {
	$transient = 'returned error: (429|5[0-9]{2})' +
		'|hash mismatch \[got=d41d8cd98f00b204e9800998ecf8427e' +
		"|Could not resolve host|Couldn't connect|Failed to connect" +
		'|Connection (timed out|reset)|Operation timed out|Timeout was reached' +
		'|SSL_(ERROR|read)|SSL connect error|Empty reply from server' +
		'|Recv failure|Send failure|early EOF|RPC failed|unexpected disconnect'
	$attempts = 4
	$log = New-TemporaryFile
	try {
		for ($attempt = 1; $attempt -le $attempts; ++$attempt) {
			& cmake $Args 2>&1 | Tee-Object -FilePath $log
			if ($LASTEXITCODE -eq 0) { return }
			if ($attempt -eq $attempts -or -not (Select-String -Path $log -Pattern $transient -Quiet)) {
				throw "cmake: $LASTEXITCODE"
			}
			$delay = 15 * $attempt
			Write-Host "::warning::configure failed on a transient network error (attempt $attempt/$attempts); retrying in ${delay}s"
			Remove-Item -Recurse -Force $Directory
			New-Item -ItemType Directory $Directory | Out-Null
			Start-Sleep -Seconds $delay
		}
	} finally {
		Remove-Item -Force $log
	}
}

Invoke-CMakeConfigure $BuildDirectory -B $BuildDirectory -G Ninja `
	"-DCMAKE_BUILD_TYPE=$Config" `
	"-DCMAKE_VERBOSE_MAKEFILE:BOOL=ON" `
	"-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT:STRING=Embedded" `
	"-DCMAKE_CXX_FLAGS:STRING=/fsanitize=address /EHsc" `
	"-DSTDEXEC_ENABLE_ASIO:BOOL=TRUE" `
	"-DSTDEXEC_ASIO_IMPLEMENTATION:STRING=boost" `
	"-DSTDEXEC_BUILD_TESTS:BOOL=TRUE" .
Invoke-NativeCommand cmake --build $BuildDirectory

# Print sccache stats, if the image's compiler launcher is in use.
if (Get-Command sccache -ErrorAction SilentlyContinue) {
	sccache --show-stats
}

# Verify that public headers are self-contained, same as the Linux CI job.
# This is the only job in CI where WIN32 is true, so it's the only place
# exec/windows/filetime_clock.hpp and exec/windows/windows_thread_pool.hpp
# (SKIP_LINTING'd everywhere else per CMakeLists.txt) actually get compiled
# and checked. Gated to Debug so it doesn't run twice per compiler/toolset
# pairing, matching the "run once" approach on the Linux side.
if ($Config -eq "Debug") {
	Invoke-NativeCommand cmake --build $BuildDirectory --target all_verify_interface_header_sets
}

Invoke-NativeCommand ctest --test-dir $BuildDirectory --output-on-failure --verbose --timeout 60
