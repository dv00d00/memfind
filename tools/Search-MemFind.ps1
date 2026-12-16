#requires -Version 7.2
[CmdletBinding()]
param(
    [Parameter(Mandatory, Position=0)][ValidateScript({ ![string]::IsNullOrWhiteSpace($_) })][string]$Query,
    [ValidateRange(1,100)][int]$K = 5,
    [string]$Store = $env:MEMFIND_STORE,
    [string]$Exe = 'memfind.exe',
    [switch]$RequireHost
)

$ErrorActionPreference = 'Stop'
if (!$IsWindows) { throw 'Resident pipe discovery requires Windows' }
if (!$Store) { $Store = "$env:LOCALAPPDATA\memfind\memory" }
if ($Store -eq '~' -or $Store -match '^~[\\/]') { $Store = $HOME + $Store.Substring(1) }
$Store = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath([Environment]::ExpandEnvironmentVariables($Store))
$path = [IO.Path]::TrimEndingDirectorySeparator($Store).ToUpperInvariant()
$key = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($path))).Substring(0,16).ToLowerInvariant()
$pattern = "search-v1-cpu-memfind-gemma-$([Environment]::UserName)-$key-*"
$options = [IO.Pipes.PipeOptions]::CurrentUserOnly -bor [IO.Pipes.PipeOptions]::Asynchronous
$pipe = $null
$timeout = [Threading.CancellationTokenSource]::new(5000)
try {
    $names = [IO.Directory]::GetFiles('\\.\pipe\', $pattern)
    if ($names.Length -ne 1) { throw "Expected one matching host, found $($names.Length)" }
    $pipe = [IO.Pipes.NamedPipeClientStream]::new('.', [IO.Path]::GetFileName($names[0]), 'InOut', $options)
    $pipe.Connect(250)
    $request = @{query=$Query; k=$K} | ConvertTo-Json -Compress
    $bytes = [Text.Encoding]::UTF8.GetBytes($request + [char]10)
    if ($bytes.Length -gt 16384) { throw 'Request exceeds the pipe limit' }
    [void]$pipe.WriteAsync($bytes, 0, $bytes.Length, $timeout.Token).GetAwaiter().GetResult()
    $reader = [IO.StreamReader]::new($pipe, [Text.Encoding]::UTF8)
    $reply = $reader.ReadLineAsync().WaitAsync($timeout.Token).GetAwaiter().GetResult() | ConvertFrom-Json
    if ($null -eq $reply.hits) { throw "Search unavailable ($($reply.error))" }
    Write-Verbose 'MemFind resident search'
    $reply.hits
    return
} catch {
    if ($RequireHost) { throw }
    Write-Verbose "MemFind offline CLI fallback ($($_.Exception.Message))"
} finally {
    $timeout.Dispose()
    if ($pipe) { $pipe.Dispose() }
}

$arguments = @('--store', $Store, '--chats', '--model', 'gemma', '--offline', '-k', $K, '--json', '--', $Query)
& $Exe @arguments | ForEach-Object { $_ | ConvertFrom-Json }
if ($LASTEXITCODE) { throw "MemFind exited with code $LASTEXITCODE" }
