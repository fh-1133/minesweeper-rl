param(
    [string]$RunDir = 'research_round3',
    [string]$Config = 'research_round3_config.json',
    [string]$Hours,
    [string]$WindowStart,
    [ValidateSet('1', '2')][string]$Threads,
    [ValidateSet('idle', 'below_normal', 'normal')][string]$Priority,
    [switch]$Unlimited
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$Workspace = $PSScriptRoot
$Python = Join-Path $Workspace '.venv\Scripts\python.exe'
$RunPath = [System.IO.Path]::GetFullPath((Join-Path $Workspace $RunDir))
if (-not $RunPath.StartsWith($Workspace + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'The run directory must be inside the workspace.'
}
$LogDirectory = Join-Path $RunPath 'logs'
New-Item -Path $LogDirectory -ItemType Directory -Force | Out-Null
$LaunchLog = Join-Path $LogDirectory ('launcher-{0}-{1}.log' -f (Get-Date -Format 'yyyyMMdd-HHmmss'), $PID)
$LaunchArgs = @('-X', 'utf8', '-u', 'auto_research.py', '--run-dir', ('"{0}"' -f $RunPath), '--config', ('"{0}"' -f $Config))
if ($Hours) { $LaunchArgs += @('--hours', $Hours) }
if ($WindowStart) { $LaunchArgs += @('--window-start', $WindowStart) }
if ($Threads) { $LaunchArgs += @('--threads', $Threads) }
if ($Priority) { $LaunchArgs += @('--priority', $Priority) }
if ($Unlimited) { $LaunchArgs += '--unlimited' }
$Process = Start-Process -FilePath $Python -ArgumentList $LaunchArgs `
    -WorkingDirectory $Workspace -WindowStyle Hidden -RedirectStandardError $LaunchLog -PassThru
[PSCustomObject]@{ LauncherProcessId = $Process.Id; StatusFile = (Join-Path $RunPath 'status.json'); LaunchLog = $LaunchLog } |
    ConvertTo-Json -Compress
