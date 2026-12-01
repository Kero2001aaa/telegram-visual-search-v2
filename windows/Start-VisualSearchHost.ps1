# Keep this launcher ASCII-only so Windows PowerShell 5.1 can parse it
# even when downloaded by a legacy CMD/PowerShell encoding combination.
[CmdletBinding()]
param(
    [string]$RootPath = 'G:\Visual Search',
    [string]$AppUrl = 'https://telegram-visual-search-v2.onrender.com',
    [switch]$PrepareOnly,
    [switch]$KeepAwake
)

$ErrorActionPreference = 'Stop'

function Resolve-VisualSearchBrowser {
    $programFiles = [Environment]::GetFolderPath('ProgramFiles')
    $programFilesX86 = [Environment]::GetEnvironmentVariable('ProgramFiles(x86)')
    $localAppData = [Environment]::GetFolderPath('LocalApplicationData')

    $candidates = @(
        (Join-Path $programFiles 'Google\Chrome\Application\chrome.exe'),
        (Join-Path $programFilesX86 'Google\Chrome\Application\chrome.exe'),
        (Join-Path $localAppData 'Google\Chrome\Application\chrome.exe'),
        (Join-Path $programFiles 'Microsoft\Edge\Application\msedge.exe'),
        (Join-Path $programFilesX86 'Microsoft\Edge\Application\msedge.exe'),
        (Join-Path $localAppData 'Microsoft\Edge\Application\msedge.exe')
    ) | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) }

    if (-not $candidates) {
        throw 'Google Chrome or Microsoft Edge was not found. Install one of them, then run this launcher again.'
    }

    return $candidates[0]
}

function Initialize-VisualSearchFolders {
    param([Parameter(Mandatory)][string]$Path)

    $fullPath = [System.IO.Path]::GetFullPath($Path)
    $driveRoot = [System.IO.Path]::GetPathRoot($fullPath)

    if (-not (Test-Path -LiteralPath $driveRoot -PathType Container)) {
        throw "Drive root '$driveRoot' is not available. Make sure drive G: is connected."
    }

    $null = New-Item -ItemType Directory -Path $fullPath -Force
    foreach ($folder in @('BrowserProfile', 'BrowserCache', 'Models', 'Logs', 'Backups')) {
        $null = New-Item -ItemType Directory -Path (Join-Path $fullPath $folder) -Force
    }

    return [pscustomobject]@{
        RootPath     = $fullPath
        ProfilePath  = Join-Path $fullPath 'BrowserProfile'
        BrowserCache = Join-Path $fullPath 'BrowserCache'
        ModelsPath   = Join-Path $fullPath 'Models'
        LogsPath     = Join-Path $fullPath 'Logs'
        BackupsPath  = Join-Path $fullPath 'Backups'
    }
}

if ([string]::IsNullOrWhiteSpace($AppUrl)) {
    throw 'AppUrl cannot be empty.'
}

$parsedUrl = $null
if (-not [Uri]::TryCreate($AppUrl, [UriKind]::Absolute, [ref]$parsedUrl) -or $parsedUrl.Scheme -ne 'https') {
    throw 'AppUrl must be an absolute HTTPS URL.'
}

$paths = Initialize-VisualSearchFolders -Path $RootPath

Write-Host ''
Write-Host 'Telegram Visual Search - Laptop Host' -ForegroundColor Cyan
Write-Host "Root:      $($paths.RootPath)"
Write-Host "Profile:   $($paths.ProfilePath)"
Write-Host "Model dir: $($paths.ModelsPath)"
Write-Host ''

if ($PrepareOnly) {
    Write-Host 'Folders are ready. Browser launch was skipped (PrepareOnly).' -ForegroundColor Green
    return
}

$browser = Resolve-VisualSearchBrowser
$arguments = @(
    ('--user-data-dir="' + $paths.ProfilePath + '"'),
    ('--disk-cache-dir="' + $paths.BrowserCache + '"'),
    ('--app="' + $AppUrl + '"'),
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows'
)

Write-Host "Browser:   $browser"
Write-Host 'Telegram session, model cache, and site data will be stored in BrowserProfile on drive G:.'
Write-Host 'Keep this host browser window open while indexing and analysis are running.'
if ($KeepAwake) {
    Write-Host 'KeepAwake: Windows system sleep is temporarily suppressed while this host browser process is running.'
}
Write-Host ''

$browserProcess = Start-Process -FilePath $browser -ArgumentList $arguments -PassThru
if ($KeepAwake) {
    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED. Display sleep remains allowed.
    # SetThreadExecutionState applies to the calling thread; this launcher keeps that thread alive while the browser runs.
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class TVSPowerManagement {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
"@
    $executionStateContinuous = [uint32]2147483648
    $executionStateSystemRequired = [uint32]1
    $flags = $executionStateContinuous -bor $executionStateSystemRequired
    $result = [TVSPowerManagement]::SetThreadExecutionState($flags)
    if ($result -eq 0) {
        throw 'Windows could not enable the temporary KeepAwake request.'
    }
    try {
        while (-not $browserProcess.HasExited) {
            [void]$browserProcess.WaitForExit(5000)
            $browserProcess.Refresh()
        }
    }
    finally {
        # ES_CONTINUOUS alone clears this process's execution-state request.
        [void][TVSPowerManagement]::SetThreadExecutionState($executionStateContinuous)
    }
}
