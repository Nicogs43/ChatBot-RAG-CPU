# "Disinstalla MarineChat": removes the shortcuts and the MarineChat folder, optionally keeping data\ (models and
# documents) so that a later installation does not download them again. Copied next to app\ by install.ps1.
param(
    # Overridable for the tests, which must not touch the real shortcuts.
    [string]$Desktop = [Environment]::GetFolderPath('Desktop'),
    [string]$StartMenu = (Join-Path ([Environment]::GetFolderPath('Programs')) 'MarineChat')
)
$ErrorActionPreference = 'Stop'

$MC = Join-Path $env:LOCALAPPDATA 'MarineChat'

function Read-YesNo([string]$Question) {
    while ($true) {
        $answer = (Read-Host "$Question (S/N)").Trim().ToUpper()
        if ($answer -in 'S', 'SI', 'SÌ', 'Y') { return $true }
        if ($answer -in 'N', 'NO') { return $false }
    }
}

if (-not (Read-YesNo 'Vuoi disinstallare MarineChat?')) { exit 0 }
$keepData = Read-YesNo 'Vuoi tenere i modelli e i documenti scaricati?'

# Stop a running chat, otherwise its files cannot be deleted. app\.venv\Scripts\python.exe is only uv's venv launcher:
# the real interpreter is a child process from uv\python, so match every Python under $MC and kill whole trees.
$prefix = $MC.TrimEnd('\') + '\'
Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" |
    Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase) } |
    ForEach-Object { & cmd.exe /c "taskkill /PID $($_.ProcessId) /T /F >nul 2>&1" }

foreach ($name in 'MarineChat.lnk', 'Aggiorna MarineChat.lnk') {
    Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $Desktop $name)
}
Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $StartMenu

# This script lives in $MC and the shortcut starts it there: leave the folder first, then delete everything but data\
# when asked to keep it. Set-Location alone does not move the process's working directory, which keeps $MC locked.
Set-Location $env:TEMP
[Environment]::CurrentDirectory = $env:TEMP
try {
    if ($keepData) {
        Get-ChildItem -Force $MC | Where-Object { $_.Name -ne 'data' } | Remove-Item -Recurse -Force
        Write-Host "MarineChat è stato disinstallato. Modelli e documenti sono rimasti in $(Join-Path $MC 'data')." -ForegroundColor Green
    }
    else {
        Remove-Item -Recurse -Force $MC
        Write-Host 'MarineChat è stato disinstallato.' -ForegroundColor Green
    }
}
catch {
    Write-Host "Non sono riuscito a cancellare tutto: $($_.Exception.Message)" -ForegroundColor Yellow
    Write-Host "Puoi cancellare a mano la cartella $MC."
}
Read-Host 'Premi Invio per chiudere' | Out-Null
