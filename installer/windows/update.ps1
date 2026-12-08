# "Aggiorna MarineChat": installs the latest GitHub release over the current one by running that release's own
# installer with -Quiet. data\ (models, documents, cache, .env) is kept. Copied next to app\ by install.ps1.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Repo = 'Nicogs43/ChatBot-RAG-CPU'
$MC = Join-Path $env:LOCALAPPDATA 'MarineChat'

function Stop-MarineChat {
    # The chat runs on the Python of app\.venv; it must stop before app\ is replaced.
    $venv = Join-Path $MC 'app\.venv'
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
        Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($venv, [StringComparison]::OrdinalIgnoreCase) } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
}

function Exit-WithMessage([string]$Text, [string]$Color = 'White', [int]$Code = 0) {
    Write-Host $Text -ForegroundColor $Color
    Read-Host 'Premi Invio per chiudere' | Out-Null
    exit $Code
}

Write-Host 'Cerco aggiornamenti di MarineChat...'
try {
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -UseBasicParsing -TimeoutSec 30
}
catch {
    Exit-WithMessage "Nessuna connessione a internet: MarineChat resta com'è." 'Yellow'
}

$installed = $null
$infoPath = Join-Path $MC 'installed.json'
if (Test-Path $infoPath) { $installed = (Get-Content -Raw $infoPath | ConvertFrom-Json).tag }
if ($release.tag_name -eq $installed) {
    Exit-WithMessage "MarineChat è già aggiornato ($installed)." 'Green'
}

$asset = $release.assets | Where-Object { $_.name -eq 'MarineChat-Installer.zip' } | Select-Object -First 1
if (-not $asset) { Exit-WithMessage "La versione $($release.tag_name) non ha ancora un installer: riprova più tardi." 'Yellow' }

$work = Join-Path $env:TEMP "marinechat-update-$($release.tag_name)"
if (Test-Path $work) { Remove-Item -Recurse -Force $work }
New-Item -ItemType Directory -Force $work | Out-Null
try {
    $zip = Join-Path $work 'installer.zip'
    Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zip -UseBasicParsing
    Expand-Archive -Force $zip $work
}
catch {
    Exit-WithMessage "Non riesco a scaricare l'aggiornamento: MarineChat resta com'è." 'Yellow'
}

Write-Host "Aggiorno MarineChat da $installed a $($release.tag_name). Se la chat è aperta verrà chiusa."
Stop-MarineChat
& (Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe') -NoProfile -ExecutionPolicy Bypass `
    -File (Join-Path $work 'install.ps1') -Quiet
$code = $LASTEXITCODE
Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
if ($code -eq 0) {
    Exit-WithMessage "Aggiornato a $($release.tag_name)." 'Green'
}
exit $code  # install.ps1 has already shown the error and waited for Enter
