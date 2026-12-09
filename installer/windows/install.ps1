# MarineChat installer for Windows. Built into MarineChat-Installer.zip by installer/build_installer.py, which fills
# in the placeholders below. Every step can be repeated: running it again resumes an interrupted installation, and
# update.ps1 runs the installer of a newer release with -Quiet to update. data\ is never emptied.
param([switch]$Quiet)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'  # Invoke-WebRequest is very slow with the progress bar on PowerShell 5.1
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Tag = '__MARINECHAT_TAG__'
$UvVersion = '__UV_VERSION__'
$RequiredFreeGb = __REQUIRED_FREE_GB__
$Repo = 'Nicogs43/ChatBot-RAG-CPU'

$MC = Join-Path $env:LOCALAPPDATA 'MarineChat'
$App = Join-Path $MC 'app'
$Data = Join-Path $MC 'data'
$Logs = Join-Path $MC 'logs'
$UvDir = Join-Path $MC 'uv'
$UvExe = Join-Path $UvDir 'uv.exe'
$Python = Join-Path $App '.venv\Scripts\python.exe'

# Keep uv, its cache and the Python it downloads inside MarineChat: nothing outside it is touched.
$env:UV_CACHE_DIR = Join-Path $UvDir 'cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $UvDir 'python'
$env:UV_PYTHON_PREFERENCE = 'only-managed'
$env:UV_NO_CONFIG = '1'
# Same for huggingface_hub: its token/metadata and hf_xet's chunk cache would go to %USERPROFILE%\.cache\huggingface.
# HF_XET_CACHE is set too, so that a value the user set for it does not take precedence over HF_HOME.
$env:HF_HOME = Join-Path $MC 'hf'
$env:HF_XET_CACHE = Join-Path $env:HF_HOME 'xet'

$script:Step = ''

function Write-Step([string]$Text) {
    $script:Step = $Text
    Write-Host ''
    Write-Host "== $Text" -ForegroundColor Cyan
}

function Invoke-Native([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe terminato con codice $LASTEXITCODE" }
}

function Save-Download([string]$Url, [string]$OutFile) {
    $partial = "$OutFile.part"
    Invoke-WebRequest -Uri $Url -OutFile $partial -UseBasicParsing
    Move-Item -Force $partial $OutFile
}

function Test-Requirements {
    Write-Step 'Controllo il computer'
    if (-not [Environment]::Is64BitOperatingSystem) { throw 'MarineChat richiede Windows a 64 bit.' }
    $drive = Get-PSDrive -Name ($env:LOCALAPPDATA.Substring(0, 1))
    $freeGb = [math]::Floor($drive.Free / 1GB)
    $needed = $RequiredFreeGb
    # Already installed: room for the new app\ and its venv. fetch_assets.py then checks the space for the assets
    # against what the new manifest actually still needs to download.
    if (Test-Path (Join-Path $Data 'model')) { $needed = 2 }
    if ($freeGb -lt $needed) {
        throw "Servono almeno $needed GB liberi sul disco $($drive.Name):, ce ne sono $freeGb."
    }
    $ramGb = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
    if ($ramGb -lt 8) {
        Write-Host "Attenzione: questo computer ha $ramGb GB di RAM; MarineChat potrebbe essere molto lento." -ForegroundColor Yellow
    }
    foreach ($site in 'https://github.com', 'https://huggingface.co') {
        try { Invoke-WebRequest -Uri $site -Method Head -UseBasicParsing -TimeoutSec 20 | Out-Null }
        catch { throw "Non riesco a raggiungere $site. Controlla la connessione a internet e riprova." }
    }
}

function Install-Uv {
    Write-Step "Preparo uv $UvVersion"
    if ((Test-Path $UvExe) -and ((& $UvExe --version) -match [regex]::Escape($UvVersion))) { return }
    New-Item -ItemType Directory -Force $UvDir | Out-Null
    $zip = Join-Path $env:TEMP "uv-$UvVersion.zip"
    Save-Download "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip" $zip
    Expand-Archive -Force $zip $UvDir
    Remove-Item $zip
}

function Install-App {
    Write-Step "Scarico MarineChat $Tag"
    $staging = Join-Path $MC 'app.new'
    if (Test-Path $staging) { Remove-Item -Recurse -Force $staging }
    $zip = Join-Path $env:TEMP "marinechat-$Tag.zip"
    $unpacked = Join-Path $env:TEMP "marinechat-$Tag"
    Save-Download "https://github.com/$Repo/archive/refs/tags/$Tag.zip" $zip
    if (Test-Path $unpacked) { Remove-Item -Recurse -Force $unpacked }
    Expand-Archive -Force $zip $unpacked
    Move-Item (Get-ChildItem $unpacked | Select-Object -First 1).FullName $staging  # the zip holds one top folder
    Remove-Item -Recurse -Force $unpacked, $zip

    Write-Step 'Preparo Python e le librerie (qualche minuto)'
    Push-Location $staging
    try { Invoke-Native $UvExe @('sync', '--frozen', '--no-dev') }
    finally { Pop-Location }
}

function Install-Assets {
    # With the new copy's Python and manifest, before the swap: if the download fails, the installed copy still has
    # everything its own manifest needs. Models no longer listed are kept until the swap is done.
    Write-Step 'Scarico modelli e documenti (circa 2 GB, può richiedere parecchi minuti)'
    $staging = Join-Path $MC 'app.new'
    Invoke-Native (Join-Path $staging '.venv\Scripts\python.exe') @(
        (Join-Path $staging 'installer\fetch_assets.py'), '--data-root', $Data, '--no-prune')
}

function Stop-MarineChat {
    # A running chat keeps the DLLs in app\.venv loaded, so app\ cannot be renamed. app\.venv\Scripts\python.exe is
    # only uv's venv launcher: the real interpreter (running launch.py and main_gradio.py) is a child process from
    # uv\python, so match every Python under $MC and kill whole trees.
    $prefix = $MC.TrimEnd('\') + '\'
    $running = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" |
        Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase) })
    if ($running.Count -gt 0) { Write-Host 'Chiudo la chat di MarineChat ancora aperta.' }
    $running | ForEach-Object { & cmd.exe /c "taskkill /PID $($_.ProcessId) /T /F >nul 2>&1" }
}

function Switch-App {
    # Swap only now that the new copy and its assets are complete; on failure the old one is put back.
    Write-Step 'Sostituisco la versione precedente'
    Stop-MarineChat
    $staging = Join-Path $MC 'app.new'
    $old = Join-Path $MC 'app.old'
    if (Test-Path $old) { Remove-Item -Recurse -Force $old }
    if (Test-Path $App) { Rename-Item $App 'app.old' }
    try { Rename-Item $staging 'app' }
    catch {
        if (Test-Path $old) { Rename-Item $old 'app' }
        throw
    }
    if (Test-Path $old) { Remove-Item -Recurse -Force $old }
    # Everything is in place: drop the models the new manifest no longer lists (no download).
    Invoke-Native $Python @((Join-Path $App 'installer\fetch_assets.py'), '--data-root', $Data, '--skip-download')
}

function New-Shortcut([string]$Path, [string]$Target, [string]$Arguments, [string]$Icon, [int]$WindowStyle = 1) {
    $shell = New-Object -ComObject WScript.Shell
    $link = $shell.CreateShortcut($Path)
    $link.TargetPath = $Target
    $link.Arguments = $Arguments
    $link.WorkingDirectory = $MC
    $link.IconLocation = $Icon
    $link.WindowStyle = $WindowStyle  # 7 = minimized
    $link.Save()
}

function Install-Shortcuts {
    Write-Step 'Creo le icone'
    Copy-Item -Force (Join-Path $App 'installer\windows\update.ps1') $MC
    Copy-Item -Force (Join-Path $App 'installer\windows\uninstall.ps1') $MC
    $powershell = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $desktop = [Environment]::GetFolderPath('Desktop')
    $startMenu = Join-Path ([Environment]::GetFolderPath('Programs')) 'MarineChat'
    New-Item -ItemType Directory -Force $startMenu | Out-Null
    $chat = Join-Path $App 'installer\windows\marinechat.cmd'
    $update = "-NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $MC 'update.ps1')`""
    $uninstall = "-NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $MC 'uninstall.ps1')`""
    foreach ($folder in $desktop, $startMenu) {
        New-Shortcut (Join-Path $folder 'MarineChat.lnk') $chat '' "$env:SystemRoot\System32\imageres.dll,76" 7
        New-Shortcut (Join-Path $folder 'Aggiorna MarineChat.lnk') $powershell $update "$env:SystemRoot\System32\imageres.dll,229"
    }
    New-Shortcut (Join-Path $startMenu 'Disinstalla MarineChat.lnk') $powershell $uninstall "$env:SystemRoot\System32\imageres.dll,84"
}

function Save-InstalledInfo {
    $info = @{ tag = $Tag; installed_at = (Get-Date).ToString('o') } | ConvertTo-Json
    [IO.File]::WriteAllText((Join-Path $MC 'installed.json'), $info)
}

New-Item -ItemType Directory -Force $MC, $Logs | Out-Null
Start-Transcript -Append -Path (Join-Path $Logs 'install.log') | Out-Null
$exitCode = 0
try {
    Write-Host "Installazione di MarineChat $Tag in $MC"
    Test-Requirements
    Install-Uv
    Install-App
    Install-Assets
    Switch-App
    Install-Shortcuts
    Save-InstalledInfo
    Write-Host ''
    Write-Host 'Installazione completata. Apri MarineChat dal desktop.' -ForegroundColor Green
}
catch {
    $exitCode = 1
    Write-Host ''
    Write-Host "Qualcosa è andato storto: $script:Step." -ForegroundColor Red
    Write-Host $_.Exception.Message -ForegroundColor Red
    Write-Host "Il dettaglio è in $(Join-Path $Logs 'install.log')."
    Write-Host "Puoi rilanciare l'installazione: riprende da dove si era fermata."
}
finally {
    Stop-Transcript | Out-Null
}
if (-not $Quiet -or $exitCode -ne 0) { Read-Host 'Premi Invio per chiudere' | Out-Null }
exit $exitCode
