<#
lab.ps1 - the lab's on/off switch.

The lab lives in two folders:
  LAB   = this folder (synced to OneDrive)   -> code, notes, journal, small results
  DATA  = C:\Users\<you>\mi-lab-data         -> Python, packages, models, caches (NOT synced, safe to delete)

Guarantees:
  * Nothing here edits Windows settings, PATH, the registry, startup items or your global Python.
  * Environment variables are set only inside the processes this script starts.
  * `lab stop` only terminates processes whose .exe lives inside DATA, so games and other apps are untouched.
  * Hugging Face downloads are blocked unless you pass -Online.

Usage (via lab.cmd):
  lab setup                      install Python 3.12 + packages into DATA (first time, or to rebuild)
  lab start   [-Online]          launch JupyterLab (localhost only) and open it in your browser
  lab stop                       terminate every lab process, free VRAM
  lab dashboard [-Port 8590]     launch the research dashboard (Streamlit, localhost only) and open it
  lab dashboard stop             stop only the dashboard; JupyterLab keeps running
  lab dashboard status           is the dashboard running, and where
  lab status                     what is running, GPU memory, disk, DATA size, OneDrive hygiene
  lab run <script> [args] [-Online]   run a script with the lab's Python
  lab run -m pytest              run the test suite (any "python ..." arguments work)
  lab shell   [-Online]          open a terminal with the lab environment active
  lab env                        set lab env vars in the current PowerShell session
  lab remove-data                delete DATA entirely (asks for confirmation)
#>
# No param() block on purpose: PowerShell would otherwise prefix-match script
# arguments like pytest's "-p" onto our own options. We parse $args by hand so
# "lab run" forwards everything to Python untouched.
$Command = 'help'
$Online  = $false     # allow Hugging Face downloads in the processes this command starts
$Port    = 8888
$PortSet = $false     # true when -Port was given (the dashboard has its own default, 8590)
$Rest    = @()
$tokens = @($args)
if ($tokens.Count -gt 0) {
    $Command = ([string]$tokens[0]).ToLower()
    # @( ... | Select-Object -Skip 1 ) always yields an array; slicing/if-expressions would
    # unroll a single remaining token into a plain string (then $tokens[0] is a character).
    $tokens = @($tokens | Select-Object -Skip 1)
}
for ($i = 0; $i -lt $tokens.Count; $i++) {
    $t = [string]$tokens[$i]
    if ($t -ieq '-Online') { $Online = $true }
    elseif ($t -ieq '-Port' -and ($i + 1) -lt $tokens.Count) { $Port = [int]$tokens[$i + 1]; $PortSet = $true; $i++ }
    else { $Rest += $t }
}

$ErrorActionPreference = 'Stop'

# ---- Locations --------------------------------------------------------------
$Root = $PSScriptRoot
$Data = if ($env:LAB_DATA) { $env:LAB_DATA } else { Join-Path $env:USERPROFILE 'mi-lab-data' }
$Venv = Join-Path $Data 'venv'
$Py   = Join-Path $Venv 'Scripts\python.exe'
$Logs = Join-Path $Data 'logs'
$PythonVersion = '3.12'
$script:ExitCode = 0

function Write-Step($msg) { Write-Host "[lab] $msg" -ForegroundColor Cyan }
function Write-Warn($msg) { Write-Host "[lab] $msg" -ForegroundColor Yellow }

function Assert-OutsideOneDrive([string]$Path) {
    $p = $Path.TrimEnd('\') + '\'
    if ($env:OneDrive) {
        $odp = $env:OneDrive.TrimEnd('\') + '\'
        if ($p.StartsWith($odp, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing: '$Path' is inside OneDrive ('$env:OneDrive'). Heavy files must stay out of synced folders."
        }
    }
    if ($p -match '\\OneDrive[^\\]*\\') { throw "Refusing: '$Path' looks like a OneDrive folder." }
}

# ---- Environment (process-local only) ---------------------------------------
function Set-LabEnv {
    Assert-OutsideOneDrive $Data
    $env:LAB_ROOT = $Root
    $env:LAB_DATA = $Data
    $env:LAB_ONLINE = if ($Online) { '1' } else { '0' }

    # uv: interpreter, environment and package cache live in DATA. No PATH shims,
    # no registry entries, and never fall back to the global Python.
    $env:UV_PYTHON_INSTALL_DIR      = Join-Path $Data 'python'
    $env:UV_PYTHON_INSTALL_BIN      = '0'
    $env:UV_PYTHON_INSTALL_REGISTRY = '0'
    $env:UV_PYTHON_PREFERENCE       = 'only-managed'
    $env:UV_CACHE_DIR               = Join-Path $Data 'uv-cache'
    $env:UV_PROJECT_ENVIRONMENT     = $Venv
    $env:VIRTUAL_ENV                = $Venv
    $env:PATH = (Join-Path $Venv 'Scripts') + ';' + $env:PATH

    # Hugging Face: cache in DATA; downloads blocked unless -Online.
    $env:HF_HOME                  = Join-Path $Data 'hf'
    $env:HF_HUB_OFFLINE           = if ($Online) { '0' } else { '1' }
    $env:HF_HUB_DISABLE_TELEMETRY = '1'
    $env:HF_HUB_DISABLE_XET       = '1'   # classic HTTP downloads: the Xet backend 404s on the "gpt2" alias repo
    $env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'   # Windows w/o Developer Mode: cache copies files instead of symlinking

    # Libraries that would otherwise write into your user profile.
    $env:TORCH_HOME          = Join-Path $Data 'torch'
    $env:XDG_CACHE_HOME      = Join-Path $Data 'cache'
    $env:JUPYTER_CONFIG_DIR  = Join-Path $Data 'jupyter\config'
    $env:JUPYTER_DATA_DIR    = Join-Path $Data 'jupyter\data'
    $env:JUPYTER_RUNTIME_DIR = Join-Path $Data 'jupyter\runtime'
    $env:IPYTHONDIR          = Join-Path $Data 'ipython'
    $env:MPLCONFIGDIR        = Join-Path $Data 'matplotlib'
    $env:PYTHONPYCACHEPREFIX = Join-Path $Data 'pycache'   # keeps __pycache__ out of OneDrive

    # Reproducibility / sanity
    $env:PYTHONUTF8               = '1'
    $env:TOKENIZERS_PARALLELISM   = 'false'
    $env:CUBLAS_WORKSPACE_CONFIG  = ':4096:8'              # needed for deterministic CUDA matmuls
}

# ---- Helpers ----------------------------------------------------------------
function Get-LabProcesses {
    # A "lab process" is any process whose executable lives inside DATA. Nothing else matches.
    $prefix = $Data.TrimEnd('\') + '\'
    Get-CimInstance Win32_Process | Where-Object {
        $_.ExecutablePath -and
        $_.ExecutablePath.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase) -and
        $_.ProcessId -ne $PID
    }
}

function Get-GpuMemory {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $smi) { return $null }
    $line = & $smi.Source --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | Select-Object -First 1
    if (-not $line) { return $null }
    $parts = $line -split ','
    [pscustomobject]@{ UsedMiB = [int]$parts[0].Trim(); TotalMiB = [int]$parts[1].Trim() }
}

function Show-Gpu {
    $g = Get-GpuMemory
    if ($g) { Write-Step ("GPU memory in use (whole system): {0} / {1} MiB" -f $g.UsedMiB, $g.TotalMiB) }
    else    { Write-Warn "nvidia-smi not available; cannot report GPU memory" }
}

function Get-DirSizeGB([string]$Path) {
    if (-not (Test-Path $Path)) { return 0 }
    $sum = (Get-ChildItem $Path -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
    return [math]::Round(($sum / 1GB), 2)
}

function Get-JupyterUrl {
    # Jupyter writes one jpserver-<pid>.json per running server into JUPYTER_RUNTIME_DIR.
    # We trust it only if that pid is alive AND is a lab process (exe inside DATA).
    $files = Get-ChildItem (Join-Path $Data 'jupyter\runtime') -Filter 'jpserver-*.json' -ErrorAction SilentlyContinue
    foreach ($f in $files) {
        try {
            $j = Get-Content $f.FullName -Raw | ConvertFrom-Json
            $alive = Get-Process -Id $j.pid -ErrorAction SilentlyContinue
            if ($alive -and $alive.Path -and $alive.Path.StartsWith($Data, [System.StringComparison]::OrdinalIgnoreCase) -and $j.port -eq $Port) {
                return "$($j.url)lab?token=$($j.token)"
            }
        } catch { }
    }
    return $null
}

function Test-JupyterRunning { return [bool](Get-JupyterUrl) }

# ---- Commands ---------------------------------------------------------------
function Invoke-Setup {
    Set-LabEnv
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if (-not $uv) { throw "uv not found. Install uv (https://docs.astral.sh/uv/) and re-run." }
    Write-Step "LAB  = $Root"
    Write-Step "DATA = $Data  (not synced, regenerable)"
    foreach ($d in 'python', 'venv', 'uv-cache', 'hf', 'torch', 'cache', 'activations', 'logs',
                   'jupyter\config', 'jupyter\data', 'jupyter\runtime', 'ipython', 'matplotlib', 'pycache') {
        New-Item -ItemType Directory -Force -Path (Join-Path $Data $d) | Out-Null
    }

    Write-Step "Installing Python $PythonVersion into DATA\python (no PATH or registry changes)..."
    & $uv.Source python install $PythonVersion --install-dir $env:UV_PYTHON_INSTALL_DIR --no-bin --no-registry
    if ($LASTEXITCODE -ne 0) { throw "uv python install failed (exit $LASTEXITCODE)" }

    $lock = Join-Path $Root 'uv.lock'
    if (-not (Test-Path $lock)) {
        Write-Step "No uv.lock yet: resolving exact package versions..."
        & $uv.Source lock --project $Root
        if ($LASTEXITCODE -ne 0) { throw "uv lock failed (exit $LASTEXITCODE)" }
    }

    Write-Step "Installing packages from uv.lock into DATA\venv..."
    & $uv.Source sync --project $Root --locked
    if ($LASTEXITCODE -ne 0) { throw "uv sync failed (exit $LASTEXITCODE)" }

    Write-Step "Checking imports..."
    & $Py -c "import torch, transformer_lens, sae_lens, plotly, milab; print('torch', torch.__version__, '| cuda build', torch.version.cuda, '| cuda available', torch.cuda.is_available())"
    if ($LASTEXITCODE -ne 0) { throw "import check failed (exit $LASTEXITCODE)" }
    Write-Step "Setup complete. Next: lab status | lab run experiments\E000_gpu_smoke_test.py | lab start"
}

function Invoke-Start {
    Set-LabEnv
    if (-not (Test-Path $Py)) { throw "Lab environment not installed. Run: lab setup" }
    $existing = Get-JupyterUrl
    if ($existing) { Write-Step "JupyterLab already running: $existing"; return }
    New-Item -ItemType Directory -Force -Path $Logs | Out-Null
    $jl  = Join-Path $Venv 'Scripts\jupyter-lab.exe'
    $log = Join-Path $Logs 'jupyter.log'
    # Launched via a hidden cmd.exe using ShellExecute (no stdout redirection from PowerShell):
    # the server then does NOT inherit this console's handles, so whatever ran `lab start`
    # (a terminal, a script, an editor task) is free to exit. cmd's own redirection keeps a log.
    $cmdLine = "/d /c `"`"$jl`" --ServerApp.ip=127.0.0.1 --port=$Port --ServerApp.root_dir=`"$Root`" --ServerApp.open_browser=True > `"$log`" 2>&1`""
    $mode = if ($Online) { 'ALLOWED' } else { 'blocked (use -Online to allow)' }
    Write-Step "Starting JupyterLab on http://127.0.0.1:$Port (localhost only). Hugging Face downloads: $mode"
    $p = Start-Process -FilePath 'cmd.exe' -ArgumentList $cmdLine -WorkingDirectory $Root -WindowStyle Hidden -PassThru
    $url = $null
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Milliseconds 500
        $url = Get-JupyterUrl
        if ($url -or $p.HasExited) { break }
    }
    if ($url) {
        Write-Step "JupyterLab is up: $url"
        Write-Step "Log: $log   |   When you're done (and before gaming): lab stop"
    } elseif ($p.HasExited) {
        Write-Warn "JupyterLab exited early. See $log"
        $script:ExitCode = 1
    } else {
        Write-Warn "JupyterLab was launched but has not reported a URL yet. Try: lab status"
    }
}

function Invoke-Stop {
    Set-LabEnv
    $procs = @(Get-LabProcesses)
    if ($procs.Count -eq 0) { Write-Step "Nothing from the lab is running (lab is OFF)."; Show-Gpu; return }
    Write-Step "Lab processes found: $($procs.Count)"
    $procs | ForEach-Object { Write-Host ("   PID {0,-7} {1}" -f $_.ProcessId, $_.Name) }

    # 1) Ask JupyterLab to shut down cleanly (this also shuts down its kernels).
    if (Test-JupyterRunning) {
        Write-Step "Asking JupyterLab to shut down..."
        $jl = Join-Path $Venv 'Scripts\jupyter-lab.exe'
        $stopper = Start-Process -FilePath $jl -ArgumentList @('stop', "$Port") -WindowStyle Hidden -PassThru
        if (-not $stopper.WaitForExit(15000)) { $stopper.Kill() }
        for ($i = 0; $i -lt 20; $i++) { if (-not (Test-JupyterRunning)) { break }; Start-Sleep -Milliseconds 500 }
    }

    # 2) Terminate whatever is still running from DATA.
    foreach ($p in @(Get-LabProcesses)) {
        try {
            Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop
            Write-Host ("   stopped PID {0,-7} {1}" -f $p.ProcessId, $p.Name)
        } catch { Write-Warn "could not stop PID $($p.ProcessId) ($($p.Name)): $_" }
    }
    for ($i = 0; $i -lt 20; $i++) { if (@(Get-LabProcesses).Count -eq 0) { break }; Start-Sleep -Milliseconds 500 }

    Get-ChildItem (Join-Path $Data 'jupyter\runtime') -Filter 'jpserver-*.json' -ErrorAction SilentlyContinue | Remove-Item -ErrorAction SilentlyContinue

    $still = @(Get-LabProcesses)
    if ($still.Count -eq 0) { Write-Step "All lab processes stopped (lab is OFF)." }
    else {
        Write-Warn "$($still.Count) lab process(es) still running:"
        $still | ForEach-Object { Write-Host ("   PID {0,-7} {1}" -f $_.ProcessId, $_.Name) }
        $script:ExitCode = 1
    }
    Show-Gpu
}

function Invoke-Status {
    Set-LabEnv
    Write-Step "LAB  = $Root"
    $installed = Test-Path $Py
    Write-Step ("DATA = {0}  (installed: {1})" -f $Data, $installed)

    $procs = @(Get-LabProcesses)
    if ($procs.Count -eq 0) { Write-Step "Lab processes running: none  -> lab is OFF" }
    else {
        Write-Step "Lab processes running: $($procs.Count)  -> lab is ON"
        foreach ($p in $procs) {
            Write-Host ("   PID {0,-7} {1,-20} {2,6} MB RAM" -f $p.ProcessId, $p.Name, [math]::Round($p.WorkingSetSize / 1MB))
        }
        $u = Get-JupyterUrl; if ($u) { Write-Step "JupyterLab: $u" }
    }
    $dash = @(Get-DashboardProcesses)
    if ($dash.Count -gt 0) { Write-Step "Dashboard: running (PID $($dash[0].ProcessId)); see 'lab dashboard status' for the URL" }
    Show-Gpu

    $drive = Get-PSDrive -Name $Data.Substring(0, 1)
    Write-Step ("Disk {0} free: {1} GB" -f $Data.Substring(0, 2), [math]::Round($drive.Free / 1GB, 1))
    Write-Step ("DATA size: {0} GB" -f (Get-DirSizeGB $Data))

    # OneDrive hygiene: nothing heavy should ever appear inside LAB.
    $heavy = @(Get-ChildItem $Root -Recurse -File -Force -ErrorAction SilentlyContinue | Where-Object { $_.Length -gt 50MB })
    $junk  = @(Get-ChildItem $Root -Recurse -Directory -Force -ErrorAction SilentlyContinue | Where-Object { $_.Name -in '.venv', 'venv', '__pycache__' })
    if ($heavy.Count -eq 0 -and $junk.Count -eq 0) {
        Write-Step ("LAB hygiene: OK (no files > 50 MB, no venv/__pycache__; LAB size {0} GB)" -f (Get-DirSizeGB $Root))
    } else {
        Write-Warn "LAB hygiene: heavy or generated files found inside the synced folder:"
        $heavy | ForEach-Object { Write-Host ("   {0,8:N0} MB  {1}" -f ($_.Length / 1MB), $_.FullName) }
        $junk  | ForEach-Object { Write-Host ("   dir        {0}" -f $_.FullName) }
    }
}

function Invoke-Run {
    Set-LabEnv
    if (-not (Test-Path $Py)) { throw "Lab environment not installed. Run: lab setup" }
    if ($Rest.Count -eq 0) { throw "Usage: lab run <script.py> [args] [-Online]   or   lab run -m <module> [args]" }
    $pyArgs = @() + $Rest
    if (-not $pyArgs[0].StartsWith('-') -and -not [System.IO.Path]::IsPathRooted($pyArgs[0])) {
        $pyArgs[0] = Join-Path $Root $pyArgs[0]      # script path relative to LAB
    }
    Push-Location $Root
    try { & $Py @pyArgs; $script:ExitCode = $LASTEXITCODE } finally { Pop-Location }
}

# ---- Dashboard (Streamlit, localhost only) ----------------------------------
# A "dashboard process" is a lab process (exe inside DATA) whose command line names
# this repository's dashboard\app.py AND streamlit. JupyterLab, its kernels and any
# other Python never match, so `lab dashboard stop` cannot touch them.
function Get-DashboardProcesses {
    $marker = Join-Path $Root 'dashboard\app.py'
    Get-LabProcesses | Where-Object {
        $_.CommandLine -and
        $_.CommandLine.IndexOf($marker, [System.StringComparison]::OrdinalIgnoreCase) -ge 0 -and
        $_.CommandLine -match 'streamlit'
    }
}

function Test-PortListening([int]$p) {
    return [bool](Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue)
}

function Get-DashboardPort {
    if ($PortSet) { return $Port }
    return 8590
}

function Invoke-Dashboard {
    Set-LabEnv
    $sub = if ($Rest.Count -gt 0) { ([string]$Rest[0]).ToLower() } else { 'start' }
    switch ($sub) {
        'start'  { Start-Dashboard }
        'stop'   { Stop-Dashboard }
        'status' { Show-DashboardStatus }
        default  { throw "Usage: lab dashboard [start|stop|status] [-Port 8590]" }
    }
}

function Start-Dashboard {
    if (-not (Test-Path $Py)) { throw "Lab environment not installed. Run: lab setup" }
    $DashPort = Get-DashboardPort
    $running = @(Get-DashboardProcesses)
    if ($running.Count -gt 0) { Write-Step "Dashboard already running (PID $($running[0].ProcessId)): http://127.0.0.1:$DashPort"; return }
    if (Test-PortListening $DashPort) {
        Write-Warn "Port $DashPort is in use by something that is not the dashboard. Choose another: lab dashboard -Port 8591"
        $script:ExitCode = 1; return
    }
    New-Item -ItemType Directory -Force -Path $Logs | Out-Null
    # Streamlit: no usage statistics, no browser auto-open from Streamlit itself, localhost only.
    $env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = 'false'
    $env:STREAMLIT_SERVER_HEADLESS = 'true'
    $env:STREAMLIT_SERVER_ADDRESS = '127.0.0.1'
    $app = Join-Path $Root 'dashboard\app.py'
    $log = Join-Path $Logs 'dashboard.log'
    # Same hidden-cmd launch as JupyterLab: the server does not inherit this console, so the caller may exit.
    $cmdLine = "/d /c `"`"$Py`" -m streamlit run `"$app`" --server.port=$DashPort --server.address=127.0.0.1 > `"$log`" 2>&1`""
    Write-Step "Starting the dashboard on http://127.0.0.1:$DashPort (localhost only). Hugging Face downloads: blocked"
    $p = Start-Process -FilePath 'cmd.exe' -ArgumentList $cmdLine -WorkingDirectory $Root -WindowStyle Hidden -PassThru
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Milliseconds 500
        if ((Test-PortListening $DashPort) -or $p.HasExited) { break }
    }
    if (Test-PortListening $DashPort) {
        Write-Step "Dashboard is up: http://127.0.0.1:$DashPort"
        Write-Step "Log: $log   |   Stop it with: lab dashboard stop"
        Start-Process "http://127.0.0.1:$DashPort"
    } elseif ($p.HasExited) {
        Write-Warn "The dashboard exited early. See $log"
        $script:ExitCode = 1
    } else {
        Write-Warn "Dashboard launched but is not listening yet. Try: lab dashboard status"
    }
}

function Stop-Dashboard {
    $procs = @(Get-DashboardProcesses)
    if ($procs.Count -eq 0) { Write-Step "The dashboard is not running. Nothing else was touched."; Show-Gpu; return }
    Write-Step "Dashboard processes found: $($procs.Count)"
    foreach ($p in $procs) {
        try {
            Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop
            Write-Host ("   stopped PID {0,-7} {1}" -f $p.ProcessId, $p.Name)
        } catch { Write-Warn "could not stop PID $($p.ProcessId) ($($p.Name)): $_" }
    }
    for ($i = 0; $i -lt 20; $i++) { if (@(Get-DashboardProcesses).Count -eq 0) { break }; Start-Sleep -Milliseconds 500 }
    $still = @(Get-DashboardProcesses)
    if ($still.Count -eq 0) { Write-Step "Dashboard stopped. JupyterLab and every other lab process were left running." }
    else { Write-Warn "$($still.Count) dashboard process(es) still running"; $script:ExitCode = 1 }
    Show-Gpu
}

function Show-DashboardStatus {
    $DashPort = Get-DashboardPort
    $procs = @(Get-DashboardProcesses)
    if ($procs.Count -eq 0) { Write-Step "Dashboard: not running. Start it with: lab dashboard" }
    else {
        Write-Step "Dashboard: running -> http://127.0.0.1:$DashPort"
        foreach ($p in $procs) { Write-Host ("   PID {0,-7} {1,-20} {2,6} MB RAM" -f $p.ProcessId, $p.Name, [math]::Round($p.WorkingSetSize / 1MB)) }
        if (-not (Test-PortListening $DashPort)) { Write-Warn "Process found but port $DashPort is not listening (still starting, or started with another -Port)." }
    }
    Show-Gpu
}

function Invoke-Shell {
    $flag = if ($Online) { ' -Online' } else { '' }
    $cmd = "& '$Root\lab.ps1' env$flag; Set-Location '$Root'; function prompt { '[milab] ' + (Get-Location) + '> ' }"
    Start-Process powershell.exe -ArgumentList @('-NoExit', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', $cmd) -WorkingDirectory $Root
    Write-Step "Opened a lab shell. Close the window (or run 'lab stop') when done."
}

function Invoke-Env {
    Set-LabEnv
    $mode = if ($Online) { 'ALLOWED' } else { 'blocked' }
    Write-Step "Lab environment active in this session. Python: $Py | Hugging Face downloads: $mode"
}

function Invoke-RemoveData {
    Assert-OutsideOneDrive $Data
    if ((Split-Path $Data -Leaf) -ne 'mi-lab-data') { throw "Refusing to delete '$Data': expected a folder named mi-lab-data" }
    if (-not (Test-Path $Data)) { Write-Step "DATA does not exist; nothing to remove."; return }
    if (@(Get-LabProcesses).Count -gt 0) { throw "Lab processes are running. Run 'lab stop' first." }
    $size = Get-DirSizeGB $Data
    $answer = Read-Host "Delete '$Data' ($size GB)? Code and notes in LAB are kept. Type DELETE to confirm"
    if ($answer -ceq 'DELETE') { Remove-Item -Recurse -Force $Data; Write-Step "Removed $Data. Re-create any time with: lab setup" }
    else { Write-Step "Cancelled." }
}

function Show-Help {
    Get-Content $PSCommandPath | Select-Object -Skip 1 | ForEach-Object { if ($_ -eq '#>') { break }; $_ }
}

switch ($Command) {
    'setup'       { Invoke-Setup }
    'start'       { Invoke-Start }
    'stop'        { Invoke-Stop }
    'status'      { Invoke-Status }
    'run'         { Invoke-Run }
    'dashboard'   { Invoke-Dashboard }
    'shell'       { Invoke-Shell }
    'env'         { Invoke-Env }
    'remove-data' { Invoke-RemoveData }
    'help'        { Show-Help }
    default       { Write-Warn "Unknown command '$Command'."; Show-Help; $script:ExitCode = 2 }
}
exit $script:ExitCode
