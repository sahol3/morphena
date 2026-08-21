param(
  [switch]$SkipOptional
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PluginRoot = (Resolve-Path (Join-Path $ScriptDir "..")).Path
$PluginName = Split-Path -Leaf $PluginRoot

if ($env:CLAUDE_CONFIG_DIR) {
  $ClaudeHome = $env:CLAUDE_CONFIG_DIR
} else {
  $ClaudeHome = Join-Path $HOME ".claude"
}

$PluginDestBase = Join-Path $ClaudeHome "plugins"
$PluginDest = Join-Path $PluginDestBase $PluginName

function Find-Python {
  $cmd = Get-Command python -ErrorAction SilentlyContinue
  if ($cmd) { return $cmd.Source }

  $py = Get-Command py -ErrorAction SilentlyContinue
  if ($py) { return $py.Source }

  throw "Python 3.10+ not found on PATH."
}

function ConvertTo-Hashtable {
  param([object]$InputObject)

  if ($null -eq $InputObject) {
    return [ordered]@{}
  }
  if ($InputObject -is [hashtable]) {
    return $InputObject
  }

  $result = [ordered]@{}
  foreach ($prop in $InputObject.PSObject.Properties) {
    if ($prop.Value -is [System.Management.Automation.PSCustomObject]) {
      $result[$prop.Name] = ConvertTo-Hashtable $prop.Value
    } else {
      $result[$prop.Name] = $prop.Value
    }
  }
  return $result
}

function ConvertTo-JsonObject {
  param([object]$InputObject)

  if ($InputObject -is [System.Collections.IDictionary]) {
    $ordered = [ordered]@{}
    foreach ($key in $InputObject.Keys) {
      $ordered[$key] = ConvertTo-JsonObject $InputObject[$key]
    }
    return [pscustomobject]$ordered
  }

  if ($InputObject -is [array]) {
    return ,@($InputObject | ForEach-Object { ConvertTo-JsonObject $_ })
  }

  return $InputObject
}

$Python = Find-Python

Write-Host "==============================================="
Write-Host " Morphena installer"
Write-Host "  plugin root : $PluginRoot"
Write-Host "  plugin name : $PluginName"
Write-Host "  claude home : $ClaudeHome"
Write-Host "  python      : $Python"
Write-Host "==============================================="

New-Item -ItemType Directory -Force $PluginDestBase | Out-Null
if (Test-Path $PluginDest) {
  Write-Host "[install] removing existing install at $PluginDest"
  Remove-Item -Recurse -Force $PluginDest
}

try {
  New-Item -ItemType SymbolicLink -Path $PluginDest -Target $PluginRoot | Out-Null
  Write-Host "[install] linked plugin -> $PluginDest"
} catch {
  New-Item -ItemType Directory -Force $PluginDest | Out-Null
  Get-ChildItem -Force $PluginRoot |
    Where-Object { $_.Name -notin @(".venv", "__pycache__", "frame-forge-runs", "real-world.mp4", "frame-forge.zip", ".git") } |
    Copy-Item -Destination $PluginDest -Recurse -Force
  Get-ChildItem -Recurse -Force $PluginDest -Include "__pycache__", "*.pyc" |
    Remove-Item -Recurse -Force
  Write-Host "[install] copied plugin -> $PluginDest"
}

$Settings = Join-Path $ClaudeHome "settings.json"
$data = [ordered]@{}
if (Test-Path $Settings) {
  try {
    $data = ConvertTo-Hashtable (Get-Content -Raw $Settings | ConvertFrom-Json)
  } catch {
    $data = [ordered]@{}
  }
}
if (-not $data.Contains("enabledPlugins") -or $null -eq $data["enabledPlugins"]) {
  $data["enabledPlugins"] = [ordered]@{}
}
$enabledPlugins = ConvertTo-Hashtable $data["enabledPlugins"]
foreach ($internalKey in @(
  "Count", "IsReadOnly", "Keys", "Values", "IsFixedSize", "SyncRoot", "IsSynchronized"
)) {
  if ($enabledPlugins.Contains($internalKey)) {
    $enabledPlugins.Remove($internalKey)
  }
}
$enabledPlugins[$PluginName] = $true
$data["enabledPlugins"] = $enabledPlugins
New-Item -ItemType Directory -Force (Split-Path -Parent $Settings) | Out-Null
ConvertTo-JsonObject $data | ConvertTo-Json -Depth 20 | Set-Content -Encoding UTF8 $Settings
Write-Host "[install] enabled '$PluginName' in $Settings"

# Install deps into the plugin path Claude Code will actually load. If the
# destination is a symlink, this lands in the source tree; if copy fallback was
# used, the copied plugin is self-contained.
$InstallRoot = $PluginDest
$Venv = Join-Path $InstallRoot ".venv"
if (-not (Test-Path $Venv)) {
  Write-Host "[install] creating venv at $Venv"
  & $Python -m venv $Venv
}

$VenvPy = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
  $VenvPy = Join-Path $Venv "bin\python"
}
if (-not (Test-Path $VenvPy)) {
  throw "venv Python was not created where expected."
}

& $VenvPy -m pip install --upgrade pip -q
if ($LASTEXITCODE -ne 0) {
  throw "pip upgrade failed."
}

Write-Host "[install] installing required Python deps ..."
& $VenvPy -m pip install -q -r (Join-Path $InstallRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) {
  throw "required dependency install failed."
}

if ($SkipOptional) {
  Write-Host "[install] skipping optional deps by request."
} else {
  Write-Host "[install] attempting optional deps (embeddings + whisper) ..."
  # faster-whisper first: CTranslate2 int8, no torch — the right transcription
  # backend for low-RAM machines (peak ~0.6GB with the 'small' model).
  & $VenvPy -m pip install -q faster-whisper
  if ($LASTEXITCODE -ne 0) { Write-Warning "optional faster-whisper install failed; continuing." }
  # Pin the CPU torch wheel first with --index-url: with --extra-index-url pip
  # may resolve the default PyPI wheel, which can bundle CUDA (multi-GB).
  & $VenvPy -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  if ($LASTEXITCODE -ne 0) { Write-Warning "optional torch install failed; continuing." }
  & $VenvPy -m pip install -q open_clip_torch
  if ($LASTEXITCODE -ne 0) { Write-Warning "optional open_clip install failed; continuing." }
  & $VenvPy -m pip install -q timm
  if ($LASTEXITCODE -ne 0) { Write-Warning "optional timm install failed; continuing." }
  & $VenvPy -m pip install -q openai-whisper
  if ($LASTEXITCODE -ne 0) { Write-Warning "optional openai-whisper install failed; continuing." }
  Write-Host "[install] optional deps step done (failures here are non-fatal)."
}

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
  Write-Host ""
  Write-Host "[install] ffmpeg NOT found. Install it (required):"
  Write-Host "  winget install Gyan.FFmpeg"
} else {
  Write-Host "[install] ffmpeg found: $((Get-Command ffmpeg).Source)"
}

if (-not (Get-Command whisper-cli -ErrorAction SilentlyContinue) -and
    -not (Get-Command main -ErrorAction SilentlyContinue)) {
  Write-Host "[install] whisper.cpp not found (optional)."
}

Write-Host ""
Write-Host "[install] running environment check ..."
& $VenvPy (Join-Path $InstallRoot "scripts\check_env.py")
if ($LASTEXITCODE -ne 0) {
  throw "environment check failed."
}

Write-Host ""
Write-Host "==============================================="
Write-Host " Morphena installed."
Write-Host "  Restart Claude Code (or run /reload-plugins) to load it."
Write-Host "  Then try:   /morphena:analyze path/to/clip.mp4"
Write-Host "  Skills are namespaced under: morphena:*"
Write-Host "  Python venv: $Venv"
Write-Host "  Venv Python: $VenvPy"
Write-Host "==============================================="
