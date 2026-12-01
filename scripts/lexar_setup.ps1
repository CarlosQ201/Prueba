# Instala y ejecuta Music Flamingo desde una unidad externa en Windows (p. ej. E:\ = Lexar).
# Uso (PowerShell, dentro del repo en la unidad):
#   powershell -ExecutionPolicy Bypass -File scripts\lexar_setup.ps1 [-Download]
#   . .\mf_env.ps1        # en cada terminal nueva
#   python scripts\infer.py --audio cancion.mp3
param([switch]$Download, [string]$Model = "nvidia/music-flamingo-2601-hf")
$ErrorActionPreference = "Stop"

$Repo = (Resolve-Path "$PSScriptRoot\..").Path
$MfHome = if ($env:MF_HOME) { $env:MF_HOME } else { $Repo }
Write-Host "Repositorio: $Repo"
Write-Host "MF_HOME: $MfHome"

if (-not (Test-Path "$Repo\.venv\Scripts\python.exe")) { python -m venv --copies "$Repo\.venv" }

@"
`$env:MF_HOME = "$MfHome"
`$env:HF_HOME = "$MfHome\hf_cache"
`$env:PIP_CACHE_DIR = "$MfHome\pip_cache"
`$env:TORCH_HOME = "$MfHome\torch_cache"
`$env:PYTHONDONTWRITEBYTECODE = "1"
& "$Repo\.venv\Scripts\Activate.ps1"
"@ | Set-Content "$Repo\mf_env.ps1"
. "$Repo\mf_env.ps1"

python -m pip install --upgrade pip
pip install -r "$Repo\requirements.txt"
# Con GPU NVIDIA, instala la variante CUDA de torch, p. ej.:
#   pip install torch --index-url https://download.pytorch.org/whl/cu124

if ($Download) { python -c "from music_flamingo.weights import download; print('Pesos en:', download('$Model'))" }

python -m pytest "$Repo\tests" -q -p no:cacheprovider
Write-Host "`nListo. En cada terminal:  . `"$Repo\mf_env.ps1`""
