param(
    [string]$HostAddr = "0.0.0.0",
    [int]$Port = 8180,
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Device = "cpu",
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$MctsDevice = "auto",
    [ValidateSet("", "fast", "balanced", "deep", "max")]
    [string]$Depth = ""
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$Py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Error "Virtual environment not found. Run .\setup.ps1 first."
    exit 1
}

$ArgsList = @("-u", "server.py", "--host", $HostAddr, "--port", $Port, "--device", $Device, "--mcts-device", $MctsDevice)
if ($Depth -ne "") {
    $ArgsList += @("--depth", $Depth)
}

& $Py @ArgsList
