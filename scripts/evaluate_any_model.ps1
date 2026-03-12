param(
    [Parameter(Mandatory=$true)]
    [string]$Model,
    [string]$Profile = "medium",
    [int]$Episodes = 50
)

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  STRATOS Universal Model Evaluation" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Model    : $Model"
Write-Host "  Profile  : $Profile"
Write-Host "  Episodes : $Episodes"
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

$env:PYTHONPATH = $PWD.Path

# Check if model exists
$modelPath = "models\$Model.zip"
if (-not (Test-Path $modelPath)) {
    Write-Host "ERROR: Model not found: $modelPath" -ForegroundColor Red
    exit 1
}

# Detect model format
Write-Host "Detecting model format..." -ForegroundColor Gray
$modelFormat = python -c "import zipfile; z = zipfile.ZipFile('$modelPath'); files = z.namelist(); print('ppo' if 'data' in files else 'causal-rl' if 'discovery.pt' in files else 'unknown')"

Write-Host "  Format: $modelFormat" -ForegroundColor Cyan
Write-Host ""

# Select evaluation script
if ($modelFormat -eq "ppo") {
    $evalScript = "training\evaluate_rl_policy.py"
    Write-Host "> Using PPO evaluation" -ForegroundColor Green
} elseif ($modelFormat -eq "causal-rl") {
    $evalScript = "training\evaluate_causal_rl.py"
    Write-Host "> Using Causal RL evaluation" -ForegroundColor Green
} else {
    Write-Host "ERROR: Unknown model format" -ForegroundColor Red
    exit 1
}

Write-Host ""

# Run evaluation
python $evalScript --model-path "models\$Model" --radiation-profile $Profile --episodes $Episodes --experiment-name "${Model}_${Profile}_eval"

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "Evaluation complete!" -ForegroundColor Green
}
