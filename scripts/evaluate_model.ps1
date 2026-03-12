#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Quick evaluation script for STRATOS PPO models
.DESCRIPTION
    Evaluates a trained PPO model against baseline policies
.PARAMETER Model
    Name of the model file in models/ directory (without .zip)
.PARAMETER Profile
    Radiation profile: low, medium, high, storm
.PARAMETER Episodes
    Number of episodes per policy (default: 50)
.EXAMPLE
    .\evaluate_model.ps1 -Model Casual_ppo_wrapper -Profile medium -Episodes 50
.EXAMPLE
    .\evaluate_model.ps1 Casual_ppo_wrapper high 100
#>

param(
    [string]$Model = "Casual_ppo_wrapper",
    [ValidateSet("low", "medium", "high", "storm")]
    [string]$Profile = "medium",
    [int]$Episodes = 50
)

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  STRATOS Model Evaluation" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Model    : $Model"
Write-Host "  Profile  : $Profile"
Write-Host "  Episodes : $Episodes"
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# Set Python path
$env:PYTHONPATH = $PWD.Path

# Check if model exists
$modelPath = "models\$Model.zip"
if (-not (Test-Path $modelPath)) {
    Write-Host ""
    Write-Host "ERROR: Model not found: $modelPath" -ForegroundColor Red
    Write-Host ""
    Write-Host "Available models:" -ForegroundColor Yellow
    $availableModels = Get-ChildItem models\*.zip -ErrorAction SilentlyContinue
    if ($availableModels) {
        $availableModels | ForEach-Object { 
            $name = $_.BaseName
            $sizeMB = [math]::Round($_.Length / 1MB, 2)
            Write-Host "  • $name ($sizeMB MB)" 
        }
    } else {
        Write-Host "  (no .zip files found in models/)" -ForegroundColor Gray
    }
    Write-Host ""
    Write-Host "To train a new model:" -ForegroundColor Cyan
    Write-Host "  python training\train_ppo.py --profile medium --timesteps 100000" -ForegroundColor Gray
    exit 1
}

# Run evaluation
python training\evaluate_rl_policy.py `
    --model-path "models\$Model" `
    --radiation-profile $Profile `
    --episodes $Episodes `
    --experiment-name "${Model}_${Profile}_eval"

if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Evaluation failed. Check the error message above." -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "Results saved to: runs\${Model}_${Profile}_eval\" -ForegroundColor Green
