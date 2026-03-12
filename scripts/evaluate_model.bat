@echo off
REM Quick evaluation script for STRATOS PPO models
REM Usage: evaluate_model.bat [model_name] [profile] [episodes]
REM Example: evaluate_model.bat Casual_ppo_wrapper medium 50

setlocal

set MODEL=%1
set PROFILE=%2
set EPISODES=%3

if "%MODEL%"=="" set MODEL=Casual_ppo_wrapper
if "%PROFILE%"=="" set PROFILE=medium
if "%EPISODES%"=="" set EPISODES=50

echo ============================================================
echo  STRATOS Model Evaluation
echo ============================================================
echo  Model    : %MODEL%
echo  Profile  : %PROFILE%
echo  Episodes : %EPISODES%
echo ============================================================
echo.

set PYTHONPATH=%CD%
python training\evaluate_rl_policy.py --model-path models\%MODEL% --radiation-profile %PROFILE% --episodes %EPISODES% --experiment-name %MODEL%_eval

endlocal
