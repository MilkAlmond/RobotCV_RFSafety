@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo  RobotCV end-to-end pipeline - demo
echo ============================================================
echo.
python src\app\run_pipeline.py --batch data\sim\20261202_demo
echo.
echo ============================================================
echo  Finished. Check the summary above.
echo ============================================================
pause
