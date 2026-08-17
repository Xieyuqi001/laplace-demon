@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo  COMSOL BC Agent — 对话启动
echo  直接输入你的模型描述，如"我的芯片老过热"
echo  中途输入 q 退出
echo ============================================
echo.
python -X utf8 -m src.agent.main
echo.
pause
