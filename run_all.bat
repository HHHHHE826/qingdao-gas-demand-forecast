@echo off
chcp 65001 >nul
echo ========================================
echo   青岛天然气数据分析项目 - 快速启动
echo ========================================
echo.

cd src

echo [1/4] 数据预处理...
python data_preprocessing.py
if errorlevel 1 (
    echo ❌ 数据预处理失败
    pause
    exit /b 1
)
echo ✅ 数据预处理完成
echo.

echo [2/4] 数据可视化...
python data_visualization.py
if errorlevel 1 (
    echo ❌ 数据可视化失败
    pause
    exit /b 1
)
echo ✅ 数据可视化完成
echo.

echo [3/4] 完整数据挖掘...
python complete_data_mining.py
if errorlevel 1 (
    echo ❌ 数据挖掘失败
    pause
    exit /b 1
)
echo ✅ 数据挖掘完成
echo.

echo [4/4] 运行使用示例...
python example_usage.py
if errorlevel 1 (
    echo ❌ 示例运行失败
    pause
    exit /b 1
)
echo ✅ 示例运行完成
echo.

cd ..
echo ========================================
echo   🎉 所有流程执行完毕！
echo ========================================
echo.
echo 查看结果:
echo   - 输出图片: output\ 目录
echo   - 处理数据: data\ 目录
echo   - 分析报告: docs\ 目录
echo.
pause
