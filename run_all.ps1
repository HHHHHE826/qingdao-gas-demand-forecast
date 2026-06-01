# 青岛天然气数据分析项目 - PowerShell快速启动脚本

Write-Host "========================================" -ForegroundColor Green
Write-Host "  青岛天然气数据分析项目 - 快速启动" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""

Set-Location src

# [1/4] 数据预处理
Write-Host "[1/4] 数据预处理..." -ForegroundColor Cyan
try {
    python data_preprocessing.py
    if ($LASTEXITCODE -ne 0) { throw "Exit code: $LASTEXITCODE" }
    Write-Host "✅ 数据预处理完成" -ForegroundColor Green
} catch {
    Write-Host "❌ 数据预处理失败: $_" -ForegroundColor Red
    Read-Host "按回车键退出"
    exit 1
}
Write-Host ""

# [2/4] 数据可视化
Write-Host "[2/4] 数据可视化..." -ForegroundColor Cyan
try {
    python data_visualization.py
    if ($LASTEXITCODE -ne 0) { throw "Exit code: $LASTEXITCODE" }
    Write-Host "✅ 数据可视化完成" -ForegroundColor Green
} catch {
    Write-Host "❌ 数据可视化失败: $_" -ForegroundColor Red
    Read-Host "按回车键退出"
    exit 1
}
Write-Host ""

# [3/4] 完整数据挖掘
Write-Host "[3/4] 完整数据挖掘..." -ForegroundColor Cyan
try {
    python complete_data_mining.py
    if ($LASTEXITCODE -ne 0) { throw "Exit code: $LASTEXITCODE" }
    Write-Host "✅ 数据挖掘完成" -ForegroundColor Green
} catch {
    Write-Host "❌ 数据挖掘失败: $_" -ForegroundColor Red
    Read-Host "按回车键退出"
    exit 1
}
Write-Host ""

# [4/4] 运行使用示例
Write-Host "[4/4] 运行使用示例..." -ForegroundColor Cyan
try {
    python example_usage.py
    if ($LASTEXITCODE -ne 0) { throw "Exit code: $LASTEXITCODE" }
    Write-Host "✅ 示例运行完成" -ForegroundColor Green
} catch {
    Write-Host "❌ 示例运行失败: $_" -ForegroundColor Red
    Read-Host "按回车键退出"
    exit 1
}
Write-Host ""

Set-Location ..

Write-Host "========================================" -ForegroundColor Green
Write-Host "  🎉 所有流程执行完毕！" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""
Write-Host "查看结果:" -ForegroundColor Yellow
Write-Host "  - 输出图片: output\ 目录" -ForegroundColor White
Write-Host "  - 处理数据: data\ 目录" -ForegroundColor White
Write-Host "  - 分析报告: docs\ 目录" -ForegroundColor White
Write-Host ""

Read-Host "按回车键退出"
