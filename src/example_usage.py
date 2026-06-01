"""
使用示例：加载和使用预处理后的天然气数据
演示如何进行基本的数据分析和建模准备
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')


def load_and_explore_data():
    """加载数据并进行基本探索"""
    print("=" * 80)
    print("示例1: 数据加载与探索")
    print("=" * 80)
    
    # 加载预处理后的数据
    df = pd.read_csv('../data/gas_demand_china_processed.csv', parse_dates=['date'])
    
    print(f"\n数据形状: {df.shape}")
    print(f"时间范围: {df['date'].min()} 至 {df['date'].max()}")
    
    # 查看前几行
    print("\n前5行数据:")
    print(df.head())
    
    # 基本统计信息
    print("\n目标变量 (gas_demand) 统计:")
    print(df['gas_demand'].describe())
    
    return df


def seasonal_analysis(df):
    """季节性分析示例"""
    print("\n" + "=" * 80)
    print("示例2: 季节性分析")
    print("=" * 80)
    
    # 按季节分组统计
    season_names = {1: '冬季', 2: '春季', 3: '夏季', 4: '秋季'}
    seasonal_stats = df.groupby('season')['gas_demand'].agg(['mean', 'std', 'min', 'max'])
    seasonal_stats.index = [season_names[i] for i in seasonal_stats.index]
    
    print("\n各季节天然气需求统计:")
    print(seasonal_stats.round(2))
    
    # 按月统计
    monthly_avg = df.groupby('month')['gas_demand'].mean()
    print("\n各月平均需求:")
    for month, avg in monthly_avg.items():
        print(f"  {month}月: {avg:.2f}")
    
    return seasonal_stats


def correlation_analysis(df):
    """相关性分析示例"""
    print("\n" + "=" * 80)
    print("示例3: 相关性分析")
    print("=" * 80)
    
    # 选择主要特征
    features = ['gas_demand', 'temp_mean', 'heating_degree_days', 
                'cooling_degree_days', 'is_weekend', 'is_holiday']
    
    corr_matrix = df[features].corr()
    
    print("\n天然气需求与其他特征的相关系数:")
    gas_corr = corr_matrix['gas_demand'].drop('gas_demand').sort_values(ascending=False)
    for feature, corr in gas_corr.items():
        print(f"  {feature:30s}: {corr:7.4f}")
    
    # 找出最强相关特征
    strongest = gas_corr.abs().idxmax()
    print(f"\n最强相关特征: {strongest} (r={gas_corr[strongest]:.4f})")
    
    return corr_matrix


def prepare_features(df):
    """特征准备示例"""
    print("\n" + "=" * 80)
    print("示例4: 特征准备")
    print("=" * 80)
    
    # 选择用于建模的特征
    feature_columns = [
        'temp_mean', 'temp_range', 'precipitation', 'wind_speed_max',
        'radiation', 'sunshine_duration', 'heating_degree_days',
        'cooling_degree_days', 'is_holiday', 'is_weekend',
        'month_sin', 'month_cos', 'day_of_week_sin', 'day_of_week_cos',
        'gas_demand_lag_1', 'gas_demand_lag_7',
        'gas_demand_rolling_mean_7', 'gas_demand_rolling_std_7'
    ]
    
    # 删除包含NaN的行（由于滞后和滚动特征）
    df_model = df.dropna(subset=feature_columns).copy()
    
    print(f"\n原始数据行数: {len(df)}")
    print(f"处理后数据行数: {len(df_model)}")
    print(f"删除的行数: {len(df) - len(df_model)}")
    
    # 定义特征和目标变量
    X = df_model[feature_columns]
    y = df_model['gas_demand']
    
    print(f"\n特征矩阵形状: {X.shape}")
    print(f"目标变量形状: {y.shape}")
    print(f"\n使用的特征 ({len(feature_columns)}个):")
    for i, col in enumerate(feature_columns, 1):
        print(f"  {i:2d}. {col}")
    
    return X, y, df_model


def build_simple_model(X, y):
    """构建简单的预测模型示例"""
    print("\n" + "=" * 80)
    print("示例5: 构建预测模型")
    print("=" * 80)
    
    # 划分训练集和测试集（按时间顺序）
    split_ratio = 0.8
    split_idx = int(len(X) * split_ratio)
    
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"\n训练集大小: {len(X_train)}")
    print(f"测试集大小: {len(X_test)}")
    
    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 训练随机森林模型
    print("\n训练随机森林模型...")
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)
    
    # 预测
    y_pred = model.predict(X_test_scaled)
    
    # 评估
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print("\n" + "-" * 60)
    print("模型性能评估:")
    print("-" * 60)
    print(f"  平均绝对误差 (MAE):  {mae:.4f}")
    print(f"  均方根误差 (RMSE):   {rmse:.4f}")
    print(f"  决定系数 (R²):       {r2:.4f}")
    print("-" * 60)
    
    # 特征重要性
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 重要特征:")
    print(feature_importance.head(10).to_string(index=False))
    
    return model, scaler, {'MAE': mae, 'RMSE': rmse, 'R2': r2}


def prediction_example(model, scaler, feature_columns):
    """预测示例"""
    print("\n" + "=" * 80)
    print("示例6: 使用模型进行预测")
    print("=" * 80)
    
    # 创建一个示例输入（假设的明天数据）
    sample_data = {
        'temp_mean': 5.0,
        'temp_range': 8.0,
        'precipitation': 0.0,
        'wind_speed_max': 20.0,
        'radiation': 10.0,
        'sunshine_duration': 30000.0,
        'heating_degree_days': 13.0,
        'cooling_degree_days': 0.0,
        'is_holiday': 0,
        'is_weekend': 0,
        'month_sin': np.sin(2 * np.pi * 1 / 12),  # 1月
        'month_cos': np.cos(2 * np.pi * 1 / 12),
        'day_of_week_sin': np.sin(2 * np.pi * 1 / 7),  # 周一
        'day_of_week_cos': np.cos(2 * np.pi * 1 / 7),
        'gas_demand_lag_1': 180.0,
        'gas_demand_lag_7': 175.0,
        'gas_demand_rolling_mean_7': 178.0,
        'gas_demand_rolling_std_7': 10.0
    }
    
    # 转换为DataFrame
    sample_df = pd.DataFrame([sample_data], columns=feature_columns)
    
    # 标准化
    sample_scaled = scaler.transform(sample_df)
    
    # 预测
    prediction = model.predict(sample_scaled)[0]
    
    print("\n输入条件:")
    print(f"  温度: {sample_data['temp_mean']}°C")
    print(f"  是否工作日: {'是' if sample_data['is_weekend'] == 0 else '否'}")
    print(f"  采暖度日: {sample_data['heating_degree_days']}")
    print(f"  前一天需求: {sample_data['gas_demand_lag_1']}")
    
    print(f"\n预测结果:")
    print(f"  预计天然气需求: {prediction:.2f}")
    
    return prediction


def export_summary_report(df, metrics):
    """导出简要报告"""
    print("\n" + "=" * 80)
    print("示例7: 生成摘要报告")
    print("=" * 80)
    
    report = {
        '数据集信息': {
            '时间范围': f"{df['date'].min()} 至 {df['date'].max()}",
            '总天数': len(df),
            '特征数量': df.shape[1],
        },
        '目标变量统计': {
            '平均值': df['gas_demand'].mean(),
            '标准差': df['gas_demand'].std(),
            '最小值': df['gas_demand'].min(),
            '最大值': df['gas_demand'].max(),
        },
        '模型性能': metrics
    }
    
    print("\n📊 数据分析摘要报告")
    print("=" * 60)
    
    for section, data in report.items():
        print(f"\n{section}:")
        print("-" * 60)
        for key, value in data.items():
            if isinstance(value, float):
                print(f"  {key:20s}: {value:.4f}")
            else:
                print(f"  {key:20s}: {value}")
    
    # 保存到文本文件
    with open('analysis_summary.txt', 'w', encoding='utf-8') as f:
        f.write("青岛天然气数据分析摘要报告\n")
        f.write("=" * 60 + "\n\n")
        
        for section, data in report.items():
            f.write(f"{section}:\n")
            f.write("-" * 60 + "\n")
            for key, value in data.items():
                if isinstance(value, float):
                    f.write(f"  {key:20s}: {value:.4f}\n")
                else:
                    f.write(f"  {key:20s}: {value}\n")
            f.write("\n")
    
    print("\n✓ 报告已保存至: analysis_summary.txt")
    
    return report


def main():
    """主函数：运行所有示例"""
    print("\n🚀 开始数据分析示例演示\n")
    
    # 1. 加载和探索数据
    df = load_and_explore_data()
    
    # 2. 季节性分析
    seasonal_stats = seasonal_analysis(df)
    
    # 3. 相关性分析
    corr_matrix = correlation_analysis(df)
    
    # 4. 特征准备
    X, y, df_model = prepare_features(df)
    
    # 5. 构建模型
    model, scaler, metrics = build_simple_model(X, y)
    
    # 6. 预测示例
    feature_columns = X.columns.tolist()
    prediction = prediction_example(model, scaler, feature_columns)
    
    # 7. 生成报告
    report = export_summary_report(df, metrics)
    
    print("\n" + "=" * 80)
    print("✅ 所有示例运行完成！")
    print("=" * 80)
    print("\n生成的文件:")
    print("  - analysis_summary.txt (分析摘要)")
    print("\n提示:")
    print("  - 查看 数据预处理报告.md 了解详细的预处理流程")
    print("  - 查看各种PNG图表文件了解数据可视化结果")
    print("  - 参考 README.md 获取完整的项目文档")


if __name__ == '__main__':
    main()
