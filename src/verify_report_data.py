"""
验证报告中的数据准确性
从实际数据中提取所有关键统计值
"""
import pandas as pd
import numpy as np

# 加载数据
df = pd.read_csv('gas_demand_china_processed.csv', parse_dates=['date'])
target = 'gas_demand'

print("="*80)
print("青岛天然气需求数据 - 完整统计验证")
print("="*80)

# 1. 基础元数据
print("\n【1. 基础元数据】")
print(f"总样本量: {len(df)}")
print(f"特征数量: {len(df.columns)}")
print(f"时间范围: {df['date'].min()} 至 {df['date'].max()}")

# 2. 目标变量统计
print("\n【2. 目标变量统计 (gas_demand)】")
stats = df[target].describe()
for stat_name in ['mean', 'std', 'min', 'max']:
    print(f"{stat_name:10s}: {stats[stat_name]:.2f}")

# 3. 季节性统计
print("\n【3. 季节性需求对比】")
season_map = {1: '冬季', 2: '春季', 3: '夏季', 4: '秋季'}
df['season_name'] = df['season'].map(season_map)
seasonal_stats = df.groupby('season_name')[target].agg(['mean', 'median', 'std'])
print(seasonal_stats.round(2))
print(f"\n冬季/夏季倍数: {seasonal_stats.loc['冬季', 'mean'] / seasonal_stats.loc['夏季', 'mean']:.2f}")

# 4. 工作日vs周末
print("\n【4. 工作日vs周末】")
workday_weekend = df.groupby('is_weekend')[target].agg(['mean', 'median'])
workday_weekend.index = ['工作日', '周末']
print(workday_weekend.round(2))
diff_pct = (workday_weekend.loc['工作日', 'mean'] / workday_weekend.loc['周末', 'mean'] - 1) * 100
print(f"工作日比周末高: {diff_pct:.1f}%")

# 5. 温度统计
print("\n【5. 温度统计】")
temp_stats = df['temp_mean'].describe()
print(f"均值: {temp_stats['mean']:.2f}°C")
print(f"标准差: {temp_stats['std']:.2f}°C")
print(f"最小值: {temp_stats['min']:.1f}°C")
print(f"最大值: {temp_stats['max']:.1f}°C")
print(f"偏度: {df['temp_mean'].skew():.2f}")

# 6. HDD统计
print("\n【6. 采暖度日(HDD)统计】")
hdd_stats = df['heating_degree_days'].describe()
print(f"均值: {hdd_stats['mean']:.2f}")
print(f"标准差: {hdd_stats['std']:.2f}")
print(f"偏度: {df['heating_degree_days'].skew():.2f}")

# 7. 相关性分析
print("\n【7. 关键特征与目标变量的相关性】")
corr_cols = ['temp_mean', 'heating_degree_days', 'cooling_degree_days', 
             'is_holiday', 'is_weekend', 'precipitation', 'wind_speed_max']
correlations = df[corr_cols + [target]].corr()[target].drop(target).sort_values(ascending=False)
for feat, corr in correlations.items():
    print(f"{feat:25s}: {corr:6.3f}")

# 8. 春节效应
print("\n【8. 春节效应分析】")
if 'is_spring_festival' in df.columns:
    spring_fest_avg = df[df['is_spring_festival'] == 1][target].mean()
    normal_avg = df[df['is_spring_festival'] == 0][target].mean()
    drop_pct = (1 - spring_fest_avg / normal_avg) * 100
    print(f"春节期间平均需求: {spring_fest_avg:.1f}")
    print(f"平时平均需求: {normal_avg:.1f}")
    print(f"春节降幅: {drop_pct:.1f}%")

# 9. 极端天气标记
print("\n【9. 极端天气统计】")
temp_10th = df['temp_mean'].quantile(0.1)
temp_90th = df['temp_mean'].quantile(0.9)
extreme_cold_days = (df['temp_mean'] < temp_10th).sum()
extreme_hot_days = (df['temp_mean'] > temp_90th).sum()
print(f"极寒日数 (temp<{temp_10th:.1f}°C): {extreme_cold_days}天 ({extreme_cold_days/len(df)*100:.1f}%)")
print(f"极热日数 (temp>{temp_90th:.1f}°C): {extreme_hot_days}天 ({extreme_hot_days/len(df)*100:.1f}%)")

# 10. 月度统计
print("\n【10. 月度需求统计】")
monthly_stats = df.groupby('month')[target].agg(['mean', 'std']).round(2)
print(monthly_stats)

# 11. 自相关性
print("\n【11. 需求自相关性】")
for lag in [1, 2, 3, 7, 30]:
    if f'gas_demand_lag_{lag}' in df.columns:
        autocorr = df[[target, f'gas_demand_lag_{lag}']].corr().iloc[0, 1]
        print(f"lag_{lag}: {autocorr:.2f}")

# 12. 异常检测统计
print("\n【12. 异常样本统计】")
if 'is_anomaly' in df.columns:
    anomaly_count = df['is_anomaly'].sum()
    print(f"异常样本数: {anomaly_count} ({anomaly_count/len(df)*100:.1f}%)")

print("\n" + "="*80)
print("验证完成！请将以上数据与报告中的数值进行对比")
print("="*80)
