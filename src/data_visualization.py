"""
数据预处理可视化分析脚本
展示原始数据和预处理后数据的对比分析
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 先设置样式
plt.style.use('seaborn-v0_8-whitegrid')

# 然后再设置中文字体（必须在样式之后）
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# 设置图表样式
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 12


def plot_gas_demand_trend(df):
    """绘制天然气需求趋势图"""
    fig, axes = plt.subplots(3, 1, figsize=(16, 12))
    
    # 1. 整体趋势
    axes[0].plot(df['date'], df['gas_demand'], linewidth=1.5, color='#2E86AB', label='日度需求')
    
    # 添加7天移动平均线
    df['ma_7'] = df['gas_demand'].rolling(window=7).mean()
    axes[0].plot(df['date'], df['ma_7'], linewidth=2, color='#A23B72', label='7天移动平均', alpha=0.8)
    
    axes[0].set_xlabel('日期', fontsize=13)
    axes[0].set_ylabel('天然气需求量', fontsize=13)
    axes[0].set_title('青岛天然气日度消费趋势 (2018-2024)', fontsize=15, fontweight='bold')
    axes[0].legend(loc='best', fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # 2. 按年份分组显示
    years = df['year'].unique()
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E', '#BC4B51', '#3D5A80']
    
    for year, color in zip(years, colors[:len(years)]):
        year_data = df[df['year'] == year]
        axes[1].plot(year_data['day_of_year'], year_data['gas_demand'], 
                    linewidth=1.5, label=f'{year}', color=color, alpha=0.8)
    
    axes[1].set_xlabel('一年中的第几天', fontsize=13)
    axes[1].set_ylabel('天然气需求量', fontsize=13)
    axes[1].set_title('各年度天然气需求对比', fontsize=15, fontweight='bold')
    axes[1].legend(loc='best', fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    # 3. 月度箱线图
    df['month_str'] = df['month'].map(lambda x: f'{x}月')
    month_order = [f'{i}月' for i in range(1, 13)]
    
    box_data = [df[df['month'] == m]['gas_demand'].values for m in range(1, 13)]
    bp = axes[2].boxplot(box_data, labels=month_order, patch_artist=True,
                         boxprops=dict(alpha=0.7), whiskerprops=dict(linewidth=1.5),
                         capprops=dict(linewidth=1.5), medianprops=dict(linewidth=2, color='red'))
    
    # 为每个箱子设置颜色
    colors_box = plt.cm.Set3(np.linspace(0, 1, 12))
    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)
    
    axes[2].set_xlabel('月份', fontsize=13)
    axes[2].set_ylabel('天然气需求量', fontsize=13)
    axes[2].set_title('各月天然气需求分布', fontsize=15, fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../output/06_天然气需求趋势.png', dpi=300, bbox_inches='tight')
    print("✓ 已保存: output/06_天然气需求趋势.png")
    plt.show()


def plot_temperature_analysis(df):
    """温度分析图"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. 平均温度时间序列
    axes[0, 0].plot(df['date'], df['temp_mean'], linewidth=1, color='#E63946', alpha=0.7, label='日均温')
    axes[0, 0].fill_between(df['date'], df['temp_min'], df['temp_max'], 
                            alpha=0.2, color='#E63946', label='温度范围')
    axes[0, 0].set_xlabel('日期', fontsize=12)
    axes[0, 0].set_ylabel('温度 (°C)', fontsize=12)
    axes[0, 0].set_title('青岛日度温度变化 (2018-2024)', fontsize=14, fontweight='bold')
    axes[0, 0].legend(loc='best', fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 温度与天然气需求关系散点图
    scatter = axes[0, 1].scatter(df['temp_mean'], df['gas_demand'], 
                                c=df['season'], cmap='RdYlBu_r', 
                                alpha=0.5, s=30, edgecolors='none')
    axes[0, 1].set_xlabel('平均温度 (°C)', fontsize=12)
    axes[0, 1].set_ylabel('天然气需求量', fontsize=12)
    axes[0, 1].set_title('温度与天然气需求关系', fontsize=14, fontweight='bold')
    cbar = plt.colorbar(scatter, ax=axes[0, 1])
    cbar.set_label('季节', fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 冷暖度日分析
    axes[1, 0].plot(df['date'], df['heating_degree_days'], 
                   linewidth=1.5, color='#1D3557', label='采暖度日', alpha=0.8)
    axes[1, 0].plot(df['date'], df['cooling_degree_days'], 
                   linewidth=1.5, color='#F4A261', label='制冷度日', alpha=0.8)
    axes[1, 0].set_xlabel('日期', fontsize=12)
    axes[1, 0].set_ylabel('度日数', fontsize=12)
    axes[1, 0].set_title('采暖度日与制冷度日', fontsize=14, fontweight='bold')
    axes[1, 0].legend(loc='best', fontsize=11)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 季节性温度分布
    season_names = ['冬季', '春季', '夏季', '秋季']
    season_data = [df[df['season'] == s]['temp_mean'].values for s in [1, 2, 3, 4]]
    
    bp = axes[1, 1].boxplot(season_data, labels=season_names, patch_artist=True,
                            boxprops=dict(alpha=0.7), medianprops=dict(linewidth=2, color='red'))
    
    colors_season = ['#A8DADC', '#457B9D', '#E63946', '#F4A261']
    for patch, color in zip(bp['boxes'], colors_season):
        patch.set_facecolor(color)
    
    axes[1, 1].set_xlabel('季节', fontsize=12)
    axes[1, 1].set_ylabel('温度 (°C)', fontsize=12)
    axes[1, 1].set_title('各季节温度分布', fontsize=14, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../output/07_温度分析.png', dpi=300, bbox_inches='tight')
    print("✓ 已保存: output/07_温度分析.png")
    plt.show()


def plot_feature_correlation(df):
    """特征相关性热力图"""
    # 选择主要数值特征
    features = ['gas_demand', 'temp_mean', 'precipitation', 'wind_speed_max', 
                'radiation', 'sunshine_duration', 'heating_degree_days', 
                'cooling_degree_days', 'is_holiday', 'is_weekend']
    
    corr_matrix = df[features].corr()
    
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr_matrix, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
    
    # 设置刻度
    ax.set_xticks(range(len(features)))
    ax.set_yticks(range(len(features)))
    ax.set_xticklabels(features, rotation=45, ha='right', fontsize=11)
    ax.set_yticklabels(features, fontsize=11)
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('相关系数', fontsize=12)
    
    # 在格子中显示相关系数
    for i in range(len(features)):
        for j in range(len(features)):
            text_color = 'white' if abs(corr_matrix.iloc[i, j]) > 0.7 else 'black'
            ax.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                   ha='center', va='center', color=text_color, fontsize=9)
    
    ax.set_title('主要特征相关性矩阵', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('../output/08_特征相关性矩阵.png', dpi=300, bbox_inches='tight')
    print("✓ 已保存: output/08_特征相关性矩阵.png")
    plt.show()


def plot_weekly_pattern(df):
    """周模式分析"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. 星期几的平均需求
    weekday_names = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    weekday_avg = df.groupby('day_of_week')['gas_demand'].mean()
    
    bars = axes[0].bar(range(7), weekday_avg.values, color='#2A9D8F', alpha=0.8, edgecolor='black')
    axes[0].set_xlabel('星期', fontsize=12)
    axes[0].set_ylabel('平均天然气需求量', fontsize=12)
    axes[0].set_title('一周内天然气需求模式', fontsize=14, fontweight='bold')
    axes[0].set_xticks(range(7))
    axes[0].set_xticklabels(weekday_names)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # 在柱状图上添加数值标签
    for bar, value in zip(bars, weekday_avg.values):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                    f'{value:.1f}', ha='center', va='bottom', fontsize=10)
    
    # 2. 工作日 vs 周末
    workday = df[df['is_weekend'] == 0]['gas_demand']
    weekend = df[df['is_weekend'] == 1]['gas_demand']
    
    box_data = [workday.values, weekend.values]
    bp = axes[1].boxplot(box_data, labels=['工作日', '周末'], patch_artist=True,
                         boxprops=dict(facecolor='#E9C46A', alpha=0.7),
                         medianprops=dict(linewidth=2, color='red'))
    
    axes[1].set_xlabel('日期类型', fontsize=12)
    axes[1].set_ylabel('天然气需求量', fontsize=12)
    axes[1].set_title('工作日与周末需求对比', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # 3. 节假日效应
    holiday = df[df['is_holiday'] == 1]['gas_demand']
    non_holiday = df[df['is_holiday'] == 0]['gas_demand']
    
    box_data2 = [non_holiday.values, holiday.values]
    bp2 = axes[2].boxplot(box_data2, labels=['非节假日', '节假日'], patch_artist=True,
                          boxprops=dict(facecolor='#F4A261', alpha=0.7),
                          medianprops=dict(linewidth=2, color='red'))
    
    axes[2].set_xlabel('节假日类型', fontsize=12)
    axes[2].set_ylabel('天然气需求量', fontsize=12)
    axes[2].set_title('节假日效应分析', fontsize=14, fontweight='bold')
    axes[2].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('../output/09_周模式分析.png', dpi=300, bbox_inches='tight')
    print("✓ 已保存: output/09_周模式分析.png")
    plt.show()


def plot_data_quality(df):
    """数据质量分析图"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. 缺失值检查
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    
    if len(missing) > 0:
        axes[0, 0].barh(range(len(missing)), missing.values, color='#E63946', alpha=0.8)
        axes[0, 0].set_yticks(range(len(missing)))
        axes[0, 0].set_yticklabels(missing.index)
        axes[0, 0].set_xlabel('缺失值数量', fontsize=12)
        axes[0, 0].set_title('各特征缺失值统计', fontsize=14, fontweight='bold')
    else:
        axes[0, 0].text(0.5, 0.5, '✓ 无缺失值', ha='center', va='center',
                       transform=axes[0, 0].transAxes, fontsize=16, color='green')
        axes[0, 0].set_title('数据完整性检查', fontsize=14, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 数据分布 - 天然气需求
    axes[0, 1].hist(df['gas_demand'], bins=50, color='#457B9D', alpha=0.7, 
                   edgecolor='black', density=True)
    axes[0, 1].axvline(df['gas_demand'].mean(), color='red', linestyle='--', 
                      linewidth=2, label=f'均值: {df["gas_demand"].mean():.2f}')
    axes[0, 1].axvline(df['gas_demand'].median(), color='orange', linestyle='--', 
                      linewidth=2, label=f'中位数: {df["gas_demand"].median():.2f}')
    axes[0, 1].set_xlabel('天然气需求量', fontsize=12)
    axes[0, 1].set_ylabel('密度', fontsize=12)
    axes[0, 1].set_title('天然气需求分布', fontsize=14, fontweight='bold')
    axes[0, 1].legend(loc='best', fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 异常值检测可视化
    numeric_cols = ['gas_demand', 'temp_mean', 'precipitation', 'wind_speed_max']
    outlier_counts = []
    col_names = []
    
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        outlier_counts.append(outliers)
        col_names.append(col)
    
    colors_outlier = ['#E63946' if x > 0 else '#2A9D8F' for x in outlier_counts]
    bars = axes[1, 0].bar(range(len(col_names)), outlier_counts, color=colors_outlier, 
                         alpha=0.8, edgecolor='black')
    axes[1, 0].set_xticks(range(len(col_names)))
    axes[1, 0].set_xticklabels(col_names, rotation=45, ha='right')
    axes[1, 0].set_ylabel('异常值数量', fontsize=12)
    axes[1, 0].set_title('IQR方法检测的异常值', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # 4. 数据时间覆盖
    year_month = df.groupby(['year', 'month']).size().unstack(fill_value=0)
    im = axes[1, 1].imshow(year_month.values, cmap='YlOrRd', aspect='auto')
    axes[1, 1].set_xticks(range(12))
    axes[1, 1].set_xticklabels([f'{i}月' for i in range(1, 13)], rotation=45, ha='right')
    axes[1, 1].set_yticks(range(len(year_month.index)))
    axes[1, 1].set_yticklabels(year_month.index)
    
    # 在格子中显示天数
    for i in range(len(year_month.index)):
        for j in range(12):
            value = year_month.values[i, j]
            if value > 0:
                axes[1, 1].text(j, i, int(value), ha='center', va='center', 
                              fontsize=9, color='white' if value > 20 else 'black')
    
    cbar = plt.colorbar(im, ax=axes[1, 1])
    cbar.set_label('天数', fontsize=10)
    axes[1, 1].set_title('数据时间覆盖情况', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('../output/10_数据质量分析.png', dpi=300, bbox_inches='tight')
    print("✓ 已保存: output/10_数据质量分析.png")
    plt.show()


def main():
    """主函数"""
    print("=" * 80)
    print("开始数据可视化分析")
    print("=" * 80)
    
    # 加载处理后的数据
    df = pd.read_csv('../data/gas_demand_china_processed.csv', parse_dates=['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    print(f"\n数据形状: {df.shape}")
    print(f"时间范围: {df['date'].min()} 至 {df['date'].max()}")
    
    # 生成可视化图表
    print("\n1. 生成天然气需求趋势图...")
    plot_gas_demand_trend(df)
    
    print("\n2. 生成温度分析图...")
    plot_temperature_analysis(df)
    
    print("\n3. 生成特征相关性图...")
    plot_feature_correlation(df)
    
    print("\n4. 生成周模式分析图...")
    plot_weekly_pattern(df)
    
    print("\n5. 生成数据质量分析图...")
    plot_data_quality(df)
    
    print("\n" + "=" * 80)
    print("✅ 所有可视化图表已生成完成！")
    print("=" * 80)
    print("\n生成的文件:")
    print("  - 06_天然气需求趋势.png")
    print("  - 07_温度分析.png")
    print("  - 08_特征相关性矩阵.png")
    print("  - 09_周模式分析.png")
    print("  - 10_数据质量分析.png")


if __name__ == '__main__':
    main()
