"""
中国青岛天然气日度消费数据集预处理脚本 (2018-2024)
功能：数据清洗、异常值处理、特征工程、数据标准化
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 设置显示选项
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)


def load_data(file_path):
    """加载数据并进行基本检查"""
    print("=" * 80)
    print("1. 数据加载与基本检查")
    print("=" * 80)
    
    df = pd.read_csv(file_path, parse_dates=['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    print(f"\n数据形状: {df.shape}")
    print(f"时间范围: {df['date'].min()} 至 {df['date'].max()}")
    print(f"总天数: {len(df)}")
    print(f"\n前5行数据:")
    print(df.head())
    print(f"\n数据类型:")
    print(df.dtypes)
    print(f"\n基本统计信息:")
    print(df.describe().round(2))
    
    return df


def check_missing_values(df):
    """检查缺失值"""
    print("\n" + "=" * 80)
    print("2. 缺失值检查")
    print("=" * 80)
    
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({
        '缺失数量': missing,
        '缺失比例(%)': missing_pct
    })
    missing_df = missing_df[missing_df['缺失数量'] > 0]
    
    if missing_df.empty:
        print("\n✓ 数据集中没有缺失值")
    else:
        print("\n发现缺失值:")
        print(missing_df)
    
    return missing_df


def handle_missing_values(df):
    """处理缺失值"""
    print("\n" + "=" * 80)
    print("3. 缺失值处理")
    print("=" * 80)
    
    df_clean = df.copy()
    
    # 对于数值列，使用前向填充和后向填充
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    
    # 记录填充前的缺失值数量
    before_missing = df_clean[numeric_cols].isnull().sum().sum()
    
    # 前向填充
    df_clean[numeric_cols] = df_clean[numeric_cols].fillna(method='ffill')
    # 后向填充（处理开头的缺失值）
    df_clean[numeric_cols] = df_clean[numeric_cols].fillna(method='bfill')
    
    after_missing = df_clean[numeric_cols].isnull().sum().sum()
    
    print(f"填充前缺失值总数: {before_missing}")
    print(f"填充后缺失值总数: {after_missing}")
    print("✓ 使用前后向填充方法处理缺失值")
    
    return df_clean


def detect_outliers_iqr(df, columns=None, multiplier=1.5):
    """使用IQR方法检测异常值"""
    print("\n" + "=" * 80)
    print("4. 异常值检测 (IQR方法)")
    print("=" * 80)
    
    if columns is None:
        columns = ['gas_demand', 'temp_mean', 'precipitation', 'wind_speed_max']
    
    outlier_info = {}
    
    for col in columns:
        if col not in df.columns:
            continue
            
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR
        
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        
        outlier_info[col] = {
            'Q1': Q1,
            'Q3': Q3,
            'IQR': IQR,
            '下界': lower_bound,
            '上界': upper_bound,
            '异常值数量': len(outliers),
            '异常值比例(%)': round(len(outliers) / len(df) * 100, 2)
        }
        
        print(f"\n{col}:")
        print(f"  正常范围: [{lower_bound:.2f}, {upper_bound:.2f}]")
        print(f"  异常值数量: {len(outliers)} ({outlier_info[col]['异常值比例(%)']}%)")
    
    return outlier_info


def handle_outliers(df, columns=None, method='clip'):
    """处理异常值"""
    print("\n" + "=" * 80)
    print("5. 异常值处理")
    print("=" * 80)
    
    df_outlier = df.copy()
    
    if columns is None:
        columns = ['gas_demand', 'temp_mean', 'precipitation', 'wind_speed_max']
    
    for col in columns:
        if col not in df_outlier.columns:
            continue
            
        Q1 = df_outlier[col].quantile(0.25)
        Q3 = df_outlier[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        if method == 'clip':
            # 截断法：将异常值限制在边界内
            df_outlier[col] = df_outlier[col].clip(lower=lower_bound, upper=upper_bound)
            print(f"{col}: 使用截断法处理异常值 [下限={lower_bound:.2f}, 上限={upper_bound:.2f}]")
        elif method == 'remove':
            # 删除法：移除包含异常值的行
            before_len = len(df_outlier)
            df_outlier = df_outlier[
                (df_outlier[col] >= lower_bound) & 
                (df_outlier[col] <= upper_bound)
            ]
            removed = before_len - len(df_outlier)
            print(f"{col}: 删除了 {removed} 个异常值样本")
    
    print("✓ 异常值处理完成")
    return df_outlier


def feature_engineering(df):
    """特征工程"""
    print("\n" + "=" * 80)
    print("6. 特征工程")
    print("=" * 80)
    
    df_feat = df.copy()
    
    # 时间特征
    df_feat['year'] = df_feat['date'].dt.year
    df_feat['month'] = df_feat['date'].dt.month
    df_feat['day'] = df_feat['date'].dt.day
    df_feat['day_of_week'] = df_feat['date'].dt.dayofweek  # 0=Monday, 6=Sunday
    df_feat['day_of_year'] = df_feat['date'].dt.dayofyear
    df_feat['quarter'] = df_feat['date'].dt.quarter
    df_feat['week_of_year'] = df_feat['date'].dt.isocalendar().week.astype(int)
    
    # 季节特征
    def get_season(month):
        if month in [12, 1, 2]:
            return 1  # 冬季
        elif month in [3, 4, 5]:
            return 2  # 春季
        elif month in [6, 7, 8]:
            return 3  # 夏季
        else:
            return 4  # 秋季
    
    df_feat['season'] = df_feat['month'].apply(get_season)
    
    # 是否周末（如果不存在）
    if 'is_weekend' not in df_feat.columns:
        df_feat['is_weekend'] = (df_feat['day_of_week'] >= 5).astype(int)
    
    # 温度相关特征
    if all(col in df_feat.columns for col in ['temp_max', 'temp_min']):
        df_feat['temp_range'] = df_feat['temp_max'] - df_feat['temp_min']
        df_feat['temp_mean'] = (df_feat['temp_max'] + df_feat['temp_min']) / 2
    
    # 冷暖度日（Heating/Cooling Degree Days）
    base_temp_heating = 18  # 采暖基准温度
    base_temp_cooling = 22  # 制冷基准温度
    
    df_feat['heating_degree_days'] = np.maximum(0, base_temp_heating - df_feat['temp_mean'])
    df_feat['cooling_degree_days'] = np.maximum(0, df_feat['temp_mean'] - base_temp_cooling)
    
    # 滞后特征（针对gas_demand）
    if 'gas_demand' in df_feat.columns:
        df_feat['gas_demand_lag_1'] = df_feat['gas_demand'].shift(1)  # 前一天
        df_feat['gas_demand_lag_7'] = df_feat['gas_demand'].shift(7)  # 一周前
        df_feat['gas_demand_lag_30'] = df_feat['gas_demand'].shift(30)  # 30天前
        
        # 滚动统计特征
        df_feat['gas_demand_rolling_mean_7'] = df_feat['gas_demand'].rolling(window=7).mean()
        df_feat['gas_demand_rolling_std_7'] = df_feat['gas_demand'].rolling(window=7).std()
        df_feat['gas_demand_rolling_mean_30'] = df_feat['gas_demand'].rolling(window=30).mean()
        df_feat['gas_demand_rolling_std_30'] = df_feat['gas_demand'].rolling(window=30).std()
        
        # 周期性特征（正弦余弦编码）
        df_feat['month_sin'] = np.sin(2 * np.pi * df_feat['month'] / 12)
        df_feat['month_cos'] = np.cos(2 * np.pi * df_feat['month'] / 12)
        df_feat['day_of_week_sin'] = np.sin(2 * np.pi * df_feat['day_of_week'] / 7)
        df_feat['day_of_week_cos'] = np.cos(2 * np.pi * df_feat['day_of_week'] / 7)
        df_feat['day_of_year_sin'] = np.sin(2 * np.pi * df_feat['day_of_year'] / 365)
        df_feat['day_of_year_cos'] = np.cos(2 * np.pi * df_feat['day_of_year'] / 365)
    
    print("✓ 已创建以下特征:")
    print("  - 时间特征: year, month, day, day_of_week, day_of_year, quarter, week_of_year, season")
    print("  - 温度特征: temp_range, heating_degree_days, cooling_degree_days")
    print("  - 滞后特征: gas_demand_lag_1, lag_7, lag_30")
    print("  - 滚动统计: rolling_mean_7, rolling_std_7, rolling_mean_30, rolling_std_30")
    print("  - 周期编码: month_sin/cos, day_of_week_sin/cos, day_of_year_sin/cos")
    
    return df_feat


def normalize_data(df, columns=None, method='standard'):
    """数据标准化/归一化"""
    print("\n" + "=" * 80)
    print("7. 数据标准化/归一化")
    print("=" * 80)
    
    df_norm = df.copy()
    
    if columns is None:
        columns = ['gas_demand', 'temp_mean', 'precipitation', 'wind_speed_max', 
                   'radiation', 'sunshine_duration']
    
    # 只选择存在的列
    columns = [col for col in columns if col in df_norm.columns]
    
    if method == 'standard':
        # Z-Score标准化
        for col in columns:
            mean = df_norm[col].mean()
            std = df_norm[col].std()
            df_norm[f'{col}_normalized'] = (df_norm[col] - mean) / std
        print("✓ 使用Z-Score标准化方法")
        
    elif method == 'minmax':
        # Min-Max归一化
        for col in columns:
            min_val = df_norm[col].min()
            max_val = df_norm[col].max()
            df_norm[f'{col}_normalized'] = (df_norm[col] - min_val) / (max_val - min_val)
        print("✓ 使用Min-Max归一化方法")
    
    return df_norm


def generate_quality_report(df_original, df_processed):
    """生成数据质量报告"""
    print("\n" + "=" * 80)
    print("8. 数据质量报告")
    print("=" * 80)
    
    report = {
        '原始数据行数': len(df_original),
        '处理后数据行数': len(df_processed),
        '原始数据列数': len(df_original.columns),
        '处理后数据列数': len(df_processed.columns),
        '新增特征数': len(df_processed.columns) - len(df_original.columns),
    }
    
    print("\n数据质量摘要:")
    for key, value in report.items():
        print(f"  {key}: {value}")
    
    # 检查重复值
    duplicates = df_processed.duplicated(subset=['date']).sum()
    print(f"\n  重复日期记录: {duplicates}")
    
    # 最终数据统计
    print(f"\n处理后数据统计:")
    numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
    print(df_processed[numeric_cols].describe().round(2))
    
    return report


def save_processed_data(df, output_path):
    """保存处理后的数据"""
    print("\n" + "=" * 80)
    print("9. 保存处理后的数据")
    print("=" * 80)
    
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"✓ 数据已保存至: {output_path}")
    print(f"  文件大小: {df.shape[0]} 行 × {df.shape[1]} 列")


def main():
    """主函数：执行完整的数据预处理流程"""
    input_file = '../data/gas_demand_china.csv'
    output_file = '../data/gas_demand_china_processed.csv'
    
    print("\n" + "🚀 开始数据预处理流程" + "\n")
    
    # 1. 加载数据
    df = load_data(input_file)
    df_original = df.copy()
    
    # 2. 检查缺失值
    missing_info = check_missing_values(df)
    
    # 3. 处理缺失值
    df = handle_missing_values(df)
    
    # 4. 检测异常值
    outlier_info = detect_outliers_iqr(df)
    
    # 5. 处理异常值（使用截断法）
    df = handle_outliers(df, method='clip')
    
    # 6. 特征工程
    df = feature_engineering(df)
    
    # 7. 数据标准化
    df = normalize_data(df, method='standard')
    
    # 8. 生成质量报告
    report = generate_quality_report(df_original, df)
    
    # 9. 保存处理后的数据
    save_processed_data(df, output_file)
    
    print("\n" + "=" * 80)
    print("✅ 数据预处理完成！")
    print("=" * 80)
    
    return df


if __name__ == '__main__':
    processed_df = main()
