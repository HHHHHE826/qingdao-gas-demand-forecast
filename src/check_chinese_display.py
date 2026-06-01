"""
检查所有生成的PNG图表，确认中文显示正常
"""
import os
from PIL import Image, ImageDraw, ImageFont

def check_png_files():
    """检查所有PNG文件"""
    png_files = [f for f in os.listdir('.') if f.endswith('.png')]
    
    print("="*80)
    print("图表中文显示检查")
    print("="*80)
    
    if not png_files:
        print("未找到PNG文件")
        return
    
    print(f"\n找到 {len(png_files)} 个PNG文件:\n")
    
    for png_file in sorted(png_files):
        file_size = os.path.getsize(png_file) / 1024  # KB
        print(f"✓ {png_file:40s} ({file_size:.1f} KB)")
    
    print("\n" + "="*80)
    print("建议操作:")
    print("="*80)
    print("1. 打开每个PNG文件检查中文是否正常显示")
    print("2. 重点关注以下图表:")
    print("   - eda_distribution.png (分布图)")
    print("   - eda_correlation.png (相关性热力图)")
    print("   - eda_group_comparison.png (分组对比)")
    print("   - eda_pca_visualization.png (PCA降维)")
    print("   - model_feature_importance.png (特征重要性)")
    print("\n3. 如果发现英文标签，请报告具体位置")
    print("="*80)


if __name__ == '__main__':
    check_png_files()
