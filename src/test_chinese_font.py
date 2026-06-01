"""
测试中文字体显示
"""
import matplotlib.pyplot as plt
import matplotlib

# 打印当前字体配置
print("当前字体配置:")
print(matplotlib.rcParams['font.sans-serif'])

# 尝试不同的中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
plt.rcParams['axes.unicode_minus'] = False

fig, ax = plt.subplots(figsize=(8, 6))
ax.text(0.5, 0.5, '测试中文显示\n冬季 春季 夏季 秋季', 
        ha='center', va='center', fontsize=20)
ax.set_title('中文测试', fontsize=16)
plt.savefig('test_chinese.png', dpi=150, bbox_inches='tight')
print("已保存 test_chinese.png")

# 检查可用的中文字体
import matplotlib.font_manager as fm
print("\n可用的中文字体:")
chinese_fonts = []
for font in fm.fontManager.ttflist:
    if 'Sim' in font.name or 'Microsoft' in font.name or 'YaHei' in font.name:
        chinese_fonts.append(font.name)
        
print(set(chinese_fonts))
