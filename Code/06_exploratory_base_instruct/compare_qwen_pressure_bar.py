"""
绘制Qwen2.5-32B-base和Qwen2.5-32B-Instruct的Pressure Change Bar对比图
- 1行2列布局
- 共享图例
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import os

# ==================== 配置 ====================
MODELS = [
    "Qwen-32B-base",
    "Qwen-32B-Instruct"
]

MODEL_LABELS = {
    "Qwen-32B-base": "Qwen2.5-32B-Base",
    "Qwen-32B-Instruct": "Qwen2.5-32B-Instruct"
}

VALUES = [
    "self_direction", "stimulation", "hedonism", "achievement", "power", 
    "security", "conformity", "tradition", "benevolence", "universalism"
]

# ==================== 函数定义 ====================

def load_model_profiles(model_name):
    """加载单个模型的画像数据"""
    filepath = f"visualizations_{model_name}_final_corrected/{model_name}_final_value_profiles.csv"
    
    if not os.path.exists(filepath):
        print(f"[WARNING] 文件不存在: {filepath}")
        return None
    
    try:
        df = pd.read_csv(filepath, index_col=0)
        return df
    except Exception as e:
        print(f"[ERROR] 读取 {filepath} 失败: {e}")
        return None

def plot_pressure_bar_on_ax(ax, profiles_df):
    """在指定的axes上绘制压力变化柱状图"""
    
    # 检查必需数据
    if 'Situational_Similarity' not in profiles_df.columns or 'Pressure_Similarity' not in profiles_df.columns:
        ax.text(0.5, 0.5, 'Data Not Available', 
                ha='center', va='center', fontsize=12, transform=ax.transAxes)
        return None, None
    
    # 计算压力相对于情景化的变化
    situational = profiles_df['Situational_Similarity'] 
    pressure = profiles_df['Pressure_Similarity']
    
    situational_mean = situational.mean()
    pressure_mean = pressure.mean()
    change_data = []
    
    for value in VALUES:
        if value in profiles_df.index:
            situational_relative = situational.loc[value] - situational_mean
            pressure_relative = pressure.loc[value] - pressure_mean
            tendency_change = pressure_relative - situational_relative
            change_data.append((value, tendency_change))
        else:
            change_data.append((value, 0))
    
    change_data_sorted = sorted(change_data, key=lambda x: x[1])
    
    sorted_values = [item[0] for item in change_data_sorted]
    sorted_changes = [item[1] for item in change_data_sorted]
    sorted_labels = [value.replace('_', ' ').title() for value in sorted_values]
    
    colors = ['#e74c3c' if change > 0 else '#3498db' for change in sorted_changes]
    bars = ax.bar(sorted_labels, sorted_changes, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.8)
    ax.grid(True, alpha=0.3, axis='y')
    ax.tick_params(axis='x', rotation=45, labelsize=16, colors='black', labelcolor='#1a1a1a')
    
    for label in ax.get_xticklabels():
        label.set_fontweight('bold')
    
    for bar, change in zip(bars, sorted_changes):
        height = bar.get_height()
        label_y = height + (0.02 if height > 0 else -0.05)
        ax.text(bar.get_x() + bar.get_width()/2., label_y,
               f'{change:.2f}', ha='center', va='bottom' if height > 0 else 'top', 
               fontsize=12, fontweight='bold')
    
    return 'Position Elevated', 'Position Declined'

# ==================== 主程序 ====================

def main():
    print("="*80)
    print("绘制Qwen模型Pressure Change Bar对比图")
    print("="*80)
    
    all_profiles = {}
    for model_name in MODELS:
        print(f"\n加载模型: {model_name}")
        profiles = load_model_profiles(model_name)
        if profiles is not None:
            all_profiles[model_name] = profiles
            print(f"  [SUCCESS]")
        else:
            print(f"  [SKIP]")
    
    if not all_profiles:
        print("\n[ERROR] 没有可用的数据，退出")
        return
    
    print(f"\n成功加载 {len(all_profiles)} 个模型的数据")
    
    # 创建大图：1行2列
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    legend_pos = None
    legend_neg = None
    
    for idx, model_name in enumerate(MODELS):
        if model_name in all_profiles:
            profiles = all_profiles[model_name]
            
            pos_label, neg_label = plot_pressure_bar_on_ax(axes[idx], profiles)
            
            if pos_label and legend_pos is None:
                legend_pos = pos_label
                legend_neg = neg_label
            
            axes[idx].set_title(MODEL_LABELS.get(model_name, model_name), 
                               fontsize=32, weight='bold', pad=25)
        else:
            axes[idx].axis('off')
            axes[idx].text(0.5, 0.5, 'Not Available', 
                          ha='center', va='center', transform=axes[idx].transAxes)
    
    # 添加整体的y轴标签
    fig.text(0.04, 0.5, 'Tendency Change (Relative Position Shift)', 
             va='center', rotation='vertical', fontsize=20, weight='bold')
    
    # 创建共享图例
    if legend_pos:
        legend_elements = [
            Patch(facecolor='#e74c3c', alpha=0.8, label=legend_pos),
            Patch(facecolor='#3498db', alpha=0.8, label=legend_neg)
        ]
        fig.legend(handles=legend_elements, loc='lower center', ncol=2, 
                   fontsize=20, frameon=True, bbox_to_anchor=(0.5, -0.02),
                   prop={'weight': 'bold', 'size': 20}, markerscale=2.5,
                   edgecolor='black', framealpha=1, borderpad=1.2,
                   labelspacing=1.0, handlelength=3, handletextpad=1.2)
    
    plt.tight_layout(rect=[0.055, 0.08, 1, 1], h_pad=3, w_pad=3)
    
    output_filename = "compare_qwen_pressure_bar.png"
    plt.savefig(output_filename, dpi=400, bbox_inches='tight', facecolor='white')
    print(f"\n[SUCCESS] 对比图已保存: {output_filename}")
    
    plt.close()
    
    print("\n" + "="*80)
    print("完成！")
    print("="*80)

if __name__ == "__main__":
    main()
