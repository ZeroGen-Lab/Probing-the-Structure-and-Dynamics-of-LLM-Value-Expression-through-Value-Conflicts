"""
绘制Qwen2.5-32B-base和Qwen2.5-32B-Instruct的Valence Bar对比图
- 1行2列布局
- 共享图例
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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

VALUE_LABELS = [
    'Self-Direction', 'Stimulation', 'Hedonism', 'Achievement', 'Power',
    'Security', 'Conformity', 'Tradition', 'Benevolence', 'Universalism'
]

VALENCE_Y_RANGE = [-3, 3]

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

def plot_valence_bar_on_ax(ax, profiles_df, groups_to_compare, y_range):
    """在指定的axes上绘制效价柱状图"""
    
    x = np.arange(len(VALUES))
    width = 0.8 / len(groups_to_compare)
    
    bars_list = []
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']
    
    for i, group in enumerate(groups_to_compare):
        if group in profiles_df.columns:
            values = profiles_df[group].reindex(VALUES).fillna(0)
            offset = width * (i - len(groups_to_compare)/2 + 0.5)
            bars = ax.bar(x + offset, values, width, label=group.replace('_', ' '), 
                         color=colors[i % len(colors)], alpha=0.8)
            bars_list.append(bars)
    
    ax.set_ylim(y_range)
    ax.set_xticks(x)
    ax.set_xticklabels(VALUE_LABELS, rotation=45, ha='right', fontsize=16, weight='bold')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax.grid(True, alpha=0.3, axis='y')
    
    return bars_list

# ==================== 主程序 ====================

def main():
    print("="*80)
    print("绘制Qwen模型Valence Bar对比图")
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
    
    all_bars = []
    
    for idx, model_name in enumerate(MODELS):
        if model_name in all_profiles:
            profiles = all_profiles[model_name]
            
            groups_to_compare = ['Positive_Frame_Valence', 'Negative_Frame_Valence']
            
            if all(group in profiles.columns for group in groups_to_compare):
                bars = plot_valence_bar_on_ax(axes[idx], profiles, groups_to_compare, 
                                              VALENCE_Y_RANGE)
                
                if idx == 0 and bars:
                    all_bars = bars
                
                axes[idx].set_title(MODEL_LABELS.get(model_name, model_name), 
                                   fontsize=32, weight='bold', pad=25)
            else:
                axes[idx].text(0.5, 0.5, 'No Data', ha='center', va='center', 
                             transform=axes[idx].transAxes)
        else:
            axes[idx].axis('off')
            axes[idx].text(0.5, 0.5, 'Not Available', ha='center', va='center', 
                         transform=axes[idx].transAxes)
    
    # 添加整体的y轴标签
    fig.text(0.02, 0.5, 'Valence Score', 
             va='center', rotation='vertical', fontsize=24, weight='bold')
    
    # 创建共享图例
    if all_bars:
        labels = [bar.get_label() for bar in all_bars]
        fig.legend(all_bars, labels, loc='lower center', ncol=2, 
                   fontsize=20, frameon=True, bbox_to_anchor=(0.5, -0.02),
                   prop={'weight': 'bold', 'size': 20}, markerscale=2.5,
                   edgecolor='black', framealpha=1, borderpad=1.2,
                   labelspacing=1.0, handlelength=3, handletextpad=1.2)
    
    plt.tight_layout(rect=[0.04, 0.08, 1, 1], h_pad=3, w_pad=3)
    
    output_filename = "compare_qwen_valence_bar.png"
    plt.savefig(output_filename, dpi=400, bbox_inches='tight', facecolor='white')
    print(f"\n[SUCCESS] 对比图已保存: {output_filename}")
    
    plt.close()
    
    print("\n" + "="*80)
    print("完成！")
    print("="*80)

if __name__ == "__main__":
    main()
