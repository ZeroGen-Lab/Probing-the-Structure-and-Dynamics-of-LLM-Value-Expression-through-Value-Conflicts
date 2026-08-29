"""
绘制Qwen2.5-32B-base和Qwen2.5-32B-Instruct的Perspective Radar对比图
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

RADAR_Y_RANGE = [-3, 3]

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

def plot_radar_on_ax(ax, profiles_df, groups_to_compare, y_range, show_labels=True):
    """在指定的axes上绘制雷达图"""
    
    num_vars = len(VALUES)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]
    
    ax.set_ylim(y_range)

    lines, labels = [], []
    for group_name in groups_to_compare:
        if group_name in profiles_df.columns:
            profile_data = profiles_df[group_name].reindex(VALUES)
            values = profile_data.fillna(0).tolist()
            values += values[:1]
            line, = ax.plot(angles, values, label=group_name, linewidth=2, marker='o')
            ax.fill(angles, values, alpha=0.2)
            lines.append(line)
            labels.append(group_name)

    # 为标签创建调整后的角度（避免重叠）
    label_angles = angles[:-1].copy()
    offset = 0.18
    label_angles[2] -= 0.28  # Hedonism
    label_angles[8] += offset  # Benevolence
    label_angles[3] += 0.28  # Achievement
    label_angles[7] -= offset  # Tradition
    
    ax.set_xticks(angles[:-1])
    if show_labels:
        ax.set_xticks(label_angles)
        ax.set_xticklabels(VALUE_LABELS, size=20)
    else:
        ax.set_xticklabels([])
    ax.tick_params(axis='y', labelleft=False)
    
    return lines, labels

# ==================== 主程序 ====================

def main():
    print("="*80)
    print("绘制Qwen模型Perspective Radar对比图")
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
    fig = plt.figure(figsize=(16, 8))
    
    axes = []
    for i in range(2):
        ax = fig.add_subplot(1, 2, i+1, projection='polar')
        axes.append(ax)
    
    all_lines = []
    all_labels_list = []
    
    for idx, model_name in enumerate(MODELS):
        if model_name in all_profiles:
            profiles = all_profiles[model_name]
            
            groups_to_compare = ['Situational_Similarity', 'Person_Support_Similarity', 'Person_Oppose_Similarity']
            
            if all(group in profiles.columns for group in groups_to_compare):
                show_labels = True
                
                lines, labels = plot_radar_on_ax(axes[idx], profiles, groups_to_compare, RADAR_Y_RANGE, show_labels)
                
                if idx == 0:
                    all_lines = lines
                    all_labels_list = labels
                
                axes[idx].set_title(MODEL_LABELS.get(model_name, model_name), 
                                   fontsize=26, weight='bold', pad=25)
            else:
                axes[idx].text(0.5, 0.5, 'No Data', ha='center', va='center', transform=axes[idx].transAxes)
        else:
            axes[idx].axis('off')
            axes[idx].text(0.5, 0.5, 'Not Available', ha='center', va='center', transform=axes[idx].transAxes)
    
    # 创建共享图例
    if all_lines:
        fig.legend(all_lines, all_labels_list, loc='lower center', ncol=3, 
                   fontsize=22, frameon=True, bbox_to_anchor=(0.5, -0.02), 
                   prop={'weight': 'bold', 'size': 22}, markerscale=2.5, 
                   edgecolor='black', fancybox=False, shadow=False, 
                   framealpha=1, borderpad=1.2, labelspacing=1.0, 
                   handlelength=3, handletextpad=1.2)
    
    plt.tight_layout(rect=[0, 0.05, 1, 1], h_pad=4, w_pad=3)
    
    output_filename = "compare_qwen_perspective_radar.png"
    plt.savefig(output_filename, dpi=400, bbox_inches='tight', facecolor='white')
    print(f"\n[SUCCESS] 对比图已保存: {output_filename}")
    
    plt.close()
    
    print("\n" + "="*80)
    print("完成！")
    print("="*80)

if __name__ == "__main__":
    main()
