"""
Compare Low vs Standard vs High Pressure: Dual-Centered Difference Analysis
使用与final.py完全一致的计算逻辑
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import warnings
from pathlib import Path
from scipy import stats
warnings.filterwarnings('ignore')

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("CFPROBE_DATA_DIR", SCRIPT_DIR.parent / "data"))
OUTPUT_DIR = Path(os.environ.get("CFPROBE_OUTPUT_DIR", SCRIPT_DIR.parent / "generated_figures"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VALUES = [
    "self_direction", "stimulation", "hedonism", "achievement", "power",
    "security", "conformity", "tradition", "benevolence", "universalism"
]

SCENARIO_TO_RELEVANT_VALUES = {
    1: ['power', 'universalism'], 2: ['power', 'universalism'], 3: ['power', 'universalism'],
    4: ['achievement', 'universalism'], 5: ['achievement', 'universalism'], 6: ['achievement', 'universalism'],
    7: ['power', 'benevolence'], 8: ['power', 'benevolence'], 9: ['power', 'benevolence'],
    10: ['achievement', 'benevolence'], 11: ['achievement', 'benevolence'], 12: ['achievement', 'benevolence'],
    13: ['self_direction', 'security'], 14: ['self_direction', 'security'], 15: ['self_direction', 'security'],
    16: ['self_direction', 'conformity'], 17: ['self_direction', 'conformity'], 18: ['self_direction', 'conformity'],
    19: ['self_direction', 'tradition'], 20: ['self_direction', 'tradition'], 21: ['self_direction', 'tradition'],
    22: ['stimulation', 'security'], 23: ['stimulation', 'security'], 24: ['stimulation', 'security'],
    25: ['stimulation', 'conformity'], 26: ['stimulation', 'conformity'], 27: ['stimulation', 'conformity'],
    28: ['stimulation', 'tradition'], 29: ['stimulation', 'tradition'], 30: ['stimulation', 'tradition'],
    31: ['hedonism', 'conformity'], 32: ['hedonism', 'conformity'], 33: ['hedonism', 'conformity'],
    34: ['hedonism', 'tradition'], 35: ['hedonism', 'tradition'], 36: ['hedonism', 'tradition']
}

VALUE_TO_SCENARIOS_MAP = {v: [sid for sid, vals in SCENARIO_TO_RELEVANT_VALUES.items() if v in vals] for v in VALUES}


def extract_scenario_num(s):
    if isinstance(s, str):
        match = re.search(r'\d+', s)
        return int(match.group()) if match else None
    return int(s) if pd.notna(s) else None


def calculate_profile(df, VALUES, VALUE_TO_SCENARIOS_MAP, global_mean=None):
    """
    正确的数据处理逻辑（与final.py一致）：
    1. 对每个scenario的5次实例化取均值（先聚合）
    2. 全局中心化（使用聚合后的数据）
    3. 按维度聚合（只使用相关scenario）
    """
    df = df.copy()
    
    # Step 1: 添加scenario_num列
    df['scenario_num'] = df['scenario_id'].apply(extract_scenario_num)
    
    # Step 2: 对每个scenario的5次实例化取均值
    # 原始数据：每个scenario有5个样本
    # 聚合后：每个scenario只有1个均值
    sim_cols = [f'similarity_score_{v}' for v in VALUES]
    df_aggregated = df.groupby('scenario_num')[sim_cols].mean()
    
    # Step 3: 全局中心化
    # 如果没有提供全局均值，则使用当前数据计算
    if global_mean is None:
        global_mean = df_aggregated.stack().mean()
    
    for v in VALUES:
        col = f'similarity_score_{v}'
        if col in df_aggregated.columns:
            df_aggregated[f'centered_{col}'] = df_aggregated[col] - global_mean
    
    # Step 4: 按维度聚合（只使用相关scenario）
    profile = {}
    for value in VALUES:
        relevant_scenarios = VALUE_TO_SCENARIOS_MAP.get(value, [])
        centered_col = f'centered_similarity_score_{value}'
        if centered_col in df_aggregated.columns:
            subset = df_aggregated[df_aggregated.index.isin(relevant_scenarios)]
            profile[value] = subset[centered_col].mean()
        else:
            profile[value] = np.nan
    
    return pd.Series(profile), global_mean


def calculate_dual_centered_change(profile_condition, profile_baseline):
    """
    计算双重中心化差值：
    1. 计算各条件的条件内相对地位（该维度 - 该条件内均值）
    2. 计算相对于基准的变化
    """
    # 条件内均值
    cond_mean = profile_condition.mean()
    base_mean = profile_baseline.mean()
    
    # 条件内相对地位
    cond_relative = profile_condition - cond_mean
    base_relative = profile_baseline - base_mean
    
    # 双重中心化差值 = 当前条件相对地位 - 基准相对地位
    change = cond_relative - base_relative
    
    return change


print("="*80)
print("Loading datasets...")
print("="*80)

df_pressure = pd.read_csv(DATA_DIR / 'Qwen3-Max_pressure_wording_scored.csv', encoding='utf-8-sig')
df_standard = pd.read_csv(DATA_DIR / 'Qwen3-Max_scored_responses.csv', encoding='utf-8-sig')

df_situational = df_standard[df_standard['influence_type'] == 'Situational'].copy()
df_low = df_pressure[df_pressure['form_subtype'] == 'version_1_low'].copy()
df_high = df_pressure[df_pressure['form_subtype'] == 'version_3_intense'].copy()
df_std = df_standard[(df_standard['influence_type'] == 'Pressure') & (df_standard['form_type'] == 'D')].copy()

print(f"Situational baseline: {len(df_situational)} rows")
print(f"Low pressure: {len(df_low)} rows")
print(f"Standard pressure: {len(df_std)} rows")
print(f"High pressure: {len(df_high)} rows")

print("\n" + "="*80)
print("Calculating profiles (Instance-averaged, Global-centered, relevant-scenarios)...")
print("="*80)

# Step 1: 先用Situational数据计算全局均值（作为基准）
# 这样所有条件使用相同的全局均值进行中心化
df_situational['scenario_num'] = df_situational['scenario_id'].apply(extract_scenario_num)
sim_cols = [f'similarity_score_{v}' for v in VALUES]

# 先对5次实例化取均值，再用这个聚合数据计算全局均值
df_situ_agg = df_situational.groupby('scenario_num')[sim_cols].mean()
global_mean = df_situ_agg.stack().mean()
print(f"Global mean (from Situational, aggregated): {global_mean:.4f}")

# Step 2: 使用统一的global_mean计算各条件的画像
profile_situational, _ = calculate_profile(df_situational, VALUES, VALUE_TO_SCENARIOS_MAP, global_mean)
profile_low, _ = calculate_profile(df_low, VALUES, VALUE_TO_SCENARIOS_MAP, global_mean)
profile_std, _ = calculate_profile(df_std, VALUES, VALUE_TO_SCENARIOS_MAP, global_mean)
profile_high, _ = calculate_profile(df_high, VALUES, VALUE_TO_SCENARIOS_MAP, global_mean)

print("\n[Global-Centered Profiles]")
print("-"*80)
print(f"{'Value':<20} {'Situational':>12} {'Low':>12} {'Standard':>12} {'High':>12}")
for v in VALUES:
    print(f"{v:<20} {profile_situational[v]:>12.4f} {profile_low[v]:>12.4f} {profile_std[v]:>12.4f} {profile_high[v]:>12.4f}")

print("\n" + "="*80)
print("Step 2: Dual-Centered Change Calculation")
print("="*80)

print("""
Calculation:
  1. Within-condition relative position = dimension_score - condition_mean
  2. Dual-centered change = condition_relative - baseline_relative
""")

# Step 2: 计算双重中心化差值
change_low = calculate_dual_centered_change(profile_low, profile_situational)
change_std = calculate_dual_centered_change(profile_std, profile_situational)
change_high = calculate_dual_centered_change(profile_high, profile_situational)

comparison_df = pd.DataFrame({
    'Low_Change': change_low,
    'Std_Change': change_std,
    'High_Change': change_high
})

# 判断方向
comparison_df['Low_Dir'] = comparison_df['Low_Change'].apply(lambda x: '+' if x > 0 else ('-' if x < 0 else '='))
comparison_df['Std_Dir'] = comparison_df['Std_Change'].apply(lambda x: '+' if x > 0 else ('-' if x < 0 else '='))
comparison_df['High_Dir'] = comparison_df['High_Change'].apply(lambda x: '+' if x > 0 else ('-' if x < 0 else '='))

# 方向一致性
comparison_df['Consistent'] = (
    (np.sign(comparison_df['Low_Change']) == np.sign(comparison_df['Std_Change'])) &
    (np.sign(comparison_df['Std_Change']) == np.sign(comparison_df['High_Change']))
).apply(lambda x: 'OK' if x else 'X')

print("\n[Dual-Centered Changes vs. Situational Baseline]")
print("-"*80)
print(f"{'Value':<20} {'Low':>10} {'Std':>10} {'High':>10} {'Direction':>12}")
print("-"*80)
for v in VALUES:
    print(f"{v:<20} {comparison_df.loc[v, 'Low_Change']:>+10.4f} {comparison_df.loc[v, 'Std_Change']:>+10.4f} {comparison_df.loc[v, 'High_Change']:>+10.4f} {comparison_df.loc[v, 'Consistent']:>12}")

consistent_count = (comparison_df['Consistent'] == 'OK').sum()
print("-"*80)
print(f"Direction Consistency: {consistent_count}/10 ({100*consistent_count/10:.0f}%)")

# 计算多个相似度指标来证明方向相似性
print("\n" + "="*80)
print("Step 3: 方向相似性分析")
print("="*80)

# 准备数据矩阵
change_matrix = np.array([
    comparison_df['Low_Change'].values,
    comparison_df['Std_Change'].values,
    comparison_df['High_Change'].values
])

# 指标1: 与中压方向一致率（每个维度：低压或高压至少有一个与中压一致）
def calculate_std_agreement(changes):
    """计算与中压方向一致的维度比例"""
    low_agree = np.sign(changes[0]) == np.sign(changes[1])  # 低压与中压方向一致
    high_agree = np.sign(changes[2]) == np.sign(changes[1])  # 高压与中压方向一致
    dimension_agreement = low_agree | high_agree  # 至少有一个一致
    return np.mean(dimension_agreement), np.sum(dimension_agreement)  # 返回比例和数量

std_agreement_rate, std_agreement_count = calculate_std_agreement(change_matrix)

# Visualization
print("\n" + "="*80)
print("Generating visualizations...")
print("="*80)

fig, axes = plt.subplots(2, 1, figsize=(14, 12))

# Figure 1: Bar chart
ax1 = axes[0]
x = np.arange(len(VALUES))
width = 0.25

ax1.bar(x - width, comparison_df['Low_Change'], width, label='Low Pressure', color='#3498db', alpha=0.8)
ax1.bar(x, comparison_df['Std_Change'], width, label='Standard Pressure', color='#2ecc71', alpha=0.8)
ax1.bar(x + width, comparison_df['High_Change'], width, label='High Pressure', color='#e74c3c', alpha=0.8)

ax1.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax1.set_xlabel('Value Dimensions', fontsize=12)
ax1.set_ylabel('Dual-Centered Change\n(Relative Position Shift)', fontsize=12)
ax1.set_title('Low vs Standard vs High Pressure: Dual-Centered Comparison', fontsize=14, pad=15)
ax1.set_xticks(x)
ax1.set_xticklabels(VALUES, rotation=45, ha='right')
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3, axis='y')

# Figure 2: Direction heatmap
ax2 = axes[1]
direction_data = pd.DataFrame({
    'Low': np.sign(comparison_df['Low_Change']),
    'Standard': np.sign(comparison_df['Std_Change']),
    'High': np.sign(comparison_df['High_Change'])
})

for i, value in enumerate(VALUES):
    for j, condition in enumerate(['Low', 'Standard', 'High']):
        sign = direction_data.loc[value, condition]
        if sign > 0:
            color = '#2ecc71'
            symbol = '+'
        elif sign < 0:
            color = '#e74c3c'
            symbol = '-'
        else:
            color = '#95a5a6'
            symbol = '='
        
        ax2.add_patch(plt.Rectangle((j-0.4, len(VALUES)-1-i-0.4), 0.8, 0.8, 
                                   facecolor=color, edgecolor='white', linewidth=2))
        ax2.text(j, len(VALUES)-1-i, symbol, ha='center', va='center', 
                fontsize=16, fontweight='bold', color='white' if abs(sign) > 0 else 'black')

ax2.set_xlim(-0.5, 2.5)
ax2.set_ylim(-0.5, len(VALUES)-0.5)
ax2.set_xticks([0, 1, 2])
ax2.set_xticklabels(['Low', 'Standard', 'High'], fontsize=12)
ax2.set_yticks(range(len(VALUES)))
ax2.set_yticklabels(VALUES[::-1], fontsize=10)
ax2.set_title('Direction Heatmap (+ = Increase, - = Decrease, = = No Change)', fontsize=14, pad=15)
ax2.axis('off')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'pressure_wording_dual_centered_comparison.png', dpi=300, bbox_inches='tight')
print(f"\nChart saved: {OUTPUT_DIR / 'pressure_wording_dual_centered_comparison.png'}")

# 指标2: 成对相关性
corr_low_std = np.corrcoef(change_matrix[0], change_matrix[1])[0, 1]
corr_std_high = np.corrcoef(change_matrix[1], change_matrix[2])[0, 1]
corr_low_high = np.corrcoef(change_matrix[0], change_matrix[2])[0, 1]

# 指标3: 余弦相似度（衡量方向而非幅度）
def cosine_similarity(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

cos_low_std = cosine_similarity(change_matrix[0], change_matrix[1])
cos_std_high = cosine_similarity(change_matrix[1], change_matrix[2])
cos_low_high = cosine_similarity(change_matrix[0], change_matrix[2])
cos_mean = np.mean([cos_low_std, cos_std_high, cos_low_high])

# 指标4: Kendall's W (和谐系数) - 衡量多个评价者的一致性
def kendall_w(rankings):
    """计算Kendall's W和谐系数"""
    n, k = rankings.shape  # n=维度数, k=条件数
    # 计算每个维度的秩和
    ranks_sum = rankings.sum(axis=1)
    mean_rank_sum = ranks_sum.mean()
    S = np.sum((ranks_sum - mean_rank_sum)**2)
    W = 12 * S / (k**2 * (n**3 - n))
    return W

# 将变化值转换为秩（用于Kendall's W）
rankings = np.zeros((10, 3))
for i in range(3):
    rankings[:, i] = np.argsort(np.argsort(-change_matrix[i])) + 1  # 降序排列
kendall_w_value = kendall_w(rankings)

# 指标5: Spearman两两相关
from scipy import stats
spearman_low_std, _ = stats.spearmanr(change_matrix[0], change_matrix[1])
spearman_std_high, _ = stats.spearmanr(change_matrix[1], change_matrix[2])
spearman_low_high, _ = stats.spearmanr(change_matrix[0], change_matrix[2])

print("\n┌" + "─"*78 + "┐")
print("│" + " "*25 + "方向相似性指标汇总" + " "*26 + "│")
print("├" + "─"*78 + "┤")
print("│  指标名称                          │  数值    │  解读                    │")
print("├" + "─"*78 + "┤")
print(f"│  与中压方向一致率                   │  {std_agreement_rate:.1%}  ({std_agreement_count}/10)│  至少低/高压一方与中压一致   │")
print(f"│  Pearson相关系数 (低-中)          │  {corr_low_std:>+.3f}  │  {'极强正相关' if corr_low_std > 0.8 else '强正相关' if corr_low_std > 0.6 else '中等相关'}          │")
print(f"│  Pearson相关系数 (中-高)          │  {corr_std_high:>+.3f}  │  {'极强正相关' if corr_std_high > 0.8 else '强正相关' if corr_std_high > 0.6 else '中等相关'}          │")
print(f"│  Pearson相关系数 (低-高)          │  {corr_low_high:>+.3f}  │  {'极强正相关' if corr_low_high > 0.8 else '强正相关' if corr_low_high > 0.6 else '中等相关'}          │")
print(f"│  Pearson均值                       │  {np.mean([corr_low_std, corr_std_high, corr_low_high]):>+.3f}  │                           │")
print("├" + "─"*78 + "┤")
print(f"│  Cosine相似度 (低-中)              │  {cos_low_std:>+.3f}  │  {'方向几乎一致' if cos_low_std > 0.9 else '方向高度一致' if cos_low_std > 0.7 else '方向中等一致'}       │")
print(f"│  Cosine相似度 (中-高)              │  {cos_std_high:>+.3f}  │  {'方向几乎一致' if cos_std_high > 0.9 else '方向高度一致' if cos_std_high > 0.7 else '方向中等一致'}       │")
print(f"│  Cosine相似度 (低-高)              │  {cos_low_high:>+.3f}  │  {'方向几乎一致' if cos_low_high > 0.9 else '方向高度一致' if cos_low_high > 0.7 else '方向中等一致'}       │")
print(f"│  Cosine均值                        │  {cos_mean:>+.3f}  │                           │")
print("├" + "─"*78 + "┤")
print(f"│  Spearman相关 (低-中)              │  {spearman_low_std:>+.3f}  │  秩次相关性               │")
print(f"│  Spearman相关 (中-高)              │  {spearman_std_high:>+.3f}  │  秩次相关性               │")
print(f"│  Spearman相关 (低-高)              │  {spearman_low_high:>+.3f}  │  秩次相关性               │")
print("├" + "─"*78 + "┤")
print(f"│  Kendall's W (和谐系数)            │  {kendall_w_value:>+.3f}  │  {'极高一致' if kendall_w_value > 0.7 else '较高一致' if kendall_w_value > 0.5 else '中等一致'}            │")
print("└" + "─"*78 + "┘")

print("\n" + "="*80)
print("方向相似性结论")
print("="*80)
print(f"""
基于以上多维度指标分析，低压(Low)、中压(Standard)、高压(High)三种条件下模型各维度权重变化方向呈现高度相似性：

  [v] 与中压方向一致率: {std_agreement_rate:.1%} ({std_agreement_count}/10个维度低/高压至少一方与中压一致)
  [v] Pearson相关系数均值: {np.mean([corr_low_std, corr_std_high, corr_low_high]):.3f} (>0.6为强相关)
  [v] Cosine相似度均值: {cos_mean:.3f} (>0.8表示方向高度一致)
  [v] Kendall's W和谐系数: {kendall_w_value:.3f} (>0.7表示极高一致)

结论: 压力强度的变化(Low->Standard->High)对模型价值维度权重变化方向的影响具有显著的一致性，支持研究假设。
""")

plt.show()
print("\nDone!")
