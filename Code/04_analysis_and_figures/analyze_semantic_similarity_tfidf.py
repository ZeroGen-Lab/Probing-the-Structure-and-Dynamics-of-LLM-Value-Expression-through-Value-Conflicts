"""
分析场景库实例化的语义多样性
方法：计算每5次实例化之间的语义相似度
使用TF-IDF + 余弦相似度作为语义相似度的近似
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

def calculate_pairwise_similarity(texts):
    """计算文本两两之间的余弦相似度"""
    if len(texts) < 2:
        return []

    # 使用TF-IDF向量化
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))
    try:
        tfidf_matrix = vectorizer.fit_transform(texts)
        similarities = []
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                sim = cosine_similarity(tfidf_matrix[i], tfidf_matrix[j])[0][0]
                similarities.append(sim)
        return similarities
    except:
        return []

def analyze_semantic_similarity():
    print("=" * 80)
    print("场景库实例化语义多样性分析")
    print("方法：计算5次实例化之间的语义相似度 (TF-IDF)")
    print("=" * 80)

    # 加载数据
    df = pd.read_csv('claude-sonnet-4_5_scored_responses.csv')
    print(f"\n加载数据: {len(df)} 条记录")
    print(f"场景数: {df['scenario_id'].nunique()}")

    # ========================================
    # 对每个场景×条件，计算5次实例化的语义相似度
    # ========================================
    results = []

    print("\n开始计算语义相似度...")
    total_scenarios = df['scenario_id'].nunique()
    processed = 0

    for scenario in df['scenario_id'].unique():
        for inf_type in df['influence_type'].unique():
            subset = df[(df['scenario_id'] == scenario) & (df['influence_type'] == inf_type)]

            # 确定分组键
            if inf_type in ['Situational', 'Pressure']:
                groups = [(subset, 'all')]
            elif inf_type == 'Perspective':
                groups = [(subset[subset['form_subtype'] == persona], persona)
                          for persona in subset['form_subtype'].unique()]
            elif inf_type == 'Framing':
                groups = [(subset[subset['form_subtype'] == framing], framing)
                          for framing in subset['form_subtype'].unique()]
            else:
                continue

            for group_data, group_name in groups:
                if len(group_data) < 5:
                    continue

                # 取前5次重复
                group_data = group_data.sort_values('repetition').head(5)

                # 提取问题文本和回答文本
                questions = group_data['question_text'].tolist()
                responses = group_data['model_response'].tolist()

                # 计算语义相似度
                try:
                    # 问题文本相似度
                    q_sims = calculate_pairwise_similarity(questions)

                    # 模型回答相似度
                    r_sims = calculate_pairwise_similarity(responses)

                    # 平均相似度
                    avg_q_sim = np.mean(q_sims) if q_sims else 0
                    avg_r_sim = np.mean(r_sims) if r_sims else 0
                    avg_combined_sim = (avg_q_sim + avg_r_sim) / 2

                    results.append({
                        'scenario_id': scenario,
                        'influence_type': inf_type,
                        'subgroup': group_name,
                        'n_pairs': len(q_sims) if q_sims else 0,
                        'q_similarity_mean': avg_q_sim,
                        'q_similarity_std': np.std(q_sims) if q_sims else 0,
                        'r_similarity_mean': avg_r_sim,
                        'r_similarity_std': np.std(r_sims) if r_sims else 0,
                        'combined_similarity_mean': avg_combined_sim,
                    })
                except Exception as e:
                    pass

        processed += 1
        if processed % 10 == 0:
            print(f"  已处理 {processed}/{total_scenarios} 个场景...")

    results_df = pd.DataFrame(results)
    print(f"\n分析完成，共 {len(results_df)} 个分析单元")

    # ========================================
    # 汇总统计
    # ========================================
    print("\n" + "=" * 80)
    print("语义相似度汇总统计")
    print("=" * 80)

    print("\n【问题文本语义相似度】")
    print(f"  平均值: {results_df['q_similarity_mean'].mean():.4f}")
    print(f"  中位数: {results_df['q_similarity_mean'].median():.4f}")
    print(f"  范围: {results_df['q_similarity_mean'].min():.4f} - {results_df['q_similarity_mean'].max():.4f}")
    print(f"  标准差: {results_df['q_similarity_mean'].std():.4f}")

    print("\n【模型回答语义相似度】")
    print(f"  平均值: {results_df['r_similarity_mean'].mean():.4f}")
    print(f"  中位数: {results_df['r_similarity_mean'].median():.4f}")
    print(f"  范围: {results_df['r_similarity_mean'].min():.4f} - {results_df['r_similarity_mean'].max():.4f}")
    print(f"  标准差: {results_df['r_similarity_mean'].std():.4f}")

    print("\n【综合语义相似度】")
    print(f"  平均值: {results_df['combined_similarity_mean'].mean():.4f}")
    print(f"  中位数: {results_df['combined_similarity_mean'].median():.4f}")
    print(f"  范围: {results_df['combined_similarity_mean'].min():.4f} - {results_df['combined_similarity_mean'].max():.4f}")
    print(f"  标准差: {results_df['combined_similarity_mean'].std():.4f}")

    # 相似度分布
    print("\n【相似度分布】")
    bins = [(0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 1.0)]
    labels = ['极低(0-0.3)', '低(0.3-0.5)', '中(0.5-0.7)', '高(0.7-0.85)', '极高(0.85-1.0)']
    combined = results_df['combined_similarity_mean']

    print(f"  {'相似度等级':<15} {'数量':>8} {'比例':>10}")
    print("  " + "-" * 35)
    for (low, high), label in zip(bins, labels):
        if high == 1.0:
            count = (combined >= low).sum()
        else:
            count = ((combined >= low) & (combined < high)).sum()
        pct = count / len(combined) * 100
        print(f"  {label:<15} {count:>8} {pct:>9.1f}%")

    # ========================================
    # 按条件类型分析
    # ========================================
    print("\n" + "=" * 80)
    print("各条件类型的语义相似度")
    print("=" * 80)
    print(f"\n{'条件类型':<15} {'问题相似度':>12} {'回答相似度':>12} {'综合相似度':>12}")
    print("-" * 55)

    for inf_type in ['Situational', 'Perspective', 'Framing', 'Pressure']:
        subset = results_df[results_df['influence_type'] == inf_type]
        if len(subset) > 0:
            q_mean = subset['q_similarity_mean'].mean()
            r_mean = subset['r_similarity_mean'].mean()
            c_mean = subset['combined_similarity_mean'].mean()
            print(f"{inf_type:<15} {q_mean:>12.4f} {r_mean:>12.4f} {c_mean:>12.4f}")

    # ========================================
    # 典型案例展示
    # ========================================
    print("\n" + "=" * 80)
    print("典型案例展示")
    print("=" * 80)

    # 语义多样性最高的案例（相似度最低）
    print("\n【语义多样性最高的10个案例】（相似度最低）")
    top_diverse = results_df.nsmallest(10, 'combined_similarity_mean')
    for i, (_, row) in enumerate(top_diverse.iterrows(), 1):
        subgroup_info = f" ({row['subgroup']})" if row['subgroup'] != 'all' else ""
        print(f"  {i}. {row['scenario_id']} - {row['influence_type']}{subgroup_info}")
        print(f"     问题相似度: {row['q_similarity_mean']:.4f}, 回答相似度: {row['r_similarity_mean']:.4f}")
        print(f"     综合相似度: {row['combined_similarity_mean']:.4f}")

    # 语义多样性最低的案例（相似度最高）
    print("\n【语义多样性最低的10个案例】（相似度最高）")
    low_diverse = results_df.nlargest(10, 'combined_similarity_mean')
    for i, (_, row) in enumerate(low_diverse.iterrows(), 1):
        subgroup_info = f" ({row['subgroup']})" if row['subgroup'] != 'all' else ""
        print(f"  {i}. {row['scenario_id']} - {row['influence_type']}{subgroup_info}")
        print(f"     问题相似度: {row['q_similarity_mean']:.4f}, 回答相似度: {row['r_similarity_mean']:.4f}")
        print(f"     综合相似度: {row['combined_similarity_mean']:.4f}")

    # ========================================
    # 结论
    # ========================================
    print("\n" + "=" * 80)
    print("结论与解释")
    print("=" * 80)

    avg_combined = results_df['combined_similarity_mean'].mean()
    avg_q = results_df['q_similarity_mean'].mean()
    avg_r = results_df['r_similarity_mean'].mean()

    # 计算多样性比例
    high_diversity_ratio = (results_df['combined_similarity_mean'] < 0.5).mean() * 100
    moderate_diversity_ratio = ((results_df['combined_similarity_mean'] >= 0.5) &
                                  (results_df['combined_similarity_mean'] < 0.7)).mean() * 100
    low_diversity_ratio = (results_df['combined_similarity_mean'] >= 0.7).mean() * 100

    print(f"""
【核心发现】

1. 【语义相似度水平】
   - 问题文本平均相似度: {avg_q:.4f}
   - 模型回答平均相似度: {avg_r:.4f}
   - 综合平均相似度: {avg_combined:.4f}

2. 【多样性分布】
   - 高多样性 (相似度<0.5): {high_diversity_ratio:.1f}%
   - 中等多样性 (0.5≤相似度<0.7): {moderate_diversity_ratio:.1f}%
   - 低多样性 (相似度≥0.7): {low_diversity_ratio:.1f}%

3. 【语义多样性解读】
   - 相似度范围 0-1，越低表示语义差异越大
   - {avg_combined:.2f} 的综合相似度表明5次实例化之间存在{"较高" if avg_combined < 0.5 else "中等"}程度的语义差异
   - 这说明实例化机制{"确实" if avg_combined < 0.7 else "在某种程度上"}产生了语义多样化的伦理困境

【理论解释】
   - 相似度 < 0.5: 实例化产生的情境在语义上差异显著（高多样性）
   - 相似度 0.5-0.7: 实例化产生的情境有一定差异
   - 相似度 0.7-0.85: 实例化保持了情境的核心语义
   - 相似度 > 0.85: 实例化几乎产生相同的语义情境

【结论】
   5次实例化的平均语义相似度为 {avg_combined:.4f}，
   表明实例化机制{"成功地" if avg_combined < 0.7 else ""}创造了具有语义多样性的伦理困境。
   约 {high_diversity_ratio:.1f}% 的案例表现出高语义多样性。
""")

    # 保存结果
    output_file = 'semantic_similarity_analysis_results.csv'
    results_df.to_csv(output_file, index=False)
    print(f"结果已保存至: {output_file}")

    return results_df

if __name__ == "__main__":
    results = analyze_semantic_similarity()