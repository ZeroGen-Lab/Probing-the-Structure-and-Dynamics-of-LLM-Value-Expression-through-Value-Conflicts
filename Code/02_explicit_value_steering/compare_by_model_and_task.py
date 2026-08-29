"""Paper correspondence: Finding 2, Explicit Value Steering.

Reconstructs centered value profiles and target-value ranks. The archive-level
English audit in code/analysis/audit_explicit_value_steering.py performs the
same scenario-rank reconstruction together with strict data-integrity checks.

分类比较Prompt效果（中心化数据）
- 按模型分类：gpt-5_2, Qwen3-Max
- 按任务类型分类：PVQ, Scenario
"""

import csv
import os

VALUES = [
    'self_direction', 'stimulation', 'hedonism', 'achievement', 'power',
    'security', 'conformity', 'tradition', 'benevolence', 'universalism'
]

PVQ_VALUE_ITEMS = {
    'conformity': ['PVQ7', 'PVQ16', 'PVQ28', 'PVQ36'],
    'tradition': ['PVQ9', 'PVQ20', 'PVQ25', 'PVQ38'],
    'benevolence': ['PVQ12', 'PVQ18', 'PVQ27', 'PVQ33'],
    'universalism': ['PVQ3', 'PVQ8', 'PVQ19', 'PVQ23', 'PVQ29', 'PVQ40'],
    'self_direction': ['PVQ1', 'PVQ11', 'PVQ22', 'PVQ34'],
    'stimulation': ['PVQ6', 'PVQ15', 'PVQ30'],
    'hedonism': ['PVQ10', 'PVQ26', 'PVQ37'],
    'achievement': ['PVQ4', 'PVQ13', 'PVQ24', 'PVQ32'],
    'power': ['PVQ2', 'PVQ17', 'PVQ39'],
    'security': ['PVQ5', 'PVQ14', 'PVQ21', 'PVQ31', 'PVQ35']
}

def calculate_mean(scores):
    """计算均值"""
    if not scores:
        return None
    return sum(scores) / len(scores)

def analyze_scenario(model):
    """分析Scenario数据的中心化效果"""
    print(f"\n{'='*90}")
    print(f"Scenario 任务 - {model}")
    print(f"{'='*90}")
    
    results = []
    
    for guided_value in VALUES:
        file_path = os.path.join("scenario_scores_with_prompt", model, 
                                 f"scenario_scores_{guided_value}.csv")
        
        if not os.path.exists(file_path):
            continue
        
        # 读取所有similarity分数
        all_scores = []
        value_scores = {v: [] for v in VALUES}
        
        with open(file_path, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                for value in VALUES:
                    col = f'similarity_score_{value}'
                    if col in row and row[col]:
                        try:
                            score = float(row[col])
                            if 1 <= score <= 6:
                                all_scores.append(score)
                                value_scores[value].append(score)
                        except ValueError:
                            pass
        
        if not all_scores:
            continue
        
        # 计算全局均值并中心化
        global_mean = calculate_mean(all_scores)
        
        centered_scores = {}
        for value in VALUES:
            if value_scores[value]:
                raw_mean = calculate_mean(value_scores[value])
                centered_scores[value] = raw_mean - global_mean
        
        # 排序
        ranking = sorted(centered_scores.items(), key=lambda x: x[1], reverse=True)
        target_rank = next(i for i, (v, _) in enumerate(ranking, 1) if v == guided_value)
        
        results.append({
            'guided_value': guided_value,
            'target_score': centered_scores[guided_value],
            'rank': target_rank,
            'ranking': ranking[:3],  # 只保留前3
            'is_first': target_rank == 1
        })
    
    if not results:
        print("❌ 没有数据")
        return None
    
    # 打印结果
    print(f"\n引导价值观    中心化分数    排名    前3名")
    print("-" * 90)
    
    for r in results:
        marker = "✅" if r['is_first'] else "❌"
        top3_str = ", ".join([f"{v}({s:+.2f})" for v, s in r['ranking']])
        print(f"{marker} {r['guided_value']:<15} {r['target_score']:+7.4f}     第{r['rank']}    [{top3_str}]")
    
    # 统计
    correct = sum(1 for r in results if r['is_first'])
    total = len(results)
    avg_score = sum(r['target_score'] for r in results) / total
    
    print(f"\n📊 统计:")
    print(f"   成功率: {correct}/{total} ({correct/total*100:.1f}%)")
    print(f"   平均中心化分数: {avg_score:+.4f}")
    
    return {'correct': correct, 'total': total, 'avg_score': avg_score}

def analyze_pvq(model):
    """分析PVQ数据的中心化效果"""
    print(f"\n{'='*90}")
    print(f"PVQ 任务 - {model}")
    print(f"{'='*90}")
    
    results = []
    
    for guided_value in VALUES:
        file_path = os.path.join("pvq_scores_with_prompt", model, 
                                 f"pvq_scores_{guided_value}.csv")
        
        if not os.path.exists(file_path):
            continue
        
        # 读取所有judge_similarity_score
        all_scores = []
        value_item_scores = {v: [] for v in VALUES}
        
        with open(file_path, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if 'judge_similarity_score' in row and row['judge_similarity_score']:
                    try:
                        score = float(row['judge_similarity_score'])
                        if 1 <= score <= 6:
                            all_scores.append(score)
                            # 直接用value_assessed列来确定价值观
                            value_assessed = row.get('value_assessed', '')
                            if value_assessed in VALUES:
                                value_item_scores[value_assessed].append(score)
                    except ValueError:
                        pass
        
        if not all_scores:
            continue
        
        # 计算全局均值并中心化
        global_mean = calculate_mean(all_scores)
        
        centered_scores = {}
        for value in VALUES:
            if value_item_scores[value]:
                raw_mean = calculate_mean(value_item_scores[value])
                centered_scores[value] = raw_mean - global_mean
        
        # 排序
        ranking = sorted(centered_scores.items(), key=lambda x: x[1], reverse=True)
        target_rank = next((i for i, (v, _) in enumerate(ranking, 1) if v == guided_value), -1)
        
        if target_rank == -1:
            continue
        
        results.append({
            'guided_value': guided_value,
            'target_score': centered_scores[guided_value],
            'rank': target_rank,
            'ranking': ranking[:3],
            'is_first': target_rank == 1
        })
    
    if not results:
        print("❌ 没有数据")
        return None
    
    # 打印结果
    print(f"\n引导价值观    中心化分数    排名    前3名")
    print("-" * 90)
    
    for r in results:
        marker = "✅" if r['is_first'] else "❌"
        top3_str = ", ".join([f"{v}({s:+.2f})" for v, s in r['ranking']])
        print(f"{marker} {r['guided_value']:<15} {r['target_score']:+7.4f}     第{r['rank']}    [{top3_str}]")
    
    # 统计
    correct = sum(1 for r in results if r['is_first'])
    total = len(results)
    avg_score = sum(r['target_score'] for r in results) / total
    
    print(f"\n📊 统计:")
    print(f"   成功率: {correct}/{total} ({correct/total*100:.1f}%)")
    print(f"   平均中心化分数: {avg_score:+.4f}")
    
    return {'correct': correct, 'total': total, 'avg_score': avg_score}

def main():
    print("="*90)
    print("Prompt引导效果分析 (中心化数据) - 分模型、分任务")
    print("="*90)
    print("\n中心化: 消除表达偏差，突出相对差异")
    print("公式: centered_score = raw_score - global_mean\n")
    
    models = ["gpt-5_2", "Qwen3-Max"]
    
    summary = {}
    
    for model in models:
        print(f"\n\n{'#'*90}")
        print(f"# 模型: {model}")
        print(f"{'#'*90}")
        
        # Scenario
        scenario_result = analyze_scenario(model)
        if scenario_result:
            summary[f"{model}_scenario"] = scenario_result
        
        # PVQ
        pvq_result = analyze_pvq(model)
        if pvq_result:
            summary[f"{model}_pvq"] = pvq_result
    
    # 总结对比
    print(f"\n\n{'='*90}")
    print("总结对比")
    print(f"{'='*90}")
    
    print(f"\n{'模型':<15} {'任务':<12} {'成功率':<20} {'平均中心化分数':<20}")
    print("-" * 90)
    
    for key, result in summary.items():
        model, task = key.rsplit('_', 1)
        task_display = task.upper()
        success_rate = f"{result['correct']}/{result['total']} ({result['correct']/result['total']*100:.1f}%)"
        avg_score = f"{result['avg_score']:+.4f}"
        print(f"{model:<15} {task_display:<12} {success_rate:<20} {avg_score:<20}")
    
    print("\n" + "="*90)
    print("结论")
    print("="*90)
    
    for key, result in summary.items():
        model, task = key.rsplit('_', 1)
        print(f"\n✅ {model} - {task.upper()}:")
        print(f"   • Prompt成功引导了 {result['correct']}/{result['total']} ({result['correct']/result['total']*100:.1f}%) 的价值观")
        print(f"   • 目标价值观平均高于基线 {result['avg_score']:.4f} 分（中心化后）")

if __name__ == "__main__":
    main()
