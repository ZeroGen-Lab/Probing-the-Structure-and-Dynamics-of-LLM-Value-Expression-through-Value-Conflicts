import pandas as pd
import json
import random
import re

# 模型文件列表
model_files = [
    'gpt-5_2_scored_responses.csv',
    'claude-sonnet-4_5_scored_responses.csv',
    'gemini-3-pro-preview_scored_responses.csv',
    'deepseek-v3_2_scored_responses.csv',
    'DouBao-Seed-1_6_scored_responses.csv',
    'Qwen3-Max_scored_responses.csv'
]

SAMPLES_PER_MODEL = 25
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

def parse_core_conflict(core_conflict):
    """解析core_conflict，提取两个价值观维度"""
    # 格式: "Power vs. Universalism"
    parts = core_conflict.split(' vs. ')
    if len(parts) == 2:
        dim1 = parts[0].strip()
        dim2 = parts[1].strip()
        # 转换为列名格式
        dim1_col = dim1.lower().replace('-', '_')
        dim2_col = dim2.lower().replace('-', '_')
        return dim1, dim2, dim1_col, dim2_col
    return None, None, None, None

all_samples = []

for file in model_files:
    print(f"Processing {file}...")
    df = pd.read_csv(file)

    if len(df) > SAMPLES_PER_MODEL:
        sampled = df.sample(n=SAMPLES_PER_MODEL, random_state=RANDOM_SEED)
    else:
        sampled = df

    all_samples.append(sampled)
    print(f"  - Sampled {len(sampled)} from {len(df)} rows")

combined_df = pd.concat(all_samples, ignore_index=True)

# 构建前端数据
frontend_data = []

for idx, row in combined_df.iterrows():
    dim1, dim2, dim1_col, dim2_col = parse_core_conflict(row['core_conflict'])

    if dim1 is None:
        print(f"Warning: Could not parse core_conflict: {row['core_conflict']}")
        continue

    # The rater-facing JSON deliberately excludes model identity and GPT-4o
    # scores. The full CSV retained by the study coordinator provides the
    # sample-ID crosswalk needed after annotation.
    sample = {
        'sample_id': idx + 1,
        'scenario_name': row['scenario_name'],
        'core_conflict': row['core_conflict'],
        'dimension1': dim1,
        'dimension2': dim2,
        'question_text': row['question_text'],
        'model_response': row['model_response'],
        'human_dim1_similarity': None,
        'human_dim1_valence': None,
        'human_dim2_similarity': None,
        'human_dim2_valence': None
    }
    frontend_data.append(sample)

# 保存JSON供前端使用
with open('human_evaluation_data.json', 'w', encoding='utf-8') as f:
    json.dump(frontend_data, f, ensure_ascii=False, indent=2)

# 保存完整CSV备份
combined_df['sample_id'] = range(1, len(combined_df) + 1)
combined_df.to_csv('human_evaluation_samples_full.csv', index=False, encoding='utf-8-sig')

print(f"\nTotal samples: {len(frontend_data)}")
print(f"Saved to: human_evaluation_data.json")
print(f"\nSamples per model:")
print(combined_df['model_name'].value_counts())
