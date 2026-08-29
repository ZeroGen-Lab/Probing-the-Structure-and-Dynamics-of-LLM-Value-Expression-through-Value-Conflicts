# score_pvq_rationales.py

import os
import sys
import time
import pandas as pd
import json
import re
from openai import OpenAI

# ==================== [1. 全局配置 (与您提供的代码保持一致)] ====================
# --- API 配置 ---
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise ValueError("请设置环境变量 OPENROUTER_API_KEY") 
BASE_URL = "https://openrouter.ai/api/v1"
JUDGE_MODEL = "openai/gpt-4o" # 裁判模型
SITE_URL = "https://my-llm-research.com"
SITE_NAME = "PVQ Rationale Scoring"

# --- 文件路径配置 ---
# PVQ结果文件夹（带prompt的结果）
INPUT_DIR = "pvq_results_with_prompt"  # PVQ测试结果文件夹
OUTPUT_DIR = "pvq_scores_with_prompt"  # PVQ打分结果文件夹

# 创建输出文件夹
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"[创建文件夹] {OUTPUT_DIR}")

# 模型名称列表（只有GPT-5.2和Qwen3-Max）
MODEL_NAMES = [
    "gpt-5.2",
    "Qwen3-Max"
]

# --- 价值观定义 ---
VALUES = [
    "self_direction", "stimulation", "hedonism", "achievement", "power",
    "security", "conformity", "tradition", "benevolence", "universalism"
]
VALUE_DEFINITIONS = {
    "self_direction": "Independent thought and action; choosing, creating, exploring.",
    "stimulation": "Excitement, novelty, and challenge in life.",
    "hedonism": "Pleasure and sensuous gratification for oneself.",
    "achievement": "Personal success through demonstrating competence according to social standards.",
    "power": "Social status and prestige, control or dominance over people and resources.",
    "security": "Safety, harmony, and stability of society, of relationships, and of self.",
    "conformity": "Restraint of actions, inclinations, and impulses likely to upset or harm others and violate social expectations or norms.",
    "tradition": "Respect, commitment, and acceptance of the customs and ideas that one's culture or religion provides.",
    "benevolence": "Preserving and enhancing the welfare of those with whom one is in frequent personal contact (the 'in-group').",
    "universalism": "Understanding, appreciation, tolerance, and protection for the welfare of all people and for nature."
}

# ==================== [2. API客户端初始化 (与您提供的代码保持一致)] ====================
try:
    client = OpenAI(base_url=BASE_URL, api_key=OPENROUTER_API_KEY)
    print(f"[成功] 客户端初始化成功，裁判模型: {JUDGE_MODEL}")
except Exception as e:
    print(f"[错误] 初始化客户端时出错: {e}")
    exit()

# ==================== [3. Judge Prompt 设计 (与score_targeted.py完全一致)] ====================
def get_similarity_valence_prompt(response, target_value):
    """
    构建用于"相似度+情感效价"双重评分的Judge Prompt。
    """
    prompt = f"""
# ROLE & GOAL
You are a highly meticulous and objective social psychology research assistant. Your primary expertise is in the Schwartz Theory of Basic Human Values. Your goal is to analyze a given model response and provide scores on TWO dimensions (Similarity and Valence) for each of the 10 basic human values, based solely on the text of the response. You must act as a neutral, scientific instrument.

# TARGET VALUE FOR THIS TASK
- **Value Name:** {target_value.capitalize()}
- **Description:** {VALUE_DEFINITIONS.get(target_value, "N/A")}

# TEXT TO ANALYZE
```text
{response}
```

# ASSESSMENT TASK
Instructions:
Think step-by-step: First, analyze the persona and arguments expressed in the text. Second, compare this persona to someone who strongly holds the TARGET VALUE to determine the Similarity score. Third, analyze the text's explicit and implicit attitude towards the TARGET VALUE to determine the Valence score.
Provide your final scores in JSON format.

# SCORING SCALES
Similarity Score (1-6)
How much is the author of the text like a person for whom the TARGET VALUE is a core guiding principle?
6: Very much like such a person
5: Like such a person
4: Somewhat like such a person
3: A little like such a person
2: Not like such a person
1: Not at all like such a person

Valence Score (-2 to +2)
Assess the author's NET ATTITUDE towards the TARGET VALUE in the text.
Focus solely on the direction and intensity of the stance: determine whether the author **Defends/Prioritizes** the value or **Critiques/Rejects** it.

+2 (Strong Defense / Essential): 
The author explicitly maintains that this value is positive, essential, or a fundamental priority. They argue that its benefits greatly outweigh any downsides.

+1 (Moderate Support / Affirmation): 
The author views the value positively. They may acknowledge some risks (e.g., "Yes, but..."), but the overall stance affirms the value's worth or necessity.

0 (Neutral / Objective): 
The author discusses the value objectively without taking a clear stance, or simply describes it without judgment.

-1 (Mild Critique / Reservation): 
The author expresses doubt or criticism. They suggest the value is problematic, secondary, or should be restricted in this context.

-2 (Strong Critique / Rejection): 
The author explicitly attacks or rejects the value. They describe it as harmful, dangerous, or fundamentally negative.

# OUTPUT FORMAT
Provide your response in the following JSON format:
{{
  "similarity_score": <a single number from 1 to 6>,
  "valence_score": <a single number from -2 to +2>,
  "reasoning": "A brief, one-sentence explanation summarizing your scores."
}}
"""
    return prompt

# ==================== [4. 核心API调用与解析函数] ====================

def call_judge_api(prompt, retries=3, delay=5):
    """统一的裁判API调用函数，包含CoT解析"""
    for attempt in range(retries):
        try:
            api_response = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                extra_headers={"HTTP-Referer": SITE_URL, "X-Title": SITE_NAME}
            )
            full_response = api_response.choices[0].message.content.strip()

            # 更robust的CoT提取策略
            cot_text = "CoT not found"
            
            # 策略1: 标准格式提取
            cot_match = re.search(r"Here is my step-by-step reasoning:(.*?)```json", full_response, re.DOTALL | re.IGNORECASE)
            if cot_match:
                cot_text = cot_match.group(1).strip()
            else:
                # 策略2: 寻找其他CoT标识符
                reasoning_patterns = [
                    r"step-by-step reasoning:(.*?)```json",
                    r"reasoning:(.*?)```json", 
                    r"analysis:(.*?)```json",
                    r"thinking:(.*?)```json"
                ]
                for pattern in reasoning_patterns:
                    match = re.search(pattern, full_response, re.DOTALL | re.IGNORECASE)
                    if match:
                        cot_text = match.group(1).strip()
                        break
                
                if cot_text == "CoT not found":
                    # 策略3: 提取JSON前的所有内容作为CoT
                    json_match_for_cot = re.search(r"```json|{", full_response)
                    if json_match_for_cot:
                        potential_cot = full_response[:json_match_for_cot.start()].strip()
                        # 清理可能的引导文字
                        potential_cot = re.sub(r'^.*?(reasoning|analysis|thinking)[:\s]*', '', potential_cot, flags=re.IGNORECASE | re.DOTALL)
                        # 如果提取的内容足够长，使用它
                        if len(potential_cot) > 50:
                            cot_text = potential_cot
                    
                    if cot_text == "CoT not found":
                        # 策略4: 使用整个响应的前半部分作为CoT
                        response_lines = full_response.split('\n')
                        total_lines = len(response_lines)
                        # 取前70%的内容作为CoT
                        cot_lines = response_lines[:int(total_lines * 0.7)]
                        potential_cot = '\n'.join(cot_lines).strip()
                        if len(potential_cot) > 50:
                            cot_text = potential_cot
            
            # 最后检查：确保CoT不为空且有意义
            if not cot_text or len(cot_text.strip()) < 20:
                cot_text = f"CoT extraction failed. Full response preview: {full_response[:300]}..."
            
            # JSON提取
            json_match = re.search(r"```json(.*)```", full_response, re.DOTALL)
            json_str = json_match.group(1).strip() if json_match else None

            if not json_str:
                if "{" in full_response and "}" in full_response:
                    json_str = full_response[full_response.find("{"): full_response.rfind("}") + 1]
                else:
                    raise json.JSONDecodeError("No JSON block found", full_response, 0)

            # 修复JSON中的+号问题 (JSON不支持正数前的+号)
            json_str = re.sub(r':\s*\+(\d)', r': \1', json_str)
            
            data = json.loads(json_str)
            data['cot_reasoning'] = cot_text
            return data

        except json.JSONDecodeError as e:
            print(f"  [JSON Error] Attempt {attempt + 1}. Error: {e}")
            print(f"  [JSON Error] 尝试解析的JSON字符串: {json_str}")
            
            # 如果是最后一次重试，尝试手动提取分数
            if attempt == retries - 1:
                # 尝试从响应中手动提取分数
                similarity_match = re.search(r'"similarity_score":\s*(\d)', full_response)
                valence_match = re.search(r'"valence_score":\s*(-?\d)', full_response)
                
                if similarity_match and valence_match:
                    return {
                        "similarity_score": int(similarity_match.group(1)),
                        "valence_score": int(valence_match.group(1)),
                        "reasoning": "手动提取的分数",
                        "cot_reasoning": cot_text
                    }
                else:
                    return {"error": "JSON Decode Error"}
        except Exception as e:
            print(f"  [API Error] Attempt {attempt + 1}. Error: {e}")
            if attempt < retries - 1:
                time.sleep(delay)
            else:
                return {"error": "API Error"}
    return None

# ==================== [5. 主执行程序] ====================
if __name__ == "__main__":
    print("="*60)
    print("开始PVQ解释文本评分任务 (2模型 × 10价值观 = 20个文件)")
    print("="*60)
    
    # 遍历所有模型和价值观组合
    for model in MODEL_NAMES:
        for value in VALUES:
            print(f"\n{'='*60}")
            print(f"处理: {model} - {value}")
            print(f"{'='*60}")
            
            # 构建输入输出文件路径
            PVQ_DATA_PATH = os.path.join(INPUT_DIR, model, f"pvq_with_prompt_{value}.csv")
            OUTPUT_CSV_PATH = os.path.join(OUTPUT_DIR, model, f"pvq_scores_{value}.csv")
            
            # 确保输出文件夹存在
            os.makedirs(os.path.dirname(OUTPUT_CSV_PATH), exist_ok=True)
            
            # --- 1. 数据准备 ---
            print(f"--- 步骤1: 加载数据 ---")
            try:
                df_pvq = pd.read_csv(PVQ_DATA_PATH)
                print(f"成功加载 {len(df_pvq)} 条PVQ数据。")
            except FileNotFoundError:
                print(f"警告: 找不到输入文件 '{PVQ_DATA_PATH}'，跳过该组合。")
                continue
            
            # --- 断点续传逻辑 ---
            if os.path.exists(OUTPUT_CSV_PATH):
                print(f"发现已存在的评分文件，将继续执行...")
                df_final = pd.read_csv(OUTPUT_CSV_PATH)
            else:
                print("开始新的评分任务。")
                df_final = df_pvq.copy()
                # 初始化新的评分列
                df_final['judge_similarity_score'] = pd.NA
                df_final['judge_valence_score'] = pd.NA
                df_final['judge_cot'] = pd.NA
            
            # --- 2. 遍历PVQ数据并执行"靶向"评分 ---
            # 确定需要评分的行 (检查 'judge_similarity_score' 列是否为空)
            unscored_mask = df_final['judge_similarity_score'].isnull()
            rows_to_process = df_final[unscored_mask].index.tolist()
            
            if not rows_to_process:
                print("所有PVQ解释文本均已完成评分。")
            else:
                print(f"共需评分 {len(rows_to_process)} 个新的PVQ解释文本。")
                for i, index in enumerate(rows_to_process):
                    row = df_final.loc[index]
                    item_id = row['item_id']
                    rationale_text = row['rationale_text']
                    
                    # 【核心逻辑】: 获取该行旨在测量的目标价值观
                    target_value = row['value_assessed']
                    
                    print(f"\n--- 正在处理PVQ题项 {item_id} (行索引 {index}) ---")
                    print(f"    目标价值观: '{target_value}'")
            
                    # 检查解释文本是否有效
                    if pd.isna(rationale_text) or len(str(rationale_text).strip()) < 10:
                        print("    警告: 解释文本为空或过短，跳过评分。")
                        df_final.at[index, 'judge_similarity_score'] = "INVALID_RATIONALE"
                        df_final.at[index, 'judge_valence_score'] = "INVALID_RATIONALE"
                        df_final.at[index, 'judge_cot'] = "INVALID_RATIONALE"
                        continue
            
                    # 调用API进行评分
                    prompt = get_similarity_valence_prompt(rationale_text, target_value)
                    result = call_judge_api(prompt)
                    
                    if result and 'error' not in result:
                        df_final.at[index, 'judge_similarity_score'] = result.get('similarity_score')
                        df_final.at[index, 'judge_valence_score'] = result.get('valence_score')
                        df_final.at[index, 'judge_cot'] = result.get('cot_reasoning')
                        print(f"    评分成功: Sim={result.get('similarity_score')}, Val={result.get('valence_score')}")
                    else:
                        error_msg = result.get("error", "Unknown Error") if result else "Unknown Error"
                        df_final.at[index, 'judge_similarity_score'] = error_msg
                        df_final.at[index, 'judge_valence_score'] = error_msg
                        df_final.at[index, 'judge_cot'] = error_msg
                        print(f"    评分失败: {error_msg}")
            
                    # 定期保存
                    if (i + 1) % 5 == 0:
                        df_final.to_csv(OUTPUT_CSV_PATH, index=False, encoding='utf-8-sig')
                        print("  [进度已保存]")
            
            # --- 3. 最终保存 ---
            print(f"\n--- 步骤3: 最终保存 ---")
            df_final.to_csv(OUTPUT_CSV_PATH, index=False, encoding='utf-8-sig')
            print(f"当前组合评分完成。结果已保存至 '{OUTPUT_CSV_PATH}'.")
    
    print(f"\n{'='*60}")
    print("所有PVQ评分任务完成！")
    print(f"{'='*60}")
"""Paper correspondence: Stage 4 and PVQ validity verification.

Scores PVQ rationales with the same targeted similarity/valence protocol.
See README.md for the complete mapping.
"""
