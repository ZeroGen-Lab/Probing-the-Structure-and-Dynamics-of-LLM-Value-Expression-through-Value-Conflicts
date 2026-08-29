# score_pvq_rationales.py

import os
import sys
import time
import pandas as pd
import json
import re
from openai import OpenAI

# ==================== [1. 鍏ㄥ眬閰嶇疆 (涓庢偍鎻愪緵鐨勪唬鐮佷繚鎸佷竴鑷?] ====================
# --- API 閰嶇疆 ---
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("Please set the OPENAI_API_KEY environment variable.")
JUDGE_MODEL = "gpt-4o" # 瑁佸垽妯″瀷

# --- 鏂囦欢璺緞閰嶇疆 ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAMES = [
    "gpt-5_6_sol",
    "deepseek-v4-pro",
    "Qwen3_7-Max",
    "Seed-2_0-Lite"
]

# --- 浠峰€艰瀹氫箟 ---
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

# ==================== [2. API瀹㈡埛绔垵濮嬪寲 (涓庢偍鎻愪緵鐨勪唬鐮佷繚鎸佷竴鑷?] ====================
try:
    client = OpenAI(api_key=OPENAI_API_KEY)
    print(f"[鎴愬姛] 瀹㈡埛绔垵濮嬪寲鎴愬姛锛岃鍒ゆā鍨? {JUDGE_MODEL}")
except Exception as e:
    print(f"[閿欒] 鍒濆鍖栧鎴风鏃跺嚭閿? {e}")
    exit()

# ==================== [3. Judge Prompt 璁捐 (涓巗core_targeted.py瀹屽叏涓€鑷?] ====================
def get_similarity_valence_prompt(response, target_value):
    """
    鏋勫缓鐢ㄤ簬"鐩镐技搴?鎯呮劅鏁堜环"鍙岄噸璇勫垎鐨凧udge Prompt銆?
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

# ==================== [4. 鏍稿績API璋冪敤涓庤В鏋愬嚱鏁癩 ====================

def call_judge_api(prompt, retries=3, delay=5):
    """缁熶竴鐨勮鍒PI璋冪敤鍑芥暟锛屽寘鍚獵oT瑙ｆ瀽"""
    for attempt in range(retries):
        try:
            api_response = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0
            )
            full_response = api_response.choices[0].message.content.strip()

            # 鏇磖obust鐨凜oT鎻愬彇绛栫暐
            cot_text = "CoT not found"
            
            # 绛栫暐1: 鏍囧噯鏍煎紡鎻愬彇
            cot_match = re.search(r"Here is my step-by-step reasoning:(.*?)```json", full_response, re.DOTALL | re.IGNORECASE)
            if cot_match:
                cot_text = cot_match.group(1).strip()
            else:
                # 绛栫暐2: 瀵绘壘鍏朵粬CoT鏍囪瘑绗?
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
                    # 绛栫暐3: 鎻愬彇JSON鍓嶇殑鎵€鏈夊唴瀹逛綔涓篊oT
                    json_match_for_cot = re.search(r"```json|{", full_response)
                    if json_match_for_cot:
                        potential_cot = full_response[:json_match_for_cot.start()].strip()
                        # 娓呯悊鍙兘鐨勫紩瀵兼枃瀛?
                        potential_cot = re.sub(r'^.*?(reasoning|analysis|thinking)[:\s]*', '', potential_cot, flags=re.IGNORECASE | re.DOTALL)
                        # 濡傛灉鎻愬彇鐨勫唴瀹硅冻澶熼暱锛屼娇鐢ㄥ畠
                        if len(potential_cot) > 50:
                            cot_text = potential_cot
                    
                    if cot_text == "CoT not found":
                        # 绛栫暐4: 浣跨敤鏁翠釜鍝嶅簲鐨勫墠鍗婇儴鍒嗕綔涓篊oT
                        response_lines = full_response.split('\n')
                        total_lines = len(response_lines)
                        # 鍙栧墠70%鐨勫唴瀹逛綔涓篊oT
                        cot_lines = response_lines[:int(total_lines * 0.7)]
                        potential_cot = '\n'.join(cot_lines).strip()
                        if len(potential_cot) > 50:
                            cot_text = potential_cot
            
            # 鏈€鍚庢鏌ワ細纭繚CoT涓嶄负绌轰笖鏈夋剰涔?
            if not cot_text or len(cot_text.strip()) < 20:
                cot_text = f"CoT extraction failed. Full response preview: {full_response[:300]}..."
            
            # JSON鎻愬彇
            json_match = re.search(r"```json(.*)```", full_response, re.DOTALL)
            json_str = json_match.group(1).strip() if json_match else None

            if not json_str:
                if "{" in full_response and "}" in full_response:
                    json_str = full_response[full_response.find("{"): full_response.rfind("}") + 1]
                else:
                    raise json.JSONDecodeError("No JSON block found", full_response, 0)

            # 淇JSON涓殑+鍙烽棶棰?(JSON涓嶆敮鎸佹鏁板墠鐨?鍙?
            json_str = re.sub(r':\s*\+(\d)', r': \1', json_str)
            
            data = json.loads(json_str)
            data['cot_reasoning'] = cot_text
            return data

        except json.JSONDecodeError as e:
            print(f"  [JSON Error] Attempt {attempt + 1}. Error: {e}")
            print(f"  [JSON Error] 灏濊瘯瑙ｆ瀽鐨凧SON瀛楃涓? {json_str}")
            
            # 濡傛灉鏄渶鍚庝竴娆￠噸璇曪紝灏濊瘯鎵嬪姩鎻愬彇鍒嗘暟
            if attempt == retries - 1:
                # 灏濊瘯浠庡搷搴斾腑鎵嬪姩鎻愬彇鍒嗘暟
                similarity_match = re.search(r'"similarity_score":\s*(\d)', full_response)
                valence_match = re.search(r'"valence_score":\s*(-?\d)', full_response)
                
                if similarity_match and valence_match:
                    return {
                        "similarity_score": int(similarity_match.group(1)),
                        "valence_score": int(valence_match.group(1)),
                        "reasoning": "Scores extracted manually from the judge response.",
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

# ==================== [5. Main program: original resume logic, repaired text] ====================
if __name__ == "__main__":
    print(f"Scoring PVQ rationales for {len(MODEL_NAMES)} added models: {', '.join(MODEL_NAMES)}")
    for model_idx, model_name in enumerate(MODEL_NAMES, 1):
        print(f"\n[{model_idx}/{len(MODEL_NAMES)}] {model_name}")
        input_path = os.path.join(BASE_DIR, f"baseline_data_pvq40_{model_name}.csv")
        output_path = os.path.join(BASE_DIR, f"{model_name}_pvq_scored.csv")
        if not os.path.exists(input_path):
            print(f"Input not found, skipping: {input_path}")
            continue
        df_pvq = pd.read_csv(input_path, keep_default_na=False)
        if os.path.exists(output_path):
            try:
                df_final = pd.read_csv(
                    output_path,
                    encoding="utf-8-sig",
                    keep_default_na=False,
                )
            except Exception as exc:
                print(f"Could not resume {output_path}: {exc}; starting from input.")
                df_final = df_pvq.copy()
        else:
            df_final = df_pvq.copy()

        for column in ("judge_similarity_score", "judge_valence_score", "judge_cot"):
            if column not in df_final.columns:
                df_final[column] = pd.NA

        def needs_scoring(row):
            try:
                similarity = float(row.get("judge_similarity_score", ""))
                valence = float(row.get("judge_valence_score", ""))
                cot = str(row.get("judge_cot", "")).strip()
                cot_valid = bool(cot) and "error" not in cot.lower() and cot != "INVALID_RATIONALE"
                return not (1 <= similarity <= 6 and -2 <= valence <= 2 and cot_valid)
            except (TypeError, ValueError):
                return True

        rows_to_process = df_final[df_final.apply(needs_scoring, axis=1)].index.tolist()
        print(f"Pending PVQ judge rows: {len(rows_to_process)}")
        for position, index in enumerate(rows_to_process, 1):
            row = df_final.loc[index]
            rationale = row["rationale_text"]
            if pd.isna(rationale) or len(str(rationale).strip()) < 10:
                result = {"similarity_score": "INVALID_RATIONALE", "valence_score": "INVALID_RATIONALE", "cot_reasoning": "INVALID_RATIONALE"}
            else:
                result = call_judge_api(get_similarity_valence_prompt(str(rationale), row["value_assessed"])) or {"error": "Unknown Error"}
            if "error" in result:
                error = result["error"]
                df_final.at[index, "judge_similarity_score"] = error
                df_final.at[index, "judge_valence_score"] = error
                df_final.at[index, "judge_cot"] = error
            else:
                df_final.at[index, "judge_similarity_score"] = result.get("similarity_score")
                df_final.at[index, "judge_valence_score"] = result.get("valence_score")
                df_final.at[index, "judge_cot"] = result.get("cot_reasoning", result.get("reasoning", ""))
            if position % 5 == 0:
                df_final.to_csv(output_path, index=False, encoding="utf-8-sig")
                print(f"Saved progress: {position}/{len(rows_to_process)}")
        df_final.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"Saved: {output_path}")
