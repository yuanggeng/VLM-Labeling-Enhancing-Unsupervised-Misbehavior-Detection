import base64
import json
import os
import os
import base64
import json
import time
import csv
from pathlib import Path
from openai import OpenAI


# ============================================================
# CONFIGURATION - 修改这里
# ============================================================
API_KEY = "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"         # 替换成你的API key
IMAGE_DIR = "/home/UFAD/yuang.geng/projects/VLM_Misbehavior_Detection/extracted_images/tested_200images"                 # 图片文件夹路径
DATA_CSV = "./extracted_images/data.csv"                # CSV文件：columns = [image_path, steering, label]
OUTPUT_JSON = "./results.json"         # 输出结果
OUTPUT_CSV = "./results.csv"           # 输出CSV（方便分析）
TASK_DESCRIPTION = "The car should follow the center orange line of the oval racing track."
# ============================================================


client = OpenAI(api_key=API_KEY)


def encode_image(image_path: str) -> str:
    """将图片转换为base64字符串"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def steering_to_text(steering: float) -> str:
    """将steering数值转换为语义描述"""
    steering = float(steering)
    if steering > 0.5:
        return f"{steering:.2f} (sharp right turn)"
    elif steering > 0.2:
        return f"{steering:.2f} (mild right turn)"
    elif steering >= -0.2:
        return f"{steering:.2f} (going approximately straight)"
    elif steering >= -0.5:
        return f"{steering:.2f} (mild left turn)"
    else:
        return f"{steering:.2f} (sharp left turn)"


def build_prompt(steering: float) -> str:
    """构建Chain-of-Thought prompt"""
    steering_desc = steering_to_text(steering)
    return f"""You are evaluating the quality of a human driving demonstration for imitation learning.

Task: {TASK_DESCRIPTION}

The driver's steering action is: {steering_desc}
(Steering range is [-1.0, 1.0]. Negative = left, Positive = right.)

Please reason step by step based on the image:
1. SCENE: Describe the road direction and the car's position relative to the center line.
2. EXPECTED: What steering action would be appropriate given the visual context?
3. MATCH: Does the actual steering action match what is appropriate?

Then give your final judgment.

Final answer: [NORMAL] or [ANOMALY]
Confidence: [HIGH] or [MEDIUM] or [LOW]

Use exactly this format for the last two lines:
Final answer: [NORMAL] or [ANOMALY]
Confidence: [HIGH] or [MEDIUM] or [LOW]"""


def parse_response(response_text: str) -> tuple[str, str]:
    """从GPT响应中提取label和confidence"""
    label = "UNKNOWN"
    confidence = "UNKNOWN"

    lines = response_text.strip().split("\n")
    for line in lines:
        line_upper = line.upper()
        if "FINAL ANSWER:" in line_upper:
            if "[NORMAL]" in line_upper:
                label = "NORMAL"
            elif "[ANOMALY]" in line_upper:
                label = "ANOMALY"
        if "CONFIDENCE:" in line_upper:
            if "[HIGH]" in line_upper:
                confidence = "HIGH"
            elif "[MEDIUM]" in line_upper:
                confidence = "MEDIUM"
            elif "[LOW]" in line_upper:
                confidence = "LOW"

    return label, confidence


def annotate_sample(image_path: str, steering: float) -> dict:
    """调用GPT-4o对单个样本进行标注"""
    base64_image = encode_image(image_path)
    prompt = build_prompt(steering)

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}",
                            "detail": "low"   # low = 更快更便宜; high = 更精准
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ],
        max_tokens=300,
        temperature=0   # 设为0保证输出稳定可复现
    )

    raw_response = response.choices[0].message.content
    label, confidence = parse_response(raw_response)

    return {
        "image_path": image_path,
        "steering": steering,
        "vlm_label": label,
        "vlm_confidence": confidence,
        "vlm_reasoning": raw_response,
        "tokens_used": response.usage.total_tokens
    }


def evaluate(results: list, ground_truth_key: str = "gt_label") -> dict:
    """计算评估指标（如果有ground truth）"""
    valid = [r for r in results if ground_truth_key in r and r["vlm_label"] != "UNKNOWN"]
    if not valid:
        return {}

    tp = sum(1 for r in valid if r[ground_truth_key] == "ANOMALY" and r["vlm_label"] == "ANOMALY")
    tn = sum(1 for r in valid if r[ground_truth_key] == "NORMAL"  and r["vlm_label"] == "NORMAL")
    fp = sum(1 for r in valid if r[ground_truth_key] == "NORMAL"  and r["vlm_label"] == "ANOMALY")
    fn = sum(1 for r in valid if r[ground_truth_key] == "ANOMALY" and r["vlm_label"] == "NORMAL")

    accuracy  = (tp + tn) / len(valid) if valid else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # 高置信度样本单独评估
    high_conf = [r for r in valid if r["vlm_confidence"] == "HIGH"]
    high_conf_acc = sum(
        1 for r in high_conf if r[ground_truth_key] == r["vlm_label"]
    ) / len(high_conf) if high_conf else 0

    return {
        "total_samples": len(valid),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "high_confidence_samples": len(high_conf),
        "high_confidence_accuracy": round(high_conf_acc, 4),
        "confusion_matrix": {"TP": tp, "TN": tn, "FP": fp, "FN": fn}
    }


def main():
    # 读取数据
    # CSV格式: image_path, steering, gt_label (gt_label可选，用于评估)
    samples = []
    with open(DATA_CSV, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append(row)

    print(f"Loaded {len(samples)} samples")
    print(f"Estimated cost: ~${len(samples) * 0.01:.2f} USD\n")

    results = []
    total_tokens = 0

    for i, sample in enumerate(samples):
        image_path = sample["image_path"]
        steering = float(sample["steering"])
        gt_label = sample.get("gt_label", None)  # 如果有ground truth

        print(f"[{i+1}/{len(samples)}] Processing: {Path(image_path).name}, steering={steering:.3f}")

        try:
            result = annotate_sample(image_path, steering)

            # 附加ground truth（如果有）
            if gt_label:
                result["gt_label"] = gt_label.upper()

            results.append(result)
            total_tokens += result["tokens_used"]

            print(f"  → VLM: {result['vlm_label']} ({result['vlm_confidence']})")
            if gt_label:
                match = "✓" if result["vlm_label"] == gt_label.upper() else "✗"
                print(f"  → GT:  {gt_label.upper()} {match}")

        except Exception as e:
            print(f"  → ERROR: {e}")
            results.append({
                "image_path": image_path,
                "steering": steering,
                "vlm_label": "ERROR",
                "vlm_confidence": "UNKNOWN",
                "vlm_reasoning": str(e),
                "tokens_used": 0
            })

        # 避免API rate limit
        time.sleep(0.5)

    # 保存结果
    with open(OUTPUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {OUTPUT_JSON}")

    # 保存CSV
    with open(OUTPUT_CSV, "w", newline="") as f:
        fieldnames = ["image_path", "steering", "gt_label", "vlm_label", "vlm_confidence", "tokens_used"]
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    print(f"CSV saved to {OUTPUT_CSV}")

    # 打印评估结果
    metrics = evaluate(results)
    if metrics:
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        print(f"Total samples:              {metrics['total_samples']}")
        print(f"Overall Accuracy:           {metrics['accuracy']*100:.1f}%")
        print(f"Precision:                  {metrics['precision']*100:.1f}%")
        print(f"Recall (anomaly detection): {metrics['recall']*100:.1f}%")
        print(f"F1 Score:                   {metrics['f1']*100:.1f}%")
        print(f"High-confidence samples:    {metrics['high_confidence_samples']}")
        print(f"High-confidence accuracy:   {metrics['high_confidence_accuracy']*100:.1f}%")
        print(f"Confusion Matrix:           {metrics['confusion_matrix']}")
        print(f"\nTotal tokens used: {total_tokens}")
        print(f"Estimated cost: ~${total_tokens * 0.000005:.2f} USD")


if __name__ == "__main__":
    main()