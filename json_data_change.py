import argparse
import json
import os
import re


DEFAULT_TRAIN_INPUT = "/data/jianghong/Metaphor/data/Summarry_data/train_smalldata_CoT.jsonl"
DEFAULT_TEST_INPUT = "/data/jianghong/Metaphor/data/Summarry_data/test_smalldata_CoT.jsonl"
DEFAULT_IMAGE_DIR = "/data/jianghong/Metaphor/data/Summarry_data/test_images"
DEFAULT_TRAIN_OUTPUT = "/data/jianghong/Metaphor/data/Summarry_data/train_sft_smalldata_qwen.json"
DEFAULT_TEST_OUTPUT = "/data/jianghong/Metaphor/data/Summarry_data/test_eval_smalldata_qwen.jsonl"

SYSTEM_PROMPT = (
    "你是一位精通认知语言学、多模态情感分析与广告/公益传播解读的专家。"
    "请基于图像和文本进行严谨分析，输出可读的解释过程与结构化结论。"
)

USER_PROMPT_TEMPLATE = """请结合输入图片和文本完成多模态隐喻与情感分析。

任务要求：
1. 先在 <think> 标签内给出条理清晰的分析过程，解释为什么该样本属于隐喻或字面表达，以及为什么传达了当前情感极性。
2. 再在 <answer> 标签内输出最终结论，并严格使用 JSON。
3. JSON 字段只能包含：
{{
  "is_metaphor": true/false,
  "sentiment": "Positive/Neutral/Negative"
}}

文本：{text}
"""

THINK_PATTERN = re.compile(r"<think>\s*(.*?)\s*</think>", re.S)
ANSWER_PATTERN = re.compile(r"<answer>\s*(\{.*?\})\s*</answer>", re.S)
VALID_SENTIMENTS = {"Positive", "Neutral", "Negative"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="将 CoT JSONL 转换为更适合多模态微调和评测的格式。"
    )
    parser.add_argument("--train-input", default=DEFAULT_TRAIN_INPUT)
    parser.add_argument("--test-input", default=DEFAULT_TEST_INPUT)
    parser.add_argument("--image-dir", default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--train-output", default=DEFAULT_TRAIN_OUTPUT)
    parser.add_argument("--test-output", default=DEFAULT_TEST_OUTPUT)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    return parser.parse_args()


def normalize_text(text):
    text = (text or "").strip()
    return text if text else "无文本"


def normalize_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    if isinstance(value, int):
        return bool(value)
    raise ValueError(f"无法解析布尔值: {value!r}")


def normalize_sentiment(value):
    if value is None:
        raise ValueError("sentiment 为空")
    if isinstance(value, str):
        cleaned = value.strip()
        mapping = {
            "positive": "Positive",
            "neutral": "Neutral",
            "negative": "Negative",
            "1": "Positive",
            "0": "Neutral",
            "-1": "Negative",
        }
        if cleaned in VALID_SENTIMENTS:
            return cleaned
        lowered = cleaned.lower()
        if lowered in mapping:
            return mapping[lowered]
    raise ValueError(f"无法解析情感标签: {value!r}")


def build_user_prompt(text):
    return USER_PROMPT_TEMPLATE.format(text=normalize_text(text))


def extract_think_text(model_output):
    if not model_output:
        return None
    match = THINK_PATTERN.search(model_output)
    if not match:
        return None
    think_text = match.group(1).strip().replace("\r\n", "\n")
    think_text = re.sub(r"\n{3,}", "\n\n", think_text)
    return think_text or None


def extract_answer_json(model_output):
    if not model_output:
        return None
    match = ANSWER_PATTERN.search(model_output)
    if not match:
        return None
    try:
        data = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    try:
        return {
            "is_metaphor": normalize_bool(data.get("is_metaphor")),
            "sentiment": normalize_sentiment(data.get("sentiment")),
        }
    except ValueError:
        return None


def get_ground_truth_answer(record):
    ground_truth = record.get("ground_truth") or {}
    return {
        "is_metaphor": normalize_bool(ground_truth.get("is_metaphor")),
        "sentiment": normalize_sentiment(ground_truth.get("sentiment")),
    }


def build_canonical_assistant_output(think_text, answer):
    answer_json = json.dumps(answer, ensure_ascii=False, indent=2)
    return f"<think>\n{think_text}\n</think>\n<answer>\n{answer_json}\n</answer>"


def load_jsonl_records(input_path):
    with open(input_path, "r", encoding="utf-8") as infile:
        for line_number, line in enumerate(infile, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError:
                yield line_number, None


def convert_train_dataset(input_path, output_path, image_dir):
    stats = {
        "total_lines": 0,
        "valid_samples": 0,
        "json_errors": 0,
        "missing_images": 0,
        "missing_think": 0,
        "answer_missing_or_invalid": 0,
        "answer_mismatch_with_gt": 0,
    }
    sft_data = []

    for line_number, record in load_jsonl_records(input_path):
        stats["total_lines"] += 1
        if record is None:
            print(f"⚠️ 第 {line_number} 行 JSON 解析失败，已跳过。")
            stats["json_errors"] += 1
            continue

        image_id = record.get("image_id")
        image_path = os.path.join(image_dir, image_id) if image_id else ""
        if not image_id or not os.path.exists(image_path):
            print(f"⚠️ 第 {line_number} 行图片缺失，已跳过: {image_path}")
            stats["missing_images"] += 1
            continue

        think_text = extract_think_text(record.get("model_output"))
        if not think_text:
            print(f"⚠️ 第 {line_number} 行缺少 <think> 内容，已跳过。")
            stats["missing_think"] += 1
            continue

        gt_answer = get_ground_truth_answer(record)
        raw_answer = extract_answer_json(record.get("model_output"))
        if raw_answer is None:
            stats["answer_missing_or_invalid"] += 1
        elif raw_answer != gt_answer:
            stats["answer_mismatch_with_gt"] += 1

        sft_sample = {
            "images": [image_path],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"<image>\n{build_user_prompt(record.get('text', ''))}",
                },
                {
                    "role": "assistant",
                    "content": build_canonical_assistant_output(think_text, gt_answer),
                },
            ],
        }
        sft_data.append(sft_sample)
        stats["valid_samples"] += 1

    with open(output_path, "w", encoding="utf-8") as outfile:
        json.dump(sft_data, outfile, ensure_ascii=False, indent=2)

    return stats


def convert_test_dataset(input_path, output_path, image_dir):
    stats = {
        "total_lines": 0,
        "valid_samples": 0,
        "json_errors": 0,
        "missing_images": 0,
        "missing_think_reference": 0,
    }

    with open(output_path, "w", encoding="utf-8") as outfile:
        for line_number, record in load_jsonl_records(input_path):
            stats["total_lines"] += 1
            if record is None:
                print(f"⚠️ 第 {line_number} 行 JSON 解析失败，已跳过。")
                stats["json_errors"] += 1
                continue

            image_id = record.get("image_id")
            image_path = os.path.join(image_dir, image_id) if image_id else ""
            if not image_id or not os.path.exists(image_path):
                print(f"⚠️ 第 {line_number} 行图片缺失，已跳过: {image_path}")
                stats["missing_images"] += 1
                continue

            gt_answer = get_ground_truth_answer(record)
            think_text = extract_think_text(record.get("model_output"))
            if not think_text:
                stats["missing_think_reference"] += 1

            eval_record = {
                "image_id": image_id,
                "image_path": image_path,
                "text": normalize_text(record.get("text", "")),
                "system_prompt": SYSTEM_PROMPT,
                "user_prompt": build_user_prompt(record.get("text", "")),
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"<image>\n{build_user_prompt(record.get('text', ''))}",
                    },
                ],
                "ground_truth": gt_answer,
                "reference_output": (
                    build_canonical_assistant_output(think_text, gt_answer)
                    if think_text
                    else None
                ),
            }
            outfile.write(json.dumps(eval_record, ensure_ascii=False) + "\n")
            stats["valid_samples"] += 1

    return stats


def print_stats(title, output_path, stats):
    print("=" * 60)
    print(title)
    print(f"输出文件: {output_path}")
    for key, value in stats.items():
        print(f"{key}: {value}")
    print("=" * 60)


def main():
    args = parse_args()

    if not args.skip_train:
        if not os.path.exists(args.train_input):
            print(f"找不到训练输入文件: {args.train_input}")
        else:
            train_stats = convert_train_dataset(
                input_path=args.train_input,
                output_path=args.train_output,
                image_dir=args.image_dir,
            )
            print_stats("训练集转换完成", args.train_output, train_stats)

    if not args.skip_test:
        if not os.path.exists(args.test_input):
            print(f"找不到测试输入文件: {args.test_input}")
        else:
            test_stats = convert_test_dataset(
                input_path=args.test_input,
                output_path=args.test_output,
                image_dir=args.image_dir,
            )
            print_stats("测试集评测文件生成完成", args.test_output, test_stats)


if __name__ == "__main__":
    main()
