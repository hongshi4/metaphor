#!/usr/bin/env python3

import argparse
import json
import re
from pathlib import Path


ANSWER_BLOCK_RE = re.compile(r"<answer>\s*(\{.*?\})\s*</answer>", re.DOTALL)

METAPHOR_MAP = {
    True: "1",
    False: "0",
}

SENTIMENT_MAP = {
    "Positive": "1",
    "Neutral": "0",
    "Negative": "-1",
}


def extract_answer_json(pred_raw: str) -> dict:
    if not isinstance(pred_raw, str):
        raise ValueError("pred_raw 不是字符串")

    match = ANSWER_BLOCK_RE.search(pred_raw)
    if not match:
        raise ValueError("未找到 <answer>...</answer> 标签")

    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        raise ValueError(f"<answer> 中的 JSON 解析失败: {exc}") from exc


def normalize_metaphor(value) -> str:
    if value not in METAPHOR_MAP:
        raise ValueError(f"is_metaphor 值非法: {value!r}")
    return METAPHOR_MAP[value]


def normalize_sentiment(value) -> str:
    if value not in SENTIMENT_MAP:
        raise ValueError(f"sentiment 值非法: {value!r}")
    return SENTIMENT_MAP[value]


def iter_samples(path: Path):
    decoder = json.JSONDecoder()
    text = path.read_text(encoding="utf-8")
    idx = 0
    length = len(text)

    while idx < length:
        while idx < length and text[idx].isspace():
            idx += 1
        if idx >= length:
            break

        if text[idx] != "{":
            next_obj = text.find("{", idx)
            if next_obj == -1:
                break
            idx = next_obj

        try:
            obj, end = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            next_obj = text.find("{", idx + 1)
            if next_obj == -1:
                break
            idx = next_obj
            continue

        if isinstance(obj, dict) and "gt" in obj and "pred_raw" in obj:
            yield obj
        idx = end


def evaluate_sample(sample: dict) -> tuple[bool, bool]:
    gt = sample["gt"]
    answer = extract_answer_json(sample["pred_raw"])

    gt_metaphor = str(gt["metaphor"]).strip()
    gt_emotion = str(gt["emotion"]).strip()
    pred_metaphor = normalize_metaphor(answer["is_metaphor"])
    pred_sentiment = normalize_sentiment(answer["sentiment"])

    return gt_metaphor == pred_metaphor, gt_emotion == pred_sentiment


def evaluate_file(path: Path, show_errors: int) -> int:
    total = 0
    metaphor_correct = 0
    sentiment_correct = 0
    parse_errors = []

    for sample in iter_samples(path):
        total += 1
        try:
            is_metaphor_correct, is_sentiment_correct = evaluate_sample(sample)
            if is_metaphor_correct:
                metaphor_correct += 1
            if is_sentiment_correct:
                sentiment_correct += 1
        except Exception as exc:  # noqa: BLE001
            parse_errors.append(
                {
                    "id": sample.get("id", "UNKNOWN"),
                    "error": str(exc),
                }
            )

    valid_total = total - len(parse_errors)
    metaphor_acc = (metaphor_correct / valid_total) if valid_total else 0.0
    sentiment_acc = (sentiment_correct / valid_total) if valid_total else 0.0

    print(f"文件: {path}")
    print(f"总样本数: {total}")
    print(f"有效样本数: {valid_total}")
    print(f"解析失败数: {len(parse_errors)}")
    print(
        f"隐喻检测准确率: {metaphor_correct}/{valid_total} = {metaphor_acc:.2%}"
        if valid_total
        else "隐喻检测准确率: N/A"
    )
    print(
        f"情感识别准确率: {sentiment_correct}/{valid_total} = {sentiment_acc:.2%}"
        if valid_total
        else "情感识别准确率: N/A"
    )

    if parse_errors:
        print("\n部分解析失败样本:")
        for err in parse_errors[:show_errors]:
            print(f"  id={err['id']} error={err['error']}")
        if len(parse_errors) > show_errors:
            print(f"  ... 其余 {len(parse_errors) - show_errors} 条已省略")

    return 0 if not parse_errors else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="统计 JSON/JSONL 结果文件中的隐喻检测和情感识别准确率"
    )
    parser.add_argument(
        "input_path",
        type=str,
        help="输入的 json 或 jsonl 文件路径",
    )
    parser.add_argument(
        "--show-errors",
        type=int,
        default=10,
        help="最多展示多少条解析失败样本",
    )
    args = parser.parse_args()

    path = Path(args.input_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"找不到文件: {path}")

    return evaluate_file(path, show_errors=args.show_errors)


if __name__ == "__main__":
    raise SystemExit(main())
