#!/usr/bin/env python3

import argparse
import json
import os
import re
import time
from pathlib import Path

from multimodal_cot_utils import (
    encode_processed_image_to_data_url,
    extract_chat_completion_text,
    extract_response_text,
    ground_truth_to_eval_gt,
    iter_jsonl,
    load_done_ids,
    resolve_local_image_path,
    strip_image_placeholder,
)

# 全局常量:强制约束输出格式，确保 GPT-4o 的返回结果可以被精准解析
ANSWER_BLOCK_RE = re.compile(r"<answer>\s*(\{.*?\})\s*</answer>", re.DOTALL)
VALID_SENTIMENTS = {"Positive", "Neutral", "Negative"}


def parse_args():
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Use GPT-4o for zero-shot multimodal evaluation.")
    parser.add_argument(
        "--eval-file",
        type=str,
        default=str(project_root / "data" / "Summarry_data" / "test_eval_smalldata_qwen.jsonl"),
        help="Evaluation jsonl file.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=str(project_root / "results" / "gpt4o_zero_shot_test_predictions.jsonl"),
        help="Output prediction jsonl path.",
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=str(project_root),
        help="Project root used to map server-side absolute paths back to local paths.",
    )
    parser.add_argument(
        "--image-search-dir",
        action="append",
        default=[],
        help="Extra image directory to search by image_id. Can be passed multiple times.",
    )
    parser.add_argument("--model", type=str, default="gpt-4o")
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument(
        "--api-base-url",
        type=str,
        default=os.getenv("OPENAI_BASE_URL", "https://yunwu.ai/v1"),
        help="OpenAI-compatible API base_url.",
    )
    parser.add_argument(
        "--api-mode",
        type=str,
        choices=["auto", "chat", "responses"],
        default="auto",
        help="Try chat first, responses first, or auto fallback.",
    )
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument(
        "--max-image-pixels",
        type=int,
        default=0,
        help="Keep aligned with train_qwen3_5_sft.py and eval_qwen3_5_local.py. 0 means no resize.",
    )
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--request-timeout", type=int, default=300)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-backoff-base", type=float, default=2.0)
    parser.add_argument("--sleep-between-requests", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--print-every", type=int, default=10)
    return parser.parse_args()

#  OpenAI 客户端初始化
def load_openai_client(api_key: str, base_url: str, timeout: int):
    try:
        from openai import OpenAI
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "openai SDK is not installed in the current environment. "
            "Please install it in the meta environment with `pip install -U openai`."
        ) from exc

    kwargs = {"api_key": api_key, "timeout": timeout, "max_retries": 0}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)

# 答案归一化
def normalize_is_metaphor(value):   # 把 True/False/1/0/yes/no 统一归一化为 True/False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    return None


def normalize_sentiment(value):
    if isinstance(value, str):
        normalized = value.strip().lower()
        mapping = {
            "positive": "Positive",
            "neutral": "Neutral",
            "negative": "Negative",
            "1": "Positive",
            "0": "Neutral",
            "-1": "Negative",
        }
        if normalized in mapping:
            return mapping[normalized]
        if value in VALID_SENTIMENTS:
            return value
    return None

# 组合上面两个函数，输出标准 JSON 结构
def normalize_answer_payload(payload: dict | None) -> dict | None:
    if not isinstance(payload, dict):
        return None

    metaphor_value = payload.get("is_metaphor", payload.get("metaphor"))
    sentiment_value = payload.get("sentiment", payload.get("emotion"))

    normalized_metaphor = normalize_is_metaphor(metaphor_value)
    normalized_sentiment = normalize_sentiment(sentiment_value)
    if normalized_metaphor is None or normalized_sentiment is None:
        return None

    return {
        "is_metaphor": normalized_metaphor,
        "sentiment": normalized_sentiment,
    }

# 从 GPT-4o 返回的文本中，提取第一个合法 JSON 对象
def extract_first_json_object(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            return candidate
    return None

# 结果提取与格式化
def ensure_eval_ready_text(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return text

    answer_match = ANSWER_BLOCK_RE.search(text)
    if answer_match:
        try:
            payload = json.loads(answer_match.group(1))
        except json.JSONDecodeError:
            payload = None
        normalized_payload = normalize_answer_payload(payload)
        if normalized_payload is not None:
            return text

    normalized_payload = normalize_answer_payload(extract_first_json_object(text))
    if normalized_payload is None:
        return text

    answer_json = json.dumps(normalized_payload, ensure_ascii=False, indent=2)
    if "<think>" in text and "</think>" in text and "<answer>" not in text:
        return f"{text}\n<answer>\n{answer_json}\n</answer>"
    return f"<answer>\n{answer_json}\n</answer>"


def build_chat_messages(record: dict, image_data_url: str, image_payload_style: str) -> list[dict]:
    messages = []
    system_prompt = (record.get("system_prompt") or "").strip()
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    image_item = (
        {"type": "image_url", "image_url": {"url": image_data_url}}
        if image_payload_style == "nested"
        else {"type": "image_url", "image_url": image_data_url}
    )
    user_prompt = strip_image_placeholder(record.get("user_prompt") or "")
    messages.append(
        {
            "role": "user",
            "content": [image_item, {"type": "text", "text": user_prompt}],
        }
    )
    return messages

# 多模态输入构建
def prepare_image_data_url(record: dict, args) -> str:
    return encode_processed_image_to_data_url(
        image_path=record["resolved_image_path"],
        max_pixels=args.max_image_pixels,
        image_format="PNG",
    )


def call_with_chat_api(
    client,
    record: dict,
    args,
    model: str,
    temperature: float,
    max_output_tokens: int,
    image_payload_style: str,
) -> str:
    image_data_url = prepare_image_data_url(record, args)
    response = client.chat.completions.create(
        model=model,
        messages=build_chat_messages(record, image_data_url=image_data_url, image_payload_style=image_payload_style),
        temperature=temperature,
        max_tokens=max_output_tokens,
    )
    return extract_chat_completion_text(response)


def call_with_responses_api(client, record: dict, args, model: str, temperature: float, max_output_tokens: int) -> str:
    image_data_url = prepare_image_data_url(record, args)
    response = client.responses.create(
        model=model,
        instructions=(record.get("system_prompt") or "").strip(),
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": image_data_url},
                    {"type": "input_text", "text": strip_image_placeholder(record.get("user_prompt") or "")},
                ],
            }
        ],
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        store=False,
    )
    return extract_response_text(response)


def iter_api_modes(api_mode: str):
    if api_mode == "chat":
        return [("chat", "nested"), ("chat", "flat")]
    if api_mode == "responses":
        return [("responses", "default")]
    return [("chat", "nested"), ("chat", "flat"), ("responses", "default")]


def call_gpt4o(client, record: dict, args) -> tuple[str, str]:
    errors = []

    for mode_name, mode_variant in iter_api_modes(args.api_mode):
        last_error = None
        for attempt in range(args.max_retries + 1):
            try:
                if mode_name == "chat":
                    text = call_with_chat_api(
                        client=client,
                        record=record,
                        args=args,
                        model=args.model,
                        temperature=args.temperature,
                        max_output_tokens=args.max_output_tokens,
                        image_payload_style=mode_variant,
                    )
                else:
                    text = call_with_responses_api(
                        client=client,
                        record=record,
                        args=args,
                        model=args.model,
                        temperature=args.temperature,
                        max_output_tokens=args.max_output_tokens,
                    )
                return text.strip(), f"{mode_name}:{mode_variant}"
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < args.max_retries:
                    time.sleep(min(args.retry_backoff_base**attempt, 8.0))

        if last_error is not None:
            errors.append(f"{mode_name}:{mode_variant} -> {type(last_error).__name__}: {last_error}")

    raise RuntimeError(f"all_api_attempts_failed: {' | '.join(errors) if errors else 'unknown_error'}")


def main():
    args = parse_args()

    project_root = Path(args.project_root).expanduser().resolve()
    eval_file = Path(args.eval_file).expanduser().resolve()
    output_path = Path(args.output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not eval_file.exists():
        raise FileNotFoundError(f"Evaluation file not found: {eval_file}")
    if not project_root.exists():
        raise FileNotFoundError(f"Project root not found: {project_root}")

    api_key = os.getenv(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Environment variable {args.api_key_env} is not set. "
            "In PowerShell you can run `$env:OPENAI_API_KEY=\"sk-xxxx\"` first."
        )

    client = load_openai_client(api_key=api_key, base_url=args.api_base_url, timeout=args.request_timeout)
    done_ids = load_done_ids(output_path) if args.resume else set()
    mode = "a" if args.resume else "w"
    processed = 0
    written = 0

    with output_path.open(mode, encoding="utf-8") as outfile:
        for _, raw_record in iter_jsonl(eval_file):
            sample_id = raw_record["image_id"]
            if sample_id in done_ids:
                continue

            record = dict(raw_record)
            resolved_image_path = resolve_local_image_path(
                image_path=record["image_path"],
                image_id=sample_id,
                project_root=project_root,
                extra_search_dirs=args.image_search_dir,
            )
            record["resolved_image_path"] = str(resolved_image_path)

            result = {
                "id": sample_id,
                "image": str(resolved_image_path),
                "image_original": record["image_path"],
                "gt": ground_truth_to_eval_gt(record["ground_truth"]),
                "meta": {
                    "model": args.model,
                    "api_base_url": args.api_base_url,
                    "api_mode": args.api_mode,
                    "temperature": args.temperature,
                    "max_output_tokens": args.max_output_tokens,
                    "max_image_pixels": args.max_image_pixels,
                    "user_prompt_image_placeholder_stripped": True,
                },
            }

            try:
                pred_raw_original, api_mode_used = call_gpt4o(client=client, record=record, args=args)
                pred_raw = ensure_eval_ready_text(pred_raw_original)
                result["pred_raw"] = pred_raw
                if pred_raw != pred_raw_original:
                    result["pred_raw_original"] = pred_raw_original
                result["meta"]["api_mode_used"] = api_mode_used
            except Exception as exc:  # noqa: BLE001
                result["error"] = f"inference_failed: {type(exc).__name__}: {exc}"

            outfile.write(json.dumps(result, ensure_ascii=False) + "\n")
            outfile.flush()

            processed += 1
            written += 1
            if args.print_every > 0 and processed % args.print_every == 0:
                status = "ok" if "pred_raw" in result else "error"
                print(f"processed={processed} written={written} last_id={sample_id} status={status}", flush=True)
            if args.max_samples and processed >= args.max_samples:
                break
            if args.sleep_between_requests > 0:
                time.sleep(args.sleep_between_requests)

    print(str(output_path))
    print(f"written={written}")


if __name__ == "__main__":
    main()
