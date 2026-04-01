#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import torch

from multimodal_cot_utils import (
    apply_pillow_compat_shim,
    build_qwen_messages,
    disable_peft_bitsandbytes_dispatch,
    ground_truth_to_eval_gt,
    iter_jsonl,
    load_done_ids,
    load_rgb_image,
)


def parse_args():
    parser = argparse.ArgumentParser(description="本地 Qwen3.5 模型在测试集上的推理脚本")
    parser.add_argument(
        "--eval-file",
        type=str,
        default="/data/jianghong/Metaphor/data/Summarry_data/test_eval_smalldata_qwen.jsonl",
        help="json_data_change.py 生成的测试评测文件",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="/data/jianghong/qwen3_5-9B",
        help="本地模型路径；如果直接评测合并后的模型，可直接填该路径",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default="",
        help="可选：LoRA adapter 路径；若填写，则需要同时提供 base model",
    )
    parser.add_argument(
        "--base-model-path",
        type=str,
        default="",
        help="当使用 adapter 时，指定底座模型路径",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="/data/jianghong/Metaphor/results/qwen3_5_local_test_predictions.jsonl",
        help="预测输出 jsonl 路径",
    )
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument(
        "--max-image-pixels",
        type=int,
        default=0,
        help="若大于 0，则在本地推理前按比例缩小图像到不超过该像素数。",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--print-every", type=int, default=10)
    return parser.parse_args()


def require_torchvision():
    try:
        import torchvision  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "缺少 torchvision，Qwen3.5 的视觉处理器无法加载。"
            "请先安装与当前 PyTorch 匹配的 torchvision。"
        ) from exc


def import_transformers():
    apply_pillow_compat_shim()
    require_torchvision()

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    return AutoProcessor, Qwen3_5ForConditionalGeneration


def resolve_dtype(args):
    if args.bf16 and args.fp16:
        raise ValueError("不能同时设置 --bf16 和 --fp16")
    if args.bf16:
        return torch.bfloat16
    if args.fp16:
        return torch.float16
    return torch.float32


def load_model(model_path: Path, adapter_path: str, base_model_path: str, torch_dtype):
    AutoProcessor, Qwen3_5ForConditionalGeneration = import_transformers()

    if adapter_path:
        if not base_model_path:
            raise ValueError("使用 --adapter-path 时，必须同时提供 --base-model-path")
        try:
            from peft import PeftModel
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("当前环境未安装 peft，无法加载 LoRA adapter。") from exc

        disable_peft_bitsandbytes_dispatch()
        base_path = Path(base_model_path).expanduser().resolve()
        processor = AutoProcessor.from_pretrained(str(base_path), trust_remote_code=True)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(base_path),
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        )
        model = PeftModel.from_pretrained(model, str(Path(adapter_path).expanduser().resolve()))
    else:
        processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(model_path),
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return processor, model, device


def generate_one(processor, model, device: str, record: dict, args) -> str:
    messages = build_qwen_messages(
        system_prompt=record.get("system_prompt", ""),
        user_prompt=record.get("user_prompt", ""),
        image_path=record["image_path"],
        assistant_content=None,
    )
    prompt_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=not args.disable_thinking,
    )
    image = load_rgb_image(record["image_path"], max_pixels=args.max_image_pixels)
    inputs = processor(text=[prompt_text], images=[image], return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}

    generate_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.temperature > 0,
    }
    if args.temperature > 0:
        generate_kwargs["temperature"] = args.temperature
        generate_kwargs["top_p"] = args.top_p

    with torch.no_grad():
        generated_ids = model.generate(**inputs, **generate_kwargs)

    prompt_length = inputs["input_ids"].shape[1]
    new_tokens = generated_ids[:, prompt_length:]
    text = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
    return text.strip()


def main():
    args = parse_args()

    eval_file = Path(args.eval_file).expanduser().resolve()
    model_path = Path(args.model_path).expanduser().resolve()
    output_path = Path(args.output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not eval_file.exists():
        raise FileNotFoundError(f"找不到评测文件: {eval_file}")
    if not model_path.exists():
        raise FileNotFoundError(f"找不到模型路径: {model_path}")

    torch_dtype = resolve_dtype(args)
    processor, model, device = load_model(
        model_path=model_path,
        adapter_path=args.adapter_path,
        base_model_path=args.base_model_path,
        torch_dtype=torch_dtype,
    )

    done_ids = load_done_ids(output_path) if args.resume else set()
    mode = "a" if args.resume else "w"
    processed = 0
    written = 0

    with output_path.open(mode, encoding="utf-8") as outfile:
        for _, record in iter_jsonl(eval_file):
            sample_id = record["image_id"]
            if sample_id in done_ids:
                continue

            result = {
                "id": sample_id,
                "image": record["image_path"],
                "gt": ground_truth_to_eval_gt(record["ground_truth"]),
                "meta": {
                    "model_path": str(model_path),
                    "adapter_path": args.adapter_path,
                    "device": device,
                },
            }
            try:
                result["pred_raw"] = generate_one(processor, model, device, record, args)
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

    print(str(output_path))
    print(f"written={written}")


if __name__ == "__main__":
    main()
