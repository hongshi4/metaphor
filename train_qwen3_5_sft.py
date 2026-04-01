#!/usr/bin/env python3

import argparse
import json
import math
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from multimodal_cot_utils import (
    apply_pillow_compat_shim,
    build_qwen_messages,
    disable_peft_bitsandbytes_dispatch,
    load_json_array,
    load_rgb_image,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen3.5-9B 多模态 CoT SFT 微调脚本")
    parser.add_argument("--model-path", type=str, default="/data/jianghong/qwen3_5-9B")
    parser.add_argument(
        "--train-file",
        type=str,
        default="/data/jianghong/Metaphor/data/Summarry_data/train_sft_smalldata_qwen.json",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/data/jianghong/Metaphor/outputs/qwen3_5_sft_lora",
    )
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument(
        "--max-image-pixels",
        type=int,
        default=0,
        help="若大于 0，则将训练图像按比例缩小到不超过该像素数。建议显存紧张时设置为 1572864。",
    )
    parser.add_argument("--full-finetune", action="store_true")
    parser.add_argument("--include-vision-lora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument(
        "--tail-logits-margin",
        type=int,
        default=1,
        help="仅保留答案尾部 logits 时额外多保留多少个位置，默认 1 用于覆盖首个答案 token 的预测位。",
    )
    parser.add_argument("--cuda-device", type=int, default=None, help="指定使用哪张 GPU，例如 1 或 2")
    parser.add_argument("--resume-from-checkpoint", type=str, default="")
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

    from transformers import AutoProcessor
    from transformers import Qwen3_5ForConditionalGeneration

    return AutoProcessor, Qwen3_5ForConditionalGeneration


def resolve_dtype(args, device: str):
    if args.bf16 and args.fp16:
        raise ValueError("不能同时设置 --bf16 和 --fp16")
    if not is_cuda_device(device) and (args.bf16 or args.fp16):
        print("警告：当前未检测到可用 CUDA，已自动回退到 float32。", flush=True)
        return torch.float32
    if args.bf16:
        return torch.bfloat16
    if args.fp16:
        return torch.float16
    return torch.float32


class SFTJsonDataset(Dataset):
    def __init__(self, data_path: Path, max_samples: int = 0):
        samples = load_json_array(data_path)
        if max_samples and max_samples > 0:
            samples = samples[:max_samples]
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def get_message_content(messages: list[dict], role: str) -> str:
    for message in messages:
        if message.get("role") == role:
            return message.get("content", "")
    return ""


class QwenSFTDataCollator:
    def __init__(self, processor, max_length: int, max_image_pixels: int = 0):
        self.processor = processor
        self.max_length = max_length
        self.max_image_pixels = max_image_pixels
        self.pad_token_id = processor.tokenizer.pad_token_id
        self.processor.tokenizer.padding_side = "right"

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        images = []
        full_texts = []
        prompt_texts = []
        skipped_images = []

        for feature in features:
            image_path = feature["images"][0]
            raw_messages = feature["messages"]
            system_prompt = get_message_content(raw_messages, "system")
            user_prompt = get_message_content(raw_messages, "user")
            assistant_content = get_message_content(raw_messages, "assistant")

            train_messages = build_qwen_messages(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                image_path=image_path,
                assistant_content=assistant_content,
            )
            prompt_messages = build_qwen_messages(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                image_path=image_path,
                assistant_content=None,
            )

            full_text = self.processor.apply_chat_template(
                train_messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            prompt_text = self.processor.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            try:
                image = load_rgb_image(image_path, max_pixels=self.max_image_pixels)
            except Exception as exc:  # noqa: BLE001
                skipped_images.append((image_path, f"{type(exc).__name__}: {exc}"))
                continue

            images.append(image)
            full_texts.append(full_text)
            prompt_texts.append(prompt_text)

        if skipped_images:
            preview = "; ".join(f"{path} -> {reason}" for path, reason in skipped_images[:3])
            print(f"警告：本批次跳过 {len(skipped_images)} 个损坏图片样本。{preview}", flush=True)

        if not images:
            return None

        full_batch = self.processor(
            text=full_texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        prompt_batch = self.processor(
            text=prompt_texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )

        labels = full_batch["input_ids"].clone()
        labels[full_batch["attention_mask"] == 0] = -100
        if self.pad_token_id is not None:
            labels[labels == self.pad_token_id] = -100

        for row_idx in range(labels.size(0)):
            prefix_len = int(prompt_batch["attention_mask"][row_idx].sum().item())
            prefix_len = min(prefix_len, labels.size(1))
            labels[row_idx, :prefix_len] = -100

        full_batch["labels"] = labels
        return full_batch


def find_lora_target_modules(model: nn.Module, include_vision_lora: bool) -> list[str]:
    blocked_keywords = {"lm_head"}
    vision_keywords = {"visual", "vision"}
    candidates = set()

    for module_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if any(keyword in module_name for keyword in blocked_keywords):
            continue
        if not include_vision_lora and any(keyword in module_name for keyword in vision_keywords):
            continue
        candidates.add(module_name.split(".")[-1])

    preferred = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "up_proj",
        "down_proj",
        "gate_proj",
        "gate_up_proj",
    ]
    selected = [name for name in preferred if name in candidates]
    if selected:
        return selected
    return sorted(candidates)


def maybe_wrap_with_lora(model: nn.Module, args):
    if args.full_finetune:
        return model

    try:
        from peft import LoraConfig, get_peft_model
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "当前环境未安装 peft，无法执行 LoRA 微调。"
            "请先安装 peft，或改用 --full-finetune。"
        ) from exc

    disable_peft_bitsandbytes_dispatch()
    target_modules = find_lora_target_modules(model, args.include_vision_lora)
    if not target_modules:
        raise RuntimeError("未找到可用于 LoRA 的线性层目标模块。")

    print("LoRA target_modules:", ", ".join(target_modules), flush=True)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )
    model.enable_input_require_grads()
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def get_trainable_parameters(model: nn.Module):
    return [param for param in model.parameters() if param.requires_grad]


def is_cuda_device(device: str) -> bool:
    return device.startswith("cuda")


def resolve_device(args) -> str:
    if not torch.cuda.is_available():
        return "cpu"
    if args.cuda_device is None:
        return "cuda"
    device_count = torch.cuda.device_count()
    if args.cuda_device < 0 or args.cuda_device >= device_count:
        raise ValueError(f"--cuda-device={args.cuda_device} 超出范围，当前可见 GPU 数量为 {device_count}")
    torch.cuda.set_device(args.cuda_device)
    return f"cuda:{args.cuda_device}"


def build_autocast_context(device: str, torch_dtype):
    if not is_cuda_device(device):
        return nullcontext()
    if torch_dtype not in {torch.float16, torch.bfloat16}:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch_dtype)


def build_lr_scheduler(optimizer, total_steps: int, warmup_ratio: float):
    warmup_steps = int(total_steps * warmup_ratio)
    warmup_steps = min(warmup_steps, total_steps)

    def lr_lambda(current_step: int):
        if total_steps <= 0:
            return 1.0
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 1.0 - progress)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def compute_logits_to_keep(labels: torch.Tensor, margin: int) -> int:
    if labels.ndim != 2:
        raise ValueError(f"labels 维度异常，期望 2 维，实际为 {tuple(labels.shape)}")
    supervised_counts = (labels != -100).sum(dim=1)
    max_supervised = int(supervised_counts.max().item()) if supervised_counts.numel() else 0
    return max(1, min(labels.size(1), max_supervised + max(0, margin)))


def build_shift_labels_for_tail(labels: torch.Tensor, logits_to_keep: int) -> torch.Tensor:
    shift_labels = nn.functional.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
    return shift_labels[:, -logits_to_keep:].contiguous()


def causal_lm_loss_from_tail_logits(logits: torch.Tensor, shift_labels: torch.Tensor) -> torch.Tensor:
    vocab_size = logits.size(-1)
    return nn.functional.cross_entropy(
        logits.float().reshape(-1, vocab_size),
        shift_labels.reshape(-1).to(logits.device),
        ignore_index=-100,
    )


def save_model_checkpoint(model, processor, output_dir: Path, global_step: int):
    checkpoint_dir = output_dir / f"checkpoint-{global_step}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(checkpoint_dir))
    processor.save_pretrained(str(checkpoint_dir))
    return checkpoint_dir


def enforce_save_total_limit(output_dir: Path, save_total_limit: int):
    if save_total_limit <= 0:
        return
    checkpoints = []
    for path in output_dir.glob("checkpoint-*"):
        try:
            step = int(path.name.split("-")[-1])
        except ValueError:
            continue
        checkpoints.append((step, path))
    checkpoints.sort(key=lambda item: item[0])
    while len(checkpoints) > save_total_limit:
        _, path = checkpoints.pop(0)
        shutil.rmtree(path, ignore_errors=True)


def train_loop(model, processor, train_dataset, data_collator, args, output_dir: Path, device: str, torch_dtype):
    if args.resume_from_checkpoint:
        print("警告：当前脚本的手写训练循环暂不支持 --resume-from-checkpoint，将从头开始训练。", flush=True)

    dataloader = DataLoader(
        train_dataset,
        batch_size=args.per_device_train_batch_size,
        shuffle=True,
        collate_fn=data_collator,
        pin_memory=is_cuda_device(device),
    )
    num_batches = len(dataloader)
    total_update_steps = math.ceil((num_batches * args.num_train_epochs) / args.gradient_accumulation_steps)
    total_update_steps = max(1, total_update_steps)
    trainable_params = get_trainable_parameters(model)
    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = build_lr_scheduler(optimizer, total_steps=total_update_steps, warmup_ratio=args.warmup_ratio)
    scaler = torch.amp.GradScaler("cuda", enabled=(is_cuda_device(device) and torch_dtype == torch.float16))

    first_log_micro_step = max(1, args.logging_steps * args.gradient_accumulation_steps)
    print(
        "训练即将开始: "
        f"device={device} "
        f"dtype={str(torch_dtype).replace('torch.', '')} "
        f"samples={len(train_dataset)} "
        f"batches_per_epoch={num_batches} "
        f"total_update_steps={total_update_steps} "
        f"grad_accum={args.gradient_accumulation_steps} "
        f"first_regular_log_after_micro_steps={first_log_micro_step}",
        flush=True,
    )
    print("正在将模型移动到训练设备...", flush=True)

    model.to(device)
    model.train()
    print("模型已就位，开始进入训练循环。", flush=True)

    start_time = time.time()
    global_step = 0
    micro_step = 0
    running_loss = 0.0
    running_micro_steps = 0
    last_logged_loss = 0.0
    first_batch_announced = False
    first_forward_announced = False

    optimizer.zero_grad(set_to_none=True)

    while global_step < total_update_steps:
        for batch in dataloader:
            if batch is None:
                print("警告：出现一整批图片损坏样本，当前批次已跳过。", flush=True)
                continue
            micro_step += 1
            if not first_batch_announced:
                print(f"已取到首个 batch，开始数据搬运与前向计算。micro_step={micro_step}", flush=True)
                first_batch_announced = True

            batch = {
                key: value.to(device, non_blocking=is_cuda_device(device))
                for key, value in batch.items()
            }
            labels = batch["labels"]
            logits_to_keep = compute_logits_to_keep(labels, margin=args.tail_logits_margin)
            shift_labels = build_shift_labels_for_tail(labels, logits_to_keep)
            model_inputs = {key: value for key, value in batch.items() if key != "labels"}

            autocast_context = build_autocast_context(device=device, torch_dtype=torch_dtype)
            with autocast_context:
                outputs = model(**model_inputs, logits_to_keep=logits_to_keep)
                loss = causal_lm_loss_from_tail_logits(outputs.logits, shift_labels) / args.gradient_accumulation_steps

            if not first_forward_announced:
                print(
                    f"首个前向完成。loss={loss.item() * args.gradient_accumulation_steps:.6f} "
                    f"(未除梯度累积前), seq_len={labels.size(1)}, logits_to_keep={logits_to_keep}, "
                    f"supervised_tokens={int((labels != -100).sum().item())}",
                    flush=True,
                )
                first_forward_announced = True

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += loss.item() * args.gradient_accumulation_steps
            running_micro_steps += 1

            should_step = micro_step % args.gradient_accumulation_steps == 0
            if not should_step:
                del outputs, shift_labels, model_inputs, labels
                continue

            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            del outputs, shift_labels, model_inputs, labels

            global_step += 1
            if global_step == 1:
                print(
                    f"首个优化步已完成。global_step=1/{total_update_steps} "
                    f"current_lr={scheduler.get_last_lr()[0]:.8f}",
                    flush=True,
                )

            if args.logging_steps > 0 and global_step % args.logging_steps == 0:
                last_logged_loss = running_loss / max(1, running_micro_steps)
                current_lr = scheduler.get_last_lr()[0]
                print(
                    f"step={global_step}/{total_update_steps} "
                    f"avg_micro_loss={last_logged_loss:.6f} "
                    f"lr={current_lr:.8f}",
                    flush=True,
                )
                running_loss = 0.0
                running_micro_steps = 0

            if args.save_steps > 0 and global_step % args.save_steps == 0:
                checkpoint_dir = save_model_checkpoint(model, processor, output_dir, global_step)
                print(f"已保存 checkpoint: {checkpoint_dir}", flush=True)
                enforce_save_total_limit(output_dir, args.save_total_limit)

            if global_step >= total_update_steps:
                break

        if global_step >= total_update_steps:
            break

    model.save_pretrained(str(output_dir))
    processor.save_pretrained(str(output_dir))

    runtime = time.time() - start_time
    metrics = {
        "train_runtime_seconds": runtime,
        "train_samples": len(train_dataset),
        "num_batches": num_batches,
        "train_steps": global_step,
        "epochs_requested": args.num_train_epochs,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": args.per_device_train_batch_size * args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "device": device,
        "torch_dtype": str(torch_dtype).replace("torch.", ""),
        "last_logged_loss": last_logged_loss,
    }
    return metrics


def main():
    args = parse_args()

    model_path = Path(args.model_path).expanduser().resolve()
    train_file = Path(args.train_file).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"找不到模型路径: {model_path}")
    if not train_file.exists():
        raise FileNotFoundError(f"找不到训练文件: {train_file}")

    AutoProcessor, Qwen3_5ForConditionalGeneration = import_transformers()

    processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)
    device = resolve_device(args)
    if not is_cuda_device(device):
        print("警告：当前环境未检测到可用 GPU，训练将退回 CPU，速度会非常慢。", flush=True)
    else:
        current_device = torch.cuda.current_device()
        print(
            f"已检测到可用 CUDA 设备，device_count={torch.cuda.device_count()}，"
            f"当前选中设备={current_device} ({torch.cuda.get_device_name(current_device)})，"
            f"device_str={device}",
            flush=True,
        )

    torch_dtype = resolve_dtype(args, device=device)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(model_path),
        trust_remote_code=True,
        torch_dtype=torch_dtype,
    )
    model = maybe_wrap_with_lora(model, args)

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    train_dataset = SFTJsonDataset(train_file, max_samples=args.max_train_samples)
    if len(train_dataset) == 0:
        raise RuntimeError("训练集为空，无法开始训练。")

    data_collator = QwenSFTDataCollator(
        processor=processor,
        max_length=args.max_length,
        max_image_pixels=args.max_image_pixels,
    )
    train_metrics = train_loop(
        model=model,
        processor=processor,
        train_dataset=train_dataset,
        data_collator=data_collator,
        args=args,
        output_dir=output_dir,
        device=device,
        torch_dtype=torch_dtype,
    )

    metrics_path = output_dir / "train_metrics.json"
    metrics_path.write_text(json.dumps(train_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(train_metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"训练完成，输出目录: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
