#!/usr/bin/env python3

import argparse
import base64
import csv
import json
import mimetypes
import os
import time
from pathlib import Path


# PROMPT_TEMPLATE = """
# 【角色设定】
# 你是一位精通认知语言学、多模态情感计算与隐喻分析的顶尖专家。你需要对输入的“图像 + 文本”组合进行深度的认知与情感推理。

# 【输入信息】
# 图像输入：[IMAGE]
# 文本输入（来自结构化数据的 Text 字段）：
# {text}

# 【核心判定规则】
# 1. 实体化冲突（SPV理论 - 选择限制违反）：在提取隐喻的“目标域”和“源域”时，它们必须是图像或文本中能够对应的【客观存在、具体的实体/物品/人物】，绝对不能是宽泛的抽象概念（如“时间”、“爱情”、“生命”等）。隐喻的视觉发生，通常是因为画面中的某个具体事物（源域）出现在了不属于它的常规上下文中，替代了原本该出现的另一个具体事物（目标域）。
# 2. 属性映射（CMT理论 - 概念隐喻理论）：隐喻不仅是视觉上的错置，其核心本质是特征的跨域映射。源域（喻体）必然带有某种人们熟知的显著特征、功能或强烈的情感色彩，而这种特征被系统性地“借用”并投射到目标域（本体）上，以此来解释、强调或评价本体。在分析时，必须明确指出“源域的什么具体属性”映射到了“目标域”上。
# 3. 中立情感界定：如果图文组合主要为了陈述事实、说明产品功能、进行客观科普等，且缺乏明显的面部表情、夸张色彩或强烈的情感唤起词汇，请判定为 中立 (Neutral)。不要过度解读出积极或消极情感。

# 【任务要求】
# 请严格按照我提供的分析框架，一步步进行推理。你必须将所有的中间思考过程输出在 <think> 和 </think> 标签内，并将最终的结论输出在 <answer> 和 </answer> 标签内（最终结论请严格使用 JSON 格式以便程序解析）。

# 【推理框架 (思考过程)】
# 在 <think> 标签内，请严格按以下步骤编号进行输出：
# Step 1: 内容理解：
#   Step 1.1 图像描述：只看图像内容本身，不参考“文本输入”字段，对图像进行描述。
#   Step 1.2 文本描述：只看“文本输入（Text字段）”本身，不参考图像内容，对该文本的字面语义进行客观概述。
# Step 2: 情感基调预激：基于图文表面的色彩、排版或词汇，直观传达的情感倾向是什么？
# Step 3: 隐喻判断：结合SPV理论，判断图文结合是否构成了跨域映射（即：画面中是否存在某个具体实体打破了当前的常规上下文，表达了非字面意思）？请回答 Yes 或 No，并给出理由。
# Step 4: 映射与交互分析：
# 如果 Step 3 为 Yes：
#   Step 4.1：分别指出 目标域 (Target Domain，本体) 和 源域 (Source Domain，喻体) 是什么。（注意：必须提取具体的名词/实体！源域是那个打破常规的突兀实体，目标域是它所指代的那个实际实体）。
#   Step 4.2：情感-隐喻交互（结合CMT理论）：源域的哪些具体物理特性或功能属性被映射到了目标域上？这种属性映射是如何影响或强化图文的情感基调的？
# 如果 Step 3 为 No：
#   Step 4.3：进行字面内容分析：指出图文为何只停留在字面描述，没有形成具体概念上的借代或上下文冲突。
# Step 5: 主旨生成：综合以上分析，提炼该图文组合想传达的核心信息或真实意图。
# Step 6: 情感推断：基于主旨和映射关系，判断该图文组合最终传达的情感极性是 积极 (Positive)、中立 (Neutral) 还是 消极 (Negative)？并解释推断理由。

# 【输出格式要求】
# <think>
# Step 1 - 内容理解：...
# Step 2 - 情感基调预激：...
# Step 3 - 隐喻判断：...
# Step 4 - 映射与交互分析：...
# Step 5 - 主旨生成：...
# Step 6 - 情感推断：...
# </think>
# <answer>
# {{
#   "is_metaphor": true/false,
#   "sentiment": "Positive/Neutral/Negative"
# }}
# </answer>
# """

PROMPT_TEMPLATE = """
【角色设定】
你是一位精通认知语言学、多模态情感计算与隐喻分析的顶尖专家。你需要对输入的“图像 + 文本”组合进行深度的认知与情感推理。

【输入信息】
图像输入：[IMAGE]
文本输入（来自结构化数据的 Text 字段）：
{text}

【任务要求】
请严格按照我提供的分析框架，一步步进行推理。你必须将所有的中间思考过程输出在 <think> 和 </think> 标签内，并将最终的结论输出在 <answer> 和 </answer> 标签内（最终结论请严格使用 JSON 格式以便程序解析）。

【推理框架 (思考过程)】
在 <think> 标签内，请严格按以下步骤编号进行输出：
Step 1:内容理解：客观描述图像中出现了什么实体/场景，以及文本的具体内容是什么。
Step 2:情感基调预激：基于图文表面的色彩、排版或词汇，直观传达的情感倾向是什么？（作为后续分析的先验条件）。
Step 3:隐喻判断：判断图文结合是否构成了跨域映射（即：画面或文字是否表达了非字面意思）？请回答 Yes 或 No，并给出理由。
Step 4:映射与交互分析：
如果 Step 3 为 Yes：
Step 4.1：分别指出目标域 (Target Domain，本体) 和 源域 (Source Domain，喻体) 是什么。
Step 4.2：情感-隐喻交互：源域的哪些特性被映射到了目标域上？这种映射是如何通过 Step 2 中的“情感基调”来实现或强化的？（必须用情感来解释映射的合理性）。
如果 Step 3 为 No：
Step 4.3：进行字面内容分析：指出图文为何只停留在字面描述，没有形成概念上的借代。
Step 5：主旨生成：综合以上分析，提炼该图文组合想传达的核心信息或真实意图。
Step 6：情感推断：基于主旨和映射关系，判断该图文组合最终传达的情感极性是 积极 (Positive)、中立 (Neutral) 还是 消极 (Negative)？并解释推断理由。

【输出格式要求】
<think>
Step 1 - 内容理解：...
Step 2 - 情感基调预激：...
Step 3 - 隐喻判断：...
Step 4 - 映射与交互分析：...
Step 5 - 主旨生成：...
Step 6 - 情感推断：...
</think>
<answer>
{{
  "is_metaphor": true/false,
  "sentiment": "Positive/Neutral/Negative"
}}
</answer>
"""


def iter_rows(data_path: Path):
    suffix = data_path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        import pandas as pd
        df = pd.read_excel(str(data_path))
        for row in df.to_dict(orient="records"):
            yield row
        return
    with data_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield row


def load_done_ids(output_path: Path) -> set[str]:
    if not output_path.exists():
        return set()
    done: set[str] = set()
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            img_id = obj.get("id") or obj.get("img_id")
            if isinstance(img_id, str) and img_id:
                done.add(img_id)
    return done


def resolve_image_path(images_dir: Path, pic_id: str) -> Path:
    candidate = (images_dir / pic_id).resolve()
    if candidate.is_file():
        return candidate
    stem = Path(pic_id).stem if "." in pic_id else pic_id
    for ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
        p = (images_dir / f"{stem}{ext}").resolve()
        if p.is_file():
            return p
    return candidate


def image_to_data_url(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/jpeg"
    data = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{data}"


def build_api_messages(image_path: Path, text: str):
    prompt_text = PROMPT_TEMPLATE.format(text=text)
    image_url = image_to_data_url(image_path)
    return [
        {"role": "system", "content": "你是一位专业的多模态隐喻分析专家。"},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": prompt_text},
            ],
        },
    ]


def extract_completion_text(completion) -> str:
    if not completion.choices:
        return ""
    
    message = completion.choices[0].message
    
    # 1. 提取思考过程 (原生 Reasoning 字段)
    reasoning = getattr(message, "reasoning_content", "")
    
    # 2. 提取最终内容
    content = getattr(message, "content", "")
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, dict):
                if "text" in part and isinstance(part["text"], str):
                    texts.append(part["text"])
            elif isinstance(part, str):
                texts.append(part)
        content = "\n".join([t for t in texts if t])
    else:
        content = str(content or "")
        
    # 3. 将两者拼接在一起，还原成你期望的格式
    result_text = ""
    if reasoning:
        result_text += f"<think>\n{reasoning.strip()}\n</think>\n"
    
    result_text += content.strip()
    
    return result_text


def format_exception(e: Exception) -> str:
    parts = [f"{type(e).__name__}: {e}"]
    cause = getattr(e, "__cause__", None)
    if cause is not None:
        parts.append(f"cause={type(cause).__name__}: {cause}")
    context = getattr(e, "__context__", None)
    if context is not None and context is not cause:
        parts.append(f"context={type(context).__name__}: {context}")
    return " | ".join(parts)


def call_qwen_api(
    image_path: Path,
    text: str,
    api_key: str,
    base_url: str,
    model: str,
    enable_thinking: bool,
    max_retries: int,
    request_timeout: int,
) -> str:
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError("缺少 openai 依赖，请先安装：pip install -U openai") from e
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=request_timeout, max_retries=0)
    messages = build_api_messages(image_path=image_path, text=text)
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                extra_body={"enable_thinking": enable_thinking},
                stream=False,
            )
            return extract_completion_text(completion).strip()
        except Exception as e:
            last_error = e
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 8))
            continue
    if last_error is not None:
        raise last_error
    return ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", type=str, default="/data/jianghong/Metaphor/data/Summarry_data/test_images_data.csv")
    parser.add_argument("--images_dir", type=str, default="/data/jianghong/Metaphor/data/Summarry_data/test_images")
    parser.add_argument("--output_path", type=str, default="/data/jianghong/Metaphor/results/Summarry_50_kimi-k2.5_outputs_prompt5.jsonl")
    parser.add_argument("--max_samples", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry_run", action="store_true")   # 只做数据读取与路径解析，不调用 API
    parser.add_argument("--max_retries", type=int, default=2)   # 单条样本请求失败后的重试次数
    parser.add_argument("--request_timeout", type=int, default=300)   # 单次请求超时时间（秒）
    parser.add_argument("--api_base_url", type=str, default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--api_model", type=str, default="kimi-k2.5")
    parser.add_argument("--api_key_env", type=str, default="DASHSCOPE_API_KEY")
    parser.add_argument("--disable_thinking", action="store_true")  # 关闭模型思考过程输出
    parser.add_argument("--print_every", type=int, default=100)   # 每处理多少条打印一次进度
    parser.add_argument("--prompt_path", type=str, default="")   # 可选：从外部文件加载prompt模板
    args = parser.parse_args()

    csv_path = Path(args.csv_path).expanduser().resolve()
    images_dir = Path(args.images_dir).expanduser().resolve()
    output_path = Path(args.output_path).expanduser().resolve()

    if not csv_path.exists():
        raise FileNotFoundError(f"找不到 csv_path：{csv_path}")
    if not images_dir.exists():
        raise FileNotFoundError(f"找不到 images_dir：{images_dir}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    global PROMPT_TEMPLATE
    if args.prompt_path:
        prompt_path = Path(args.prompt_path).expanduser().resolve()
        if not prompt_path.exists():
            raise FileNotFoundError(f"找不到 prompt_path：{prompt_path}")
        PROMPT_TEMPLATE = prompt_path.read_text(encoding="utf-8")

    api_key = os.getenv(args.api_key_env, "").strip()
    if not api_key and not args.dry_run:
        raise RuntimeError(f"未设置API密钥环境变量：{args.api_key_env}")

    done_ids: set[str] = set()
    if args.resume:
        done_ids = load_done_ids(output_path)

    if args.dry_run:
        n = 0
        for row in iter_rows(csv_path):
            img_id = (
                row.get("Img_id")
                or row.get("Img_id")
                or row.get("img_id")
                or row.get("IMG_ID")
                or ""
            ).strip()
            text = (row.get("Text") or row.get("text") or row.get("TEXT") or "").strip()
            image_path = resolve_image_path(images_dir, img_id)
            print(json.dumps({"img_id": img_id, "image_path": str(image_path), "text": text}, ensure_ascii=False))
            n += 1
            if args.max_samples and n >= args.max_samples:
                break
        return 0

    file_mode = "a" if args.resume else "w"
    written = 0
    processed = 0
    with output_path.open(file_mode, encoding="utf-8") as out_f:
        for row in iter_rows(csv_path):
            img_id = (
                row.get("Img_id")
                or row.get("Img_id")
                or row.get("img_id")
                or row.get("IMG_ID")
                or ""
            ).strip()
            text = (row.get("Text") or row.get("text") or row.get("TEXT") or "").strip()
            if not img_id:
                continue
            if img_id in done_ids:
                continue
            image_path = resolve_image_path(images_dir, img_id)
            if not image_path.is_file():
                record = {"id": img_id, "image": str(image_path), "error": "image_not_found"}
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_f.flush()
                written += 1
                processed += 1
                if args.print_every > 0 and processed % args.print_every == 0:
                    print(f"processed={processed} written={written} last_id={img_id} status=image_not_found", flush=True)
                if args.max_samples and processed >= args.max_samples:
                    break
                continue
            try:
                response = call_qwen_api(
                    image_path=image_path,
                    text=text,
                    api_key=api_key,
                    base_url=args.api_base_url,
                    model=args.api_model,
                    enable_thinking=not args.disable_thinking,
                    max_retries=args.max_retries,
                    request_timeout=args.request_timeout,
                )
                record = {
                    "id": img_id,
                    "image": str(image_path),
                    "gt": {
                        "metaphor": row.get("MetaphorOccurrence") or row.get("metaphoroccurrence"),
                        "target": row.get("Target") or row.get("target"),
                        "source": row.get("Source") or row.get("source"),
                        "emotion": row.get("Sentiment") or row.get("sentiment"),
                    },
                    "pred_raw": response,
                }
            except Exception as e:
                record = {"id": img_id, "image": str(image_path), "error": f"inference_failed: {format_exception(e)}"}
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()
            written += 1
            processed += 1
            if args.print_every > 0 and processed % args.print_every == 0:
                status = "ok" if "pred_raw" in record else "error"
                print(f"processed={processed} written={written} last_id={img_id} status={status}", flush=True)
            if args.max_samples and processed >= args.max_samples:
                break

    print(str(output_path))
    print(f"written={written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
