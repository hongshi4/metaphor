#!/usr/bin/env python3

import base64
import io
import json
import math
import mimetypes
from pathlib import Path, PurePosixPath


METAPHOR_TO_EVAL = {
    True: "1",
    False: "0",
}

SENTIMENT_TO_EVAL = {
    "Positive": "1",
    "Neutral": "0",
    "Negative": "-1",
}


def apply_pillow_compat_shim():
    from PIL import Image, ImageFile

    if hasattr(Image, "Resampling"):
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        return

    class _Resampling:
        NEAREST = Image.NEAREST
        BOX = getattr(Image, "BOX", Image.NEAREST)
        BILINEAR = Image.BILINEAR
        HAMMING = getattr(Image, "HAMMING", Image.BILINEAR)
        BICUBIC = Image.BICUBIC
        LANCZOS = Image.LANCZOS

    Image.Resampling = _Resampling
    ImageFile.LOAD_TRUNCATED_IMAGES = True


def load_json_array(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as infile:
        for line_number, line in enumerate(infile, start=1):
            line = line.strip()
            if not line:
                continue
            yield line_number, json.loads(line)


def load_done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done_ids = set()
    with path.open("r", encoding="utf-8") as infile:
        for line in infile:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            sample_id = record.get("id")
            if isinstance(sample_id, str) and sample_id:
                done_ids.add(sample_id)
    return done_ids


def strip_image_placeholder(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("<image>\n"):
        return text[len("<image>\n") :]
    if text.startswith("<image>"):
        return text[len("<image>") :].lstrip("\n")
    return text


def build_qwen_messages(system_prompt: str, user_prompt: str, image_path: str, assistant_content: str | None = None):
    messages = []
    system_prompt = (system_prompt or "").strip()
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    user_text = strip_image_placeholder(user_prompt)
    user_content = [
        {"type": "image", "image": str(image_path)},
        {"type": "text", "text": user_text},
    ]
    messages.append({"role": "user", "content": user_content})

    if assistant_content is not None:
        messages.append({"role": "assistant", "content": assistant_content})

    return messages


def resize_image_if_needed(image, max_pixels: int = 0):
    from PIL import Image

    if not max_pixels or max_pixels <= 0:
        return image

    width, height = image.size
    pixel_count = width * height
    if pixel_count <= max_pixels:
        return image

    scale = math.sqrt(max_pixels / float(pixel_count))
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    return image.resize((new_width, new_height), Image.Resampling.BICUBIC)


def load_rgb_image(image_path: str | Path, max_pixels: int = 0):
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    with Image.open(image_path) as image:
        rgb_image = image.convert("RGB")
    return resize_image_if_needed(rgb_image, max_pixels=max_pixels)


def encode_image_to_data_url(image_path: str | Path) -> str:
    path = Path(image_path)
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def encode_processed_image_to_data_url(
    image_path: str | Path,
    max_pixels: int = 0,
    image_format: str = "PNG",
) -> str:
    image = load_rgb_image(image_path, max_pixels=max_pixels)
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    mime = f"image/{image_format.lower()}"
    return f"data:{mime};base64,{encoded}"


def resolve_local_image_path(
    image_path: str | Path,
    image_id: str | None = None,
    project_root: str | Path | None = None,
    extra_search_dirs: list[str | Path] | None = None,
) -> Path:
    root = Path(project_root).expanduser().resolve() if project_root else Path(__file__).resolve().parent
    raw_text = str(image_path or "").strip()
    search_dirs = list(extra_search_dirs or [])
    candidates: list[Path] = []

    if raw_text:
        raw_path = Path(raw_text).expanduser()
        if raw_path.exists():
            return raw_path.resolve()
        if not raw_path.is_absolute():
            candidates.append((root / raw_path).resolve())

        normalized_text = raw_text.replace("\\", "/")
        if "Metaphor/" in normalized_text:
            tail = normalized_text.split("Metaphor/", 1)[1]
            candidates.append((root / Path(*PurePosixPath(tail).parts)).resolve())

        if normalized_text.startswith("/data/jianghong/Metaphor/"):
            tail = normalized_text[len("/data/jianghong/Metaphor/") :]
            candidates.append((root / Path(*PurePosixPath(tail).parts)).resolve())

    filename = (image_id or Path(raw_text).name or "").strip()
    if filename:
        candidates.append((root / "data" / "Summarry_data" / "test_images" / filename).resolve())
        candidates.append((root / "data" / "Summarry_data" / "images" / filename).resolve())

    for search_dir in search_dirs:
        base_dir = Path(search_dir).expanduser()
        if not base_dir.is_absolute():
            base_dir = root / base_dir
        if filename:
            candidates.append((base_dir / filename).resolve())

    seen = set()
    unique_candidates = []
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        unique_candidates.append(candidate)

    for candidate in unique_candidates:
        if candidate.exists():
            return candidate

    searched = "\n".join(str(path) for path in unique_candidates) or "(no candidate paths)"
    raise FileNotFoundError(
        f"Could not resolve image path for image_id={image_id or 'UNKNOWN'} original_path={raw_text!r}.\n"
        f"Searched:\n{searched}"
    )


def ground_truth_to_eval_gt(ground_truth: dict) -> dict:
    is_metaphor = ground_truth["is_metaphor"]
    sentiment = ground_truth["sentiment"]
    return {
        "metaphor": METAPHOR_TO_EVAL[bool(is_metaphor)],
        "emotion": SENTIMENT_TO_EVAL[sentiment],
    }


def extract_response_text(response) -> str:
    output_text = getattr(response, "output_text", "")
    if output_text:
        return output_text.strip()

    output = getattr(response, "output", None)
    if not output:
        return ""

    chunks = []
    for item in output:
        if getattr(item, "type", None) != "message":
            continue
        for content in getattr(item, "content", []) or []:
            if getattr(content, "type", None) == "output_text":
                text = getattr(content, "text", "")
                if text:
                    chunks.append(text)
    return "\n".join(chunks).strip()


def extract_chat_completion_text(response) -> str:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""

    message = getattr(choices[0], "message", None)
    if message is None:
        return ""

    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()

    chunks = []
    for item in content or []:
        if isinstance(item, dict):
            item_type = item.get("type")
            if item_type in {"text", "output_text"} and item.get("text"):
                chunks.append(str(item["text"]))
            continue

        item_type = getattr(item, "type", None)
        if item_type in {"text", "output_text"}:
            text = getattr(item, "text", "")
            if text:
                chunks.append(text)

    return "\n".join(chunks).strip()


def disable_peft_bitsandbytes_dispatch():
    """Force PEFT to skip bitsandbytes-specific LoRA dispatch.

    Some environments have bitsandbytes installed, but do not have a working
    Triton/CUDA toolchain. In that case, plain LoRA is still fine; we just
    need PEFT to fall back to its default torch.nn.Linear path.
    """

    import peft.import_utils as peft_import_utils
    import peft.tuners.lora.model as lora_model

    peft_import_utils.is_bnb_available = lambda: False
    peft_import_utils.is_bnb_4bit_available = lambda: False
    lora_model.is_bnb_available = lambda: False
    lora_model.is_bnb_4bit_available = lambda: False
