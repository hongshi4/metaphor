#!/usr/bin/env python3

import argparse
import csv
import random
from collections import Counter
from pathlib import Path


def normalize_value(v: str) -> str:
    s = str(v or "").strip()
    return s if s else "<EMPTY>"


def is_empty_value(v: str) -> bool:
    return str(v or "").strip() == ""


def print_distribution(rows: list[dict], col: str) -> None:
    total = len(rows)
    counter = Counter(normalize_value(r.get(col, "")) for r in rows)
    print(f"{col} 分布（total={total}）:")
    for value, cnt in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
        ratio = cnt / total if total else 0.0
        print(f"  {value}: {cnt} ({ratio:.2%})")


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise RuntimeError(f"CSV表头为空: {path}")
        rows = list(reader)
    return list(reader.fieldnames), rows


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def split_rows(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    kept = []
    removed = []
    for row in rows:
        m = row.get("MetaphorOccurrence", "")
        s = row.get("Sentiment", "")
        if is_empty_value(m) or is_empty_value(s):
            reason_parts = []
            if is_empty_value(m):
                reason_parts.append("MetaphorOccurrence_EMPTY")
            if is_empty_value(s):
                reason_parts.append("Sentiment_EMPTY")
            removed_row = dict(row)
            removed_row["delete_reason"] = "|".join(reason_parts)
            removed.append(removed_row)
        else:
            kept.append(row)
    return kept, removed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", type=str, default="/data/jianghong/Metaphor/data/Summarry_data/AllData.csv")
    parser.add_argument("--output_path", type=str, default="")
    parser.add_argument("--deleted_log_path", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    csv_path = Path(args.csv_path).expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"找不到文件: {csv_path}")

    output_path = Path(args.output_path).expanduser().resolve() if args.output_path else csv_path
    deleted_log_path = (
        Path(args.deleted_log_path).expanduser().resolve()
        if args.deleted_log_path
        else output_path.with_name(f"{output_path.stem}.deleted_rows.csv")
    )
    fieldnames, rows = read_csv(csv_path)
    required = {"MetaphorOccurrence", "Sentiment"}
    missing = [c for c in required if c not in fieldnames]
    if missing:
        raise RuntimeError(f"缺少列: {missing}")

    kept_rows, removed_rows = split_rows(rows)
    removed_count = len(removed_rows)
    print(f"原始样本数: {len(rows)}")
    print(f"删除样本数: {removed_count}")
    print(f"保留样本数: {len(kept_rows)}")
    removed_fieldnames = list(fieldnames)
    if "delete_reason" not in removed_fieldnames:
        removed_fieldnames.append("delete_reason")
    write_csv(deleted_log_path, removed_fieldnames, removed_rows)
    print(f"删除样本记录: {deleted_log_path}")

    rng = random.Random(args.seed)
    rng.shuffle(kept_rows)

    if output_path == csv_path:
        tmp_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
        write_csv(tmp_path, fieldnames, kept_rows)
        tmp_path.replace(csv_path)
    else:
        write_csv(output_path, fieldnames, kept_rows)

    print_distribution(kept_rows, "MetaphorOccurrence")
    print_distribution(kept_rows, "Sentiment")

    print(f"已完成随机打乱: {output_path}")
    print(f"随机种子: {args.seed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
