#!/usr/bin/env python3

import argparse
import csv
import re
import sys
from pathlib import Path


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^\w\-\.]+", "_", name, flags=re.UNICODE).strip("._")
    return cleaned or "sheet"


def _write_csv_with_pandas(
    xlsx_path: Path,
    output_path: Path | None,
    out_dir: Path | None,
    sheet: str | None,
    all_sheets: bool,
    encoding: str,
    delimiter: str,
) -> list[Path]:
    import pandas as pd

    written: list[Path] = []

    if all_sheets:
        sheets = pd.read_excel(xlsx_path, sheet_name=None, engine="openpyxl")
        target_dir = out_dir if out_dir is not None else xlsx_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        for sheet_name, df in sheets.items():
            out_name = f"{xlsx_path.stem}__{_safe_filename(str(sheet_name))}.csv"
            out_path = target_dir / out_name
            df.to_csv(out_path, index=False, encoding=encoding, sep=delimiter, quoting=csv.QUOTE_MINIMAL)
            written.append(out_path)
        return written

    sheet_arg: str | int = 0
    if sheet is not None:
        try:
            sheet_arg = int(sheet)
        except ValueError:
            sheet_arg = sheet

    df = pd.read_excel(xlsx_path, sheet_name=sheet_arg, engine="openpyxl")
    if output_path is None:
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            output_path = out_dir / f"{xlsx_path.stem}.csv"
        else:
            output_path = xlsx_path.with_suffix(".csv")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding=encoding, sep=delimiter, quoting=csv.QUOTE_MINIMAL)
    written.append(output_path)
    return written


def _write_csv_with_openpyxl(
    xlsx_path: Path,
    output_path: Path | None,
    out_dir: Path | None,
    sheet: str | None,
    all_sheets: bool,
    encoding: str,
    delimiter: str,
) -> list[Path]:
    import openpyxl

    wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
    written: list[Path] = []

    def write_one(ws, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding=encoding, newline="") as f:
            writer = csv.writer(f, delimiter=delimiter, quoting=csv.QUOTE_MINIMAL)
            for row in ws.iter_rows(values_only=True):
                writer.writerow(["" if v is None else v for v in row])

    if all_sheets:
        target_dir = out_dir if out_dir is not None else xlsx_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        for ws in wb.worksheets:
            out_name = f"{xlsx_path.stem}__{_safe_filename(ws.title)}.csv"
            out_path = target_dir / out_name
            write_one(ws, out_path)
            written.append(out_path)
        return written

    if sheet is None:
        ws = wb.worksheets[0]
    else:
        if sheet in wb.sheetnames:
            ws = wb[sheet]
        else:
            try:
                ws = wb.worksheets[int(sheet)]
            except Exception as e:
                raise ValueError(f"sheet 不存在：{sheet}") from e

    if output_path is None:
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            output_path = out_dir / f"{xlsx_path.stem}.csv"
        else:
            output_path = xlsx_path.with_suffix(".csv")

    write_one(ws, output_path)
    written.append(output_path)
    return written


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if len(argv) >= 2 and argv[0].lower() == "xlsx":
        argv = argv[1:]

    parser = argparse.ArgumentParser(description="将 xlsx 文件转换为 csv。")
    parser.add_argument("xlsx", type=str, help="输入 xlsx 文件路径")
    parser.add_argument("-o", "--output", type=str, default=None, help="输出 csv 路径（仅单 sheet 模式）")
    parser.add_argument("--out_dir", type=str, default=None, help="输出目录（默认：与 xlsx 同目录）")
    parser.add_argument("--sheet", type=str, default=None, help="工作表名或索引（0-based），默认第一个")
    parser.add_argument("--all_sheets", action="store_true", help="导出所有工作表为多个 csv")
    parser.add_argument("--encoding", type=str, default="utf-8-sig", help="输出编码（默认：utf-8-sig）")
    parser.add_argument("--delimiter", type=str, default=",", help="分隔符（默认：,）")
    parser.add_argument("--engine", type=str, choices=["pandas", "openpyxl"], default="pandas", help="解析引擎")
    args = parser.parse_args(argv)

    xlsx_path = Path(args.xlsx).expanduser().resolve()
    if not xlsx_path.exists() or not xlsx_path.is_file():
        raise FileNotFoundError(f"找不到 xlsx 文件：{xlsx_path}")

    output_path = Path(args.output).expanduser().resolve() if args.output else None
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else None

    if args.all_sheets and args.output:
        raise ValueError("使用 --all_sheets 时不要同时指定 --output；请改用 --out_dir。")

    if len(args.delimiter) != 1:
        raise ValueError("--delimiter 必须是单个字符。")

    try:
        if args.engine == "pandas":
            written = _write_csv_with_pandas(
                xlsx_path=xlsx_path,
                output_path=output_path,
                out_dir=out_dir,
                sheet=args.sheet,
                all_sheets=args.all_sheets,
                encoding=args.encoding,
                delimiter=args.delimiter,
            )
        else:
            written = _write_csv_with_openpyxl(
                xlsx_path=xlsx_path,
                output_path=output_path,
                out_dir=out_dir,
                sheet=args.sheet,
                all_sheets=args.all_sheets,
                encoding=args.encoding,
                delimiter=args.delimiter,
            )
    except ModuleNotFoundError:
        if args.engine == "pandas":
            written = _write_csv_with_openpyxl(
                xlsx_path=xlsx_path,
                output_path=output_path,
                out_dir=out_dir,
                sheet=args.sheet,
                all_sheets=args.all_sheets,
                encoding=args.encoding,
                delimiter=args.delimiter,
            )
        else:
            raise

    for p in written:
        print(str(p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
