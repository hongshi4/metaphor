import argparse
import concurrent.futures
import csv
import os
import re
import time
import urllib.error
import urllib.request
from typing import List, Optional, Tuple


INVALID_FILENAME_CHARS_RE = re.compile(r'[\\/:*?"<>|]+')


def sanitize_filename(name: str) -> str:
    name = str(name).strip()
    name = INVALID_FILENAME_CHARS_RE.sub("_", name)
    name = name.strip(" .")
    return name


def normalize_pic_id(pic_id: str) -> str:
    safe_id = sanitize_filename(pic_id)
    if safe_id.lower().endswith(".jpg"):
        safe_id = safe_id[:-4]
    safe_id = safe_id.strip(" .")
    return safe_id


def download_one(img_id: str, url: str, out_dir: str, timeout: int, retries: int) -> Tuple[bool, str]:
    if not url or not str(url).strip():
        return False, "empty_url"

    safe_id = normalize_pic_id(img_id)
    if not safe_id:
        safe_id = "unknown"

    last_error: Optional[str] = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                str(url).strip(),
                headers={
                    "User-Agent": "Mozilla/5.0",
                    "Accept": "image/*,*/*;q=0.8",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                out_path = os.path.join(out_dir, f"{safe_id}.jpg")

                if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                    return True, "skipped_exists"

                tmp_path = out_path + ".part"
                with open(tmp_path, "wb") as f:
                    while True:
                        chunk = resp.read(1024 * 64)
                        if not chunk:
                            break
                        f.write(chunk)

                if os.path.getsize(tmp_path) == 0:
                    os.remove(tmp_path)
                    return False, "empty_file"

                os.replace(tmp_path, out_path)
                return True, "downloaded"
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            last_error = f"{type(e).__name__}: {e}"
            if attempt < retries:
                time.sleep(min(5.0, 0.5 * (2**attempt)))
                continue
            return False, last_error
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"

    return False, last_error or "unknown_error"


def read_csv_rows(csv_path: str) -> List[Tuple[str, str]]:
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return []

        field_map = {str(name).strip(): name for name in reader.fieldnames if name is not None}
        if "Pic_id" not in field_map or "Pic_url" not in field_map:
            raise RuntimeError(f"未找到列名 Pic_id/Pic_url，实际表头为：{list(field_map.keys())}")

        id_key = field_map["Pic_id"]
        url_key = field_map["Pic_url"]

        out: List[Tuple[str, str]] = []
        for row in reader:
            pic_id = "" if row.get(id_key) is None else str(row.get(id_key)).strip()
            pic_url = "" if row.get(url_key) is None else str(row.get(url_key)).strip()
            if not pic_id or not pic_url:
                continue
            out.append((pic_id, pic_url))
        return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=r"E:\jh\utils\MultiCMET\ZH_pbs.csv")
    parser.add_argument("--excel", dest="csv", default=argparse.SUPPRESS)
    parser.add_argument("--out", default=r"E:\jh\utils\MultiCMET\image")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=6900)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()

    if args.start <= 0 or args.end <= 0 or args.end < args.start:
        raise SystemExit("start/end 参数不合法")

    os.makedirs(args.out, exist_ok=True)

    if not args.csv:
        raise SystemExit("请提供 --csv 参数")

    pairs = read_csv_rows(args.csv)
    if not pairs:
        print("CSV 没有可用数据行")
        return 0

    total_rows = len(pairs)
    start_i = max(1, args.start)
    end_i = min(args.end, total_rows)
    selected = [(i, pairs[i - 1][0], pairs[i - 1][1]) for i in range(start_i, end_i + 1)]

    ok = 0
    skipped = 0
    failed = 0
    failed_img_ids: List[str] = []

    def _task(item: tuple[int, str, str]) -> Tuple[int, str, bool, str]:
        i, img_id, img_url = item
        success, msg = download_one(img_id, img_url, args.out, args.timeout, args.retries)
        return i, img_id, success, msg

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futures = [ex.submit(_task, it) for it in selected]
        for fut in concurrent.futures.as_completed(futures):
            i, img_id, success, msg = fut.result()
            if success and msg == "skipped_exists":
                skipped += 1
            elif success:
                ok += 1
            else:
                failed += 1
                failed_img_ids.append(img_id)
            if (ok + skipped + failed) % 50 == 0 or (ok + skipped + failed) == len(selected):
                print(f"[{ok + skipped + failed}/{len(selected)}] ok={ok} skipped={skipped} failed={failed}")

    print(f"完成：ok={ok} skipped={skipped} failed={failed} 输出目录：{args.out}")
    if failed_img_ids:
        print("下载失败的 Pic_id：")
        for v in failed_img_ids:
            print(v)
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
