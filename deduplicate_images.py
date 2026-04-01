#!/usr/bin/env python3

import argparse
import csv
import hashlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Any
from collections import defaultdict
import random

DEFAULT_SOURCE_DIRS = [
    Path(r"/data/jianghong/Metaphor/data/EmoMeta/images"),
    Path(r"/data/jianghong/Metaphor/data/MultiCMET/ifs_image"),
    Path(r"/data/jianghong/Metaphor/data/MultiCMET/pbs_image"),
    Path(r"/data/jianghong/Metaphor/data/MultiMET/ads"),
    Path(r"/data/jianghong/Metaphor/data/MultiMET/Facebook_pic_solved"),
    Path(r"/data/jianghong/Metaphor/data/MultiMET/Twitter_pic_solved"),
    Path(r"/data/jianghong/Metaphor/data/MultiMM/imgs_CN"),
    Path(r"/data/jianghong/Metaphor/data/MultiMM/imgs_EN"),
]
DEFAULT_OUTPUT_DIR = Path(r"/data/jianghong/Metaphor/data/Summarry_data/images")
DEFAULT_CSV_PATH = Path(r"/data/jianghong/Metaphor/data/Summarry_data/image_sources.csv")
ALLDATA_CSV_PATH = Path(r"/data/jianghong/Metaphor/data/Summarry_data/AllData.csv")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}

# 数据源CSV文件映射
DATA_SOURCE_CSVS = {
    "EmoMeta": Path(r"/data/jianghong/Metaphor/data/EmoMeta/DataAll_selected.csv"),
    "MultiCMET_ifs": Path(r"/data/jianghong/Metaphor/data/MultiCMET/ZH_ifs.csv"),
    "MultiCMET_pbs": Path(r"/data/jianghong/Metaphor/data/MultiCMET/ZH_pbs.csv"),
    "MultiMET_ads": Path(r"/data/jianghong/Metaphor/data/MultiMET/ads_selected.csv"),
    "MultiMET_Facebook": Path(r"/data/jianghong/Metaphor/data/MultiMET/Facebook_pic_selected.csv"),
    "MultiMET_Twitter": Path(r"/data/jianghong/Metaphor/data/MultiMET/Twitter_pic_selected.csv"),
    "MultiMM_CN": Path(r"/data/jianghong/Metaphor/data/MultiMM/CN.csv"),
    "MultiMM_EN": Path(r"/data/jianghong/Metaphor/data/MultiMM/EN.csv"),
}


@dataclass
class UniqueImageRecord:
    image_id: int
    sha256: str
    output_filename: str
    source_folders: set[str] = field(default_factory=set)
    source_paths: list[str] = field(default_factory=list)


def file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_csv_data(csv_path: Path) -> Dict[str, Dict[str, Any]]:
    """加载CSV文件数据，返回以Img_id为键的字典"""
    if not csv_path.exists():
        return {}
    
    data = {}
    with csv_path.open('r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = row.get('Img_id', '')
            if img_id:
                data[img_id] = row
    return data


def convert_img_id_for_matching(img_id: str, source_type: str) -> str:
    """根据不同的数据源类型转换Img_id用于匹配"""
    if source_type in ['MultiMET_ads', 'MultiMET_Facebook', 'MultiMET_Twitter']:
        # 将 .jpg 后缀转换为 .0 以匹配CSV中的格式
        if img_id.lower().endswith('.jpg'):
            return Path(img_id).stem + '.0'
    return img_id


def extract_original_filename_from_path(image_path: str) -> str:
    """从完整的图片路径中提取文件名"""
    return Path(image_path).name


def get_source_type_from_path(image_path: str) -> Optional[str]:
    """从图片路径判断数据源类型"""
    path_parts = Path(image_path).parts
    
    if 'EmoMeta' in path_parts and 'images' in path_parts:
        return 'EmoMeta'
    elif 'MultiCMET' in path_parts:
        if 'ifs_image' in path_parts:
            return 'MultiCMET_ifs'
        elif 'pbs_image' in path_parts:
            return 'MultiCMET_pbs'
    elif 'MultiMET' in path_parts:
        if 'ads' in path_parts:
            return 'MultiMET_ads'
        elif 'Facebook_pic_solved' in path_parts:
            return 'MultiMET_Facebook'
        elif 'Twitter_pic_solved' in path_parts:
            return 'MultiMET_Twitter'
    elif 'MultiMM' in path_parts:
        if 'imgs_CN' in path_parts:
            return 'MultiMM_CN'
        elif 'imgs_EN' in path_parts:
            return 'MultiMM_EN'
    
    return None


def map_data_to_standard_format(csv_row: Dict[str, Any], source_type: str) -> Dict[str, Any]:
    """将不同数据源的数据映射到标准格式"""
    standard_row = {
        'Text': '',
        'MetaphorOccurrence': '',
        'Target': '',
        'Source': '',
        'Sentiment': ''
    }
    
    if source_type == 'EmoMeta':
        standard_row['Text'] = csv_row.get('Text', '')
        standard_row['MetaphorOccurrence'] = csv_row.get('MetaphorOccurrence', '')
        standard_row['Target'] = csv_row.get('Target', '')
        standard_row['Source'] = csv_row.get('Source', '')
        standard_row['Sentiment'] = csv_row.get('Sentiment', '')
        
    elif source_type == 'MultiCMET_ifs':
        # 没有Text列
        standard_row['MetaphorOccurrence'] = csv_row.get('MetaphorOccurrence', '')
        standard_row['Target'] = csv_row.get('Target', '')
        standard_row['Source'] = csv_row.get('Source', '')
        standard_row['Sentiment'] = csv_row.get('Sentiment', '')
        
    elif source_type == 'MultiCMET_pbs':
        # 没有Text列，有Pic_url列（忽略）
        standard_row['MetaphorOccurrence'] = csv_row.get('MetaphorOccurrence', '')
        standard_row['Target'] = csv_row.get('Target', '')
        standard_row['Source'] = csv_row.get('Source', '')
        standard_row['Sentiment'] = csv_row.get('Sentiment', '')
        
    elif source_type in ['MultiMET_ads', 'MultiMET_Facebook', 'MultiMET_Twitter']:
        standard_row['Text'] = csv_row.get('Text', '')
        standard_row['MetaphorOccurrence'] = csv_row.get('MetaphorOccurrence', '')
        standard_row['Target'] = csv_row.get('Target', '')
        standard_row['Source'] = csv_row.get('Source', '')
        # 注意：这些文件中的Sentiment可能是字母（Z, P等）
        sentiment = csv_row.get('Sentiment', '')
        if sentiment and sentiment.strip() and sentiment.strip() in ['Z', 'P', 'N']:
            # 转换字母到数字（根据观察到的数据）
            sentiment_map = {'Z': '0', 'P': '1', 'N': '-1'}
            standard_row['Sentiment'] = sentiment_map.get(sentiment.strip(), sentiment)
        else:
            standard_row['Sentiment'] = sentiment
        
    elif source_type in ['MultiMM_CN', 'MultiMM_EN']:
        standard_row['Text'] = csv_row.get('Text', '')
        standard_row['MetaphorOccurrence'] = csv_row.get('MetaphorOccurrence', '')
        standard_row['Target'] = csv_row.get('Target', '')
        standard_row['Source'] = csv_row.get('Source', '')
        standard_row['Sentiment'] = csv_row.get('Sentiment', '')
    
    return standard_row

def prioritize_source_paths(source_paths: list[str]) -> list[str]:
    """对来源路径进行优先级排序：优先选择有Text列的数据源"""
    def get_path_priority(path: str) -> int:
        """返回路径的优先级，数字越小优先级越高"""
        # MultiCMET 数据源没有 'Text' 列，优先级最低
        if 'MultiCMET/ifs_image' in path or 'MultiCMET/pbs_image' in path:
            return 1  # 低优先级
        else:
            return 0  # 高优先级
    
    # 按优先级排序，同优先级内随机打乱
    priority_groups = defaultdict(list)
    for path in source_paths:
        priority = get_path_priority(path)
        priority_groups[priority].append(path)
    
    # 对每个优先级组内随机打乱
    for priority in priority_groups:
        random.shuffle(priority_groups[priority])
    
    # 按优先级顺序组合结果
    result = []
    for priority in sorted(priority_groups.keys()):
        result.extend(priority_groups[priority])
    
    return result

def generate_alldata_csv(image_sources_csv: Path, alldata_csv_path: Path) -> None:
    """根据image_sources.csv生成AllData.csv"""
    if not image_sources_csv.exists():
        print(f"错误：{image_sources_csv} 不存在")
        return
    
    # 加载所有数据源的CSV数据
    csv_data_cache = {}
    for source_name, csv_path in DATA_SOURCE_CSVS.items():
        if csv_path.exists():
            csv_data_cache[source_name] = load_csv_data(csv_path)
            print(f"加载 {source_name} 数据: {len(csv_data_cache[source_name])} 条记录")
        else:
            print(f"警告：{csv_path} 不存在")
            csv_data_cache[source_name] = {}
    
    alldata_records = []
    
    # 读取image_sources.csv
    with image_sources_csv.open('r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_id = row['image_id']
            output_filename = row['output_filename']
            source_paths = row['source_paths'].split('|') if row['source_paths'] else []
            
            if not source_paths:
                # 没有来源路径，创建空记录
                alldata_record = {
                    'Img_id': output_filename,
                    'Text': '',
                    'MetaphorOccurrence': '',
                    'Target': '',
                    'Source': '',
                    'Sentiment': '',
                    'Original_Source': 'Unknown',
                    'Original_Path': ''
                }
                alldata_records.append(alldata_record)
                continue
            
            # 路径优先级排序
            prioritized_paths = prioritize_source_paths(source_paths)
            
            # 按优先级顺序选择一个路径进行映射
            found_match = False
            for source_path in prioritized_paths:
                source_type = get_source_type_from_path(source_path)
                original_filename = extract_original_filename_from_path(source_path)
                
                if source_type and source_type in csv_data_cache:
                    # 转换文件名以匹配CSV中的Img_id格式
                    converted_filename = convert_img_id_for_matching(original_filename, source_type)
                    
                    # 查找匹配的数据
                    csv_row = csv_data_cache[source_type].get(converted_filename)
                    if csv_row:
                        mapped_data = map_data_to_standard_format(csv_row, source_type)
                        alldata_record = {
                            'Img_id': output_filename,  # 使用新的输出文件名
                            'Text': mapped_data['Text'],
                            'MetaphorOccurrence': mapped_data['MetaphorOccurrence'],
                            'Target': mapped_data['Target'],
                            'Source': mapped_data['Source'],
                            'Sentiment': mapped_data['Sentiment'],
                            'Original_Source': source_type,
                            'Original_Path': source_path
                        }
                        alldata_records.append(alldata_record)
                        found_match = True
                        break  # 找到一个匹配就跳出循环
            
            if not found_match:
                # 如果没有找到匹配的数据，随机选择一个路径创建空记录
                random_path = random.choice(source_paths)
                alldata_record = {
                    'Img_id': output_filename,
                    'Text': '',
                    'MetaphorOccurrence': '',
                    'Target': '',
                    'Source': '',
                    'Sentiment': '',
                    'Original_Source': 'Unknown',
                    'Original_Path': random_path
                }
                alldata_records.append(alldata_record)
    
    # 写入AllData.csv
    alldata_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with alldata_csv_path.open('w', encoding='utf-8-sig', newline='') as f:
        fieldnames = ['Img_id', 'Text', 'MetaphorOccurrence', 'Target', 'Source', 'Sentiment']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for record in alldata_records:
            # 只写入指定的列
            output_record = {k: record[k] for k in fieldnames}
            writer.writerow(output_record)
    
    print(f"AllData.csv 生成完成：{len(alldata_records)} 条记录")
    print(f"输出文件：{alldata_csv_path}")


def iter_image_files(root_dir: Path) -> list[Path]:
    files = [p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    files.sort(key=lambda p: str(p).lower())
    return files


def deduplicate_images(source_dirs: list[Path], output_dir: Path, csv_path: Path, alldata_csv_path: Path) -> None:
    resolved_sources = [d.resolve() for d in source_dirs]
    output_dir = output_dir.resolve()
    csv_path = csv_path.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    unique_by_hash: dict[str, UniqueImageRecord] = {}
    unique_index = 0
    total_images = 0
    skipped_missing_dirs: list[str] = []

    for source_dir in resolved_sources:
        if not source_dir.exists() or not source_dir.is_dir():
            skipped_missing_dirs.append(str(source_dir))
            continue

        image_files = iter_image_files(source_dir)
        for image_path in image_files:
            total_images += 1
            image_hash = file_sha256(image_path)
            source_folder = str(source_dir)

            if image_hash not in unique_by_hash:
                unique_index += 1
                suffix = image_path.suffix.lower() if image_path.suffix else ".img"
                output_filename = f"{unique_index:05d}{suffix}"
                output_path = output_dir / output_filename
                shutil.copy2(image_path, output_path)
                unique_by_hash[image_hash] = UniqueImageRecord(
                    image_id=unique_index,
                    sha256=image_hash,
                    output_filename=output_filename,
                )

            record = unique_by_hash[image_hash]
            record.source_folders.add(source_folder)
            record.source_paths.append(str(image_path))

    records = sorted(unique_by_hash.values(), key=lambda r: r.image_id)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_id",
                "output_filename",
                "sha256",
                "source_count",
                "source_folders",
                "source_paths",
            ],
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "image_id": record.image_id,
                    "output_filename": record.output_filename,
                    "sha256": record.sha256,
                    "source_count": len(record.source_paths),
                    "source_folders": "|".join(sorted(record.source_folders)),
                    "source_paths": "|".join(record.source_paths),
                }
            )

    duplicates = total_images - len(records)
    print(f"总图像数量: {total_images}")
    print(f"去重后图像数量: {len(records)}")
    print(f"移除重复数量: {duplicates}")
    print(f"去重图像输出目录: {output_dir}")
    print(f"来源映射CSV: {csv_path}")
    if skipped_missing_dirs:
        print("以下目录不存在，已跳过:")
        for p in skipped_missing_dirs:
            print(p)
    
    # 生成AllData.csv
    print("\n开始生成AllData.csv...")
    generate_alldata_csv(csv_path, alldata_csv_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="对多个目录内图像按内容去重，并输出来源映射CSV。")
    parser.add_argument(
        "--source_dirs",
        nargs="+",
        default=[str(p) for p in DEFAULT_SOURCE_DIRS],
        help="待去重的源图像目录列表",
    )
    parser.add_argument(
        "--output_dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="去重后图像输出目录",
    )
    parser.add_argument(
        "--csv_path",
        default=str(DEFAULT_CSV_PATH),
        help="来源映射CSV输出路径",
    )
    parser.add_argument(
        "--alldata_csv_path",
        default=str(ALLDATA_CSV_PATH),
        help="AllData CSV输出路径",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_dirs = [Path(p) for p in args.source_dirs]
    output_dir = Path(args.output_dir)
    csv_path = Path(args.csv_path)
    alldata_csv_path = Path(args.alldata_csv_path)
    deduplicate_images(source_dirs=source_dirs, output_dir=output_dir, csv_path=csv_path, alldata_csv_path=alldata_csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())