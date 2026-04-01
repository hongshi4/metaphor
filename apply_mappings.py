#!/usr/bin/env python3

import csv
import os

# 定义文件路径和映射规则
TASKS = [
    {
        "files": [
            "/data/jianghong/Metaphor/data/MultiCMET/ZH_ifs.csv",
            "/data/jianghong/Metaphor/data/MultiCMET/ZH_pbs.csv"
        ],
        "mappings": {
            "Target": {
                '1': 'relation', '2': 'communication', '3': 'attribute', '4': 'psychological_feature',
                '5': 'person', '6': 'plant', '7': 'animal', '8': 'process', '9': 'event',
                '10': 'substance', '11': 'natural_object', '12': 'artifact', '13': 'location'
            },
            "Source": {
                '1': 'relation', '2': 'communication', '3': 'attribute', '4': 'psychological_feature',
                '5': 'person', '6': 'plant', '7': 'animal', '8': 'process', '9': 'event',
                '10': 'substance', '11': 'natural_object', '12': 'artifact', '13': 'location'
            }
        }
    },
    {
        "files": ["/data/jianghong/Metaphor/data/MultiMET/ads_selected.csv"],
        "mappings": {
            "Sentiment": {'Z': '0', 'P': '1', 'N': '-1'}
        }
    },
    {
        "files": [
            "/data/jianghong/Metaphor/data/MultiMET/Facebook_pic_selected.csv",
            "/data/jianghong/Metaphor/data/MultiMET/Twitter_pic_selected.csv"
        ],
        "mappings": {
            "Sentiment": {'1': '-1', '2': '-1', '3': '0', '4': '1', '5': '1'}
        }
    }
]

def process_csv_file(filepath, column_mappings):
    """读取CSV文件，应用映射规则，并写回原文件。"""
    temp_filepath = filepath + ".tmp"
    try:
        with open(filepath, 'r', newline='', encoding='utf-8') as infile, \
             open(temp_filepath, 'w', newline='', encoding='utf-8') as outfile:
            
            reader = csv.reader(infile)
            writer = csv.writer(outfile)
            
            header = next(reader)
            writer.writerow(header)
            
            # 获取需要映射的列的索引
            col_indices = {col: header.index(col) for col in column_mappings if col in header}
            if not col_indices:
                print(f"警告: 在 {os.path.basename(filepath)} 中没有找到要映射的列，跳过此文件。")
                # 如果没有列匹配，直接复制剩余内容
                for row in reader:
                    writer.writerow(row)
                return

            for row in reader:
                for col_name, index in col_indices.items():
                    # 检查索引是否在行范围内
                    if index < len(row):
                        original_value = row[index]
                        mapping = column_mappings[col_name]
                        # 如果值在映射中，则替换
                        if original_value in mapping:
                            row[index] = mapping[original_value]
                writer.writerow(row)

        # 用修改后的文件替换原始文件
        os.replace(temp_filepath, filepath)
        print(f"成功处理文件: {os.path.basename(filepath)}")

    except FileNotFoundError:
        print(f"错误: 文件未找到 {filepath}")
    except Exception as e:
        print(f"处理文件 {filepath} 时发生错误: {e}")
    finally:
        # 确保临时文件被删除
        if os.path.exists(temp_filepath):
            os.remove(temp_filepath)

def main():
    """执行所有定义的转换任务。"""
    for task in TASKS:
        for file_path in task["files"]:
            process_csv_file(file_path, task["mappings"])

if __name__ == "__main__":
    main()
