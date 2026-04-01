# 图片去重及数据整合脚本使用说明

## 功能概述

增强版 `deduplicate_images.py` 脚本包含以下功能：

1. **图片去重**：基于SHA256哈希值对多个目录中的图片进行去重
2. **统一命名**：将去重后的图片统一命名为 `XXXXX.jpg` 格式
3. **来源追踪**：生成 `image_sources.csv` 记录每张图片的来源信息
4. **数据整合**：生成 `AllData.csv` 整合所有数据源的标签信息

## 输出文件

### 1. image_sources.csv
包含以下列：
- `image_id`: 图片ID序号
- `output_filename`: 输出文件名（如：00001.jpg）
- `sha256`: 图片内容的SHA256哈希值
- `source_count`: 该图片在源目录中出现的次数
- `source_folders`: 来源文件夹路径（用`|`分隔）
- `source_paths`: 完整的来源文件路径（用`|`分隔）

### 2. AllData.csv
包含以下列：
- `Img_id`: 新的图片文件名（与output_filename对应）
- `Text`: 文本内容（如果有）
- `MetaphorOccurrence`: 隐喻出现标记
- `Target`: 目标概念
- `Source`: 源概念
- `Emotion`: 情感标签
- `Sentiment`: 情感倾向

## 数据源映射规则

脚本会根据图片的原始路径自动识别数据源，并从对应的CSV文件中提取标签信息：

| 数据源 | 原始路径 | 参考CSV文件 | 特殊处理 |
|--------|----------|-------------|----------|
| EmoMeta | `/data/EmoMeta/images/` | `DataAll_selected.csv` | 直接使用文件名匹配 |
| MultiCMET_ifs | `/data/MultiCMET/ifs_image/` | `ZH_ifs.csv` | Text列为空 |
| MultiCMET_pbs | `/data/MultiCMET/pbs_image/` | `ZH_pbs.csv` | Text列为空，忽略Pic_url列 |
| MultiMET_ads | `/data/MultiMET/ads/` | `ads_selected.csv` | 将`.0`转换为`.jpg`后匹配 |
| MultiMET_Facebook | `/data/MultiMET/Facebook_pic_solved/` | `Facebook_pic_selected.csv` | 将`.0`转换为`.jpg`后匹配 |
| MultiMET_Twitter | `/data/MultiMET/Twitter_pic_solved/` | `Twitter_pic_selected.csv` | 将`.0`转换为`.jpg`后匹配 |
| MultiMM_CN | `/data/MultiMM/imgs_CN/` | `CN.csv` | 直接使用文件名匹配 |
| MultiMM_EN | `/data/MultiMM/imgs_EN/` | `EN.csv` | 直接使用文件名匹配 |

## 多来源图片处理策略

当一张图片来源于多个文件夹时（即重复图片），脚本采用以下策略：

1. **优先级排序**：根据数据源是否包含`Text`列进行优先级排序，优先选择有`Text`列的数据源
2. **同级随机**：在同一优先级内部，随机选择一个数据源进行映射
3. **单次记录**：每个去重后的图片在AllData.csv中只生成一条记录

#### 优先级规则

- **高优先级 (0)**：包含`Text`列的数据源（如 EmoMeta, MultiMET, MultiMM）
- **低优先级 (1)**：不含`Text`列的数据源（如 MultiCMET）

这种处理方式保证了：
- 避免数据重复
- 保持数据分布的随机性
- 简化数据结构

例如：如果一张图片同时来自EmoMeta、MultiMM_CN和MultiMET_ads三个数据源，脚本会随机选择其中一个数据源的标签信息写入AllData.csv。

## 运行方法

```bash
# 使用默认参数运行
python3 deduplicate_images.py

# 自定义参数
python3 deduplicate_images.py \
    --source_dirs /path/to/dir1 /path/to/dir2 \
    --output_dir /path/to/output \
    --csv_path /path/to/image_sources.csv \
    --alldata_csv_path /path/to/AllData.csv
```

## 注意事项

1. **数据完整性**：确保所有相关的CSV文件都存在且格式正确
2. **文件命名**：输出的图片采用8位数字序号命名，确保足够的编号空间
3. **编码格式**：所有CSV文件使用UTF-8编码，包含BOM签名
4. **重复处理**：如果同一张图片在多个数据源中有不同的标签信息，脚本会**随机选择一个数据源**进行映射（通过随机打乱来源路径顺序实现）
5. **缺失数据**：如果找不到对应的标签信息，相应字段会留空

## 运行环境

- Python 3.6+
- 依赖库：标准库（csv, hashlib, shutil, pathlib, argparse, random）

## 测试验证

可以使用附带的测试脚本验证功能：
- `test_alldata_functionality.py`：测试数据加载和映射功能
- `test_random_selection.py`：测试随机选择功能