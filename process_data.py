import os
import csv
import base64
import json
import asyncio
from openai import AsyncOpenAI # 【变动1】引入异步客户端

# --- Configuration ---
CSV_FILE_PATH = "/data/jianghong/Metaphor/data/Summarry_data/test_images_data.csv"
IMAGE_DIR = "/data/jianghong/Metaphor/data/Summarry_data/test_images"
OUTPUT_FILE_PATH = "/data/jianghong/Metaphor/data/Summarry_data/test_CoT.jsonl"
API_KEY = os.environ.get("OPENAI_API_KEY") 

# 【核心配置】最大并发数与重试次数
CONCURRENCY_LIMIT = 5  # 根据你的 API 代理平台的速率限制调整（建议先设置 5-10）
MAX_RETRIES = 3        # 遇到错误时的最大重试次数

# --- Prompt Template ---
PROMPT_TEMPLATE = """
【角色设定】
你是一位精通认知语言学、多模态情感计算与隐喻分析的顶尖专家。目前我们正在构建一个高质量的“多模态隐喻与情感思维链（CoT）数据集”。
【任务目标】
我将为你提供一张图像、对应的文本，以及该样本的关键特征变量。
你需要生成一段逻辑严密、符合认知语言学理论的【思维链分析过程】。你的解释必须完美契合提供的特征变量，但在行文中必须伪装成你是正在进行“前向独立推理”。
【输出禁忌】
在生成 <think> 内容时，绝对禁止出现“基于 Ground Truth”、“根据真实标注”、“已知标注”、“正如给定的标签”、“根据提示”等暴露你提前知道答案的词汇。所有的论述必须像你自己自然推导出来的一样。禁止出现“元解释”。
【核心理论支持】
选择限制违反理论：隐喻的视觉发生，通常是因为画面中的某个具体事物（源域）出现在了不属于它的常规上下文中，替代了原本该出现的另一个具体事物（目标域）。
概念隐喻理论：核心是通过具体可感知的源域向抽象陌生的目标域进行系统性概念映射。
【输入信息】
图像输入：[IMAGE]
文本输入：{text}
【推理框架】
请严格在 <think> 标签内按以下步骤生成专业解释（语言需学术、精炼）：
Step 1: 内容理解：
Step 1.1 图像描述：客观描述画面核心元素。
Step 1.2 文本描述：客观描述文本字面内容。
Step 2: 情感基调预激：图文表层直观传达的情感倾向是什么？
Step 3: 隐喻主导模态锚定：判断该样本是图像主导、文本主导还是图文互补？
Step 4: 隐喻原理解释：
（注：当前样本的隐喻状态为 {gt_metaphor}）
如果是 True：请直接解释图文是如何打破常规语境形成跨域映射的。
如果是 False：请直接解释为何该图文仅停留在字面表达、陈述事实或常规修辞，没有形成隐喻。
Step 5: 映射与交互分析：
如果存在隐喻：请直接阐述源域（{gt_source}）的哪些特性被映射到了目标域（{gt_target}）上？这种映射是如何影响或强化图文的情感的？
如果不存在隐喻：跳过此步，或简述“无跨域映射，无需分析”。
Step 6: 主旨生成：提炼该图文组合想传达的核心信息。
Step 7: 情感推断：基于上述主旨和分析，论证为什么最终情感极性是 {gt_sentiment}。
【输出格式要求】
<think>
Step 1 - 内容理解：...
Step 2 - 情感基调预激：...
Step 3 - 隐喻主导模态锚定：...
Step 4 - 隐喻原理解释：...
Step 5 - 映射与交互分析：...
Step 6 - 主旨生成：...
Step 7 - 情感推断：...
</think>
<answer>
{{
"is_metaphor": {gt_metaphor_lower},
"sentiment": "{gt_sentiment}"
}}
</answer>
"""

# --- Helper Functions ---
def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def get_sentiment_string(sentiment_code):
    if sentiment_code == '1': return 'Positive'
    elif sentiment_code == '0': return 'Neutral'
    elif sentiment_code == '-1': return 'Negative'
    else: return 'Unknown'

def get_processed_ids(output_path):
    """【新增机制】读取已生成的文件，提取已处理的 image_id，实现断点续传"""
    processed_ids = set()
    if os.path.exists(output_path):
        with open(output_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                try:
                    data = json.loads(line)
                    if "image_id" in data:
                        processed_ids.add(data["image_id"])
                except:
                    continue
    return processed_ids

# --- Async Worker ---
async def process_single_sample(row, client, semaphore, file_lock, outfile):
    """异步处理单个样本的任务函数"""
    image_id = row['Img_id']
    
    # 获取信号量（控制最大并发数）
    async with semaphore:
        try:
            image_path = os.path.join(IMAGE_DIR, image_id)
            if not os.path.exists(image_path):
                print(f"[跳过] 找不到图片: {image_id}")
                return

            text = row['Text']
            is_metaphor = row['MetaphorOccurrence'] == '1'
            target = row['Target']
            source = row['Source']
            sentiment_code = row['Sentiment']
            sentiment = get_sentiment_string(sentiment_code)

            base64_image = encode_image(image_path)
            prompt = PROMPT_TEMPLATE.format(
                text=text,
                gt_metaphor=is_metaphor,
                gt_target=target,
                gt_source=source,
                gt_sentiment=sentiment,
                gt_metaphor_lower=str(is_metaphor).lower()
            )

            # 【新增机制】失败自动重试循环
            for attempt in range(MAX_RETRIES):
                try:
                    if attempt > 0:
                        print(f"[{image_id}] 正在进行第 {attempt+1} 次重试...")
                        
                    response = await client.chat.completions.create(
                        model="gpt-5.4", # 确保此名称是代理平台支持的合法模型名
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": prompt},
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": f"data:image/jpeg;base64,{base64_image}"
                                        },
                                    },
                                ],
                            }
                        ],
                        max_tokens=3000,
                        temperature=0.3 # 稍微降低温度以保证结构稳定性
                    )
                    
                    model_output = response.choices[0].message.content
                    result = {
                        "image_id": image_id,
                        "text": text,
                        "ground_truth": {
                            "is_metaphor": is_metaphor,
                            "target": target,
                            "source": source,
                            "sentiment": sentiment
                        },
                        "model_output": model_output
                    }

                    # 【新增机制】使用锁来安全地将结果写入文件（防止多个并发任务同时写入导致文本错乱）
                    async with file_lock:
                        outfile.write(json.dumps(result, ensure_ascii=False) + '\n')
                        outfile.flush()
                        
                    print(f"✅ [成功] 已处理并保存: {image_id}")
                    return  # 成功后直接退出重试循环
                    
                except Exception as api_err:
                    print(f"⚠️ [{image_id}] API 调用出错 (第 {attempt+1}/{MAX_RETRIES} 次): {api_err}")
                    if attempt < MAX_RETRIES - 1:
                        await asyncio.sleep(2 ** attempt) # 指数退避等待 (1s, 2s, 4s...)
                    else:
                        print(f"❌ [{image_id}] 超过最大重试次数，放弃处理。")

        except Exception as e:
            print(f"❌ [{image_id}] 处理发生严重错误: {e}")

# --- Main Async Orchestrator ---
async def main():
    if not API_KEY:
        print("Error: OPENAI_API_KEY environment variable not set.")
        return

    # 初始化异步客户端
    client = AsyncOpenAI(
        base_url="https://yunwu.ai/v1",
        api_key=API_KEY
    )
    
    # 限制并发量的信号量
    semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)
    # 保护文件写入的锁
    file_lock = asyncio.Lock()

    # 1. 获取已经处理过的样本 ID（断点续传）
    processed_ids = get_processed_ids(OUTPUT_FILE_PATH)
    if processed_ids:
        print(f"🔍 检测到已有进度，将跳过 {len(processed_ids)} 个已处理的样本。")

    tasks = []
    
    # 以追加模式 'a' 打开文件，这是断点续传的关键
    with open(CSV_FILE_PATH, mode='r', encoding='utf-8') as infile, \
         open(OUTPUT_FILE_PATH, mode='a', encoding='utf-8') as outfile:
        
        reader = csv.DictReader(infile)
        for row in reader:
            image_id = row['Img_id']
            # 如果已经处理过，直接跳过
            if image_id in processed_ids:
                continue
                
            # 将任务加入事件循环的待办列表
            task = asyncio.create_task(
                process_single_sample(row, client, semaphore, file_lock, outfile)
            )
            tasks.append(task)

        if not tasks:
            print("🎉 所有数据均已处理完毕！")
            return

        print(f"🚀 开始异步批量处理剩余的 {len(tasks)} 个样本...")
        print(f"⚙️ 当前并发数限制: {CONCURRENCY_LIMIT}")
        
        # 并发执行所有任务
        await asyncio.gather(*tasks)

    print("\n✅ 批量处理任务全部执行完毕！")

if __name__ == "__main__":
    # 启动异步事件循环
    asyncio.run(main())