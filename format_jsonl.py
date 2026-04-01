import json

# ********** 只需修改这两个路径 **********
input_file = "/data/jianghong/Metaphor/data/Summarry_data/test_CoT_full.jsonl"    # 你的输入文件
output_file = "/data/jianghong/Metaphor/data/Summarry_data/format_test_CoT_full.jsonl"  # 输出文件
# **************************************

with open(input_file, "r", encoding="utf-8") as f_in, \
     open(output_file, "w", encoding="utf-8") as f_out:

    # 一次性读取整个文件内容
    raw_content = f_in.read()
    
    decoder = json.JSONDecoder()
    pos = 0  # 当前解析的字符指针
    idx = 0  # 样本计数器
    
    while pos < len(raw_content):
        # 跳过前导的空白字符
        while pos < len(raw_content) and raw_content[pos].isspace():
            pos += 1
            
        if pos >= len(raw_content):
            break
            
        try:
            # raw_decode 会从 pos 位置精确提取一个完整的 JSON 对象
            # 返回提取出的字典 data，以及对象结束的索引 end_pos
            data, end_pos = decoder.raw_decode(raw_content, pos)
            
            # ------ 格式化写入逻辑 ------
            model_output = data.pop("model_output", "没有找到模型输出内容")
            
            f_out.write("=" * 80 + "\n")
            # f_out.write(f"[样本 {idx+1}] 基础标签信息:\n")
            f_out.write(json.dumps(data, indent=2, ensure_ascii=False))
            f_out.write("\n\n")
            
            f_out.write("[模型输出清晰排版]:\n")
            if isinstance(model_output, str):
                # 将文本中字面的 "\n" 替换为真实的换行
                pretty_output = model_output.replace("\\n", "\n")
            else:
                pretty_output = str(model_output)
                
            f_out.write(pretty_output)
            f_out.write("\n\n")
            # ---------------------------
            
            idx += 1
            
            # 【核心修复】：将指针移动到下一个 '{' 所在的位置
            # 这能完美跳过 JSON 对象之间的 } \n { 或者 }{ 粘连
            pos = end_pos
            while pos < len(raw_content) and raw_content[pos] != '{':
                pos += 1
                
        except json.JSONDecodeError as e:
            f_out.write(f"⚠️ 在文件字符位置 {pos} 附近解析彻底失败：{str(e)}\n\n")
            break
        except Exception as e:
            f_out.write(f"⚠️ 发生未知错误：{str(e)}\n\n")
            break

print(f"✅ 格式化完成！成功抢救并解析了 {idx} 个样本，已保存到：{output_file}")