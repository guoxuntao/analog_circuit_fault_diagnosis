import json
import time
import os
from scholarly import scholarly
from openai import OpenAI

# --- 配置区域 ---
DEEPSEEK_API_KEY = "sk-ab611349ed2c4bce8497c0d23adeb611"
client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")

SEARCH_KEYWORD = "large language model"
START_YEAR = 2023
END_YEAR = 2026
TOTAL_PAPERS_NEEDED = 400  # 假设你想获取150篇
BATCH_SIZE = 50            # 每50篇进行一次AI分析

REPORT_FILE = "DeepSeek_Batch_Research_Report_llm.md"
RAW_DATA_FILE = "scholar_raw_data_all_llm.json"

def append_to_report(content, batch_num):
    """将每一批次的分析结果追加到 Markdown 文件"""
    with open(REPORT_FILE, 'a', encoding='utf-8') as f:
        f.write(f"\n\n## 第 {batch_num} 批论文深度分析汇总\n")
        f.write(f"> 分析时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(content)
        f.write("\n\n---")
    print(f"✅ 第 {batch_num} 批分析结果已追加至 {REPORT_FILE}")

def analyze_batch_with_deepseek(data, batch_num):
    """调用 DeepSeek 分析单批次数据"""
    print(f"\n🚀 正在发送第 {batch_num} 批数据（{len(data)}篇）至 DeepSeek...")
    
    prompt_text = f"""你是一名资深大模型算法研究员。请分析以下第 {batch_num} 批大模型相关论文（2023-2026）。
    
    数据内容：
    {json.dumps(data, ensure_ascii=False)}

    任务要求：
    1. 提取核心研究方向、研究问题。
    2. 汇总技术亮点：这批论文中提到的最新算法或实验突破。
    3. 生成表格：[序号 | 论文标题 | 研究方向 | 关键技术 | 发表年份]。"""

    # 备份当前 Batch 的 Prompt
    with open(f"last_prompt_batch_{batch_num}.txt", "w", encoding="utf-8") as f:
        f.write(prompt_text)

    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "你是一位专注于大模型算法研究的学术助手，擅长精炼和归纳。"},
                {"role": "user", "content": prompt_text},
            ],
            max_tokens=3000,
            temperature=0.5
        )
        return response.choices[0].message.content
    except Exception as e:
        error_msg = f"❌ 第 {batch_num} 批分析失败: {e}"
        print(error_msg)
        return error_msg

def main():
    print(f"🔍 启动大规模检索：目标 {TOTAL_PAPERS_NEEDED} 篇，每 {BATCH_SIZE} 篇汇总一次。")
    
    # 初始化报告文件
    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write(f"# 大模型研究方向汇总 (2023-2026)\n")
        f.write(f"检索关键词: {SEARCH_KEYWORD}\n\n")

    search_query = scholarly.search_pubs(SEARCH_KEYWORD, year_low=START_YEAR, year_high=END_YEAR)
    
    all_raw_data = []
    current_batch = []
    batch_count = 0
    
    try:
        for i, pub in enumerate(search_query):
            if i >= TOTAL_PAPERS_NEEDED:
                break
            
            # 提取数据
            paper_info = {
                "idx": i + 1,
                "title": pub['bib'].get('title'),
                "abstract": pub['bib'].get('abstract', 'N/A'),
                "year": pub['bib'].get('pub_year')
            }
            current_batch.append(paper_info)
            all_raw_data.append(paper_info)
            
            print(f"📥 抓取中 [{i+1}/{TOTAL_PAPERS_NEEDED}]: {paper_info['title'][:40]}...")
            
            # 模拟真人行为，防止被封
            time.sleep(0.5)

            # --- 核心逻辑：达到 BATCH_SIZE 就进行一次 AI 分析 ---
            if len(current_batch) == BATCH_SIZE:
                batch_count += 1
                report_part = analyze_batch_with_deepseek(current_batch, batch_count)
                append_to_report(report_part, batch_count)
                current_batch = [] # 清空当前批次，准备下一批
                
    except Exception as e:
        print(f"⚠️ 流程异常中断: {e}")

    # 处理最后一批不足 BATCH_SIZE 的数据
    if current_batch:
        batch_count += 1
        report_part = analyze_batch_with_deepseek(current_batch, batch_count)
        append_to_report(report_part, batch_count)

    # 最终保存所有原始数据
    with open(RAW_DATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(all_raw_data, f, ensure_ascii=False, indent=4)
    
    print(f"\n✨ 全部任务完成！")
    print(f"📊 汇总报告见: {REPORT_FILE}")
    print(f"📦 原始数据备份见: {RAW_DATA_FILE}")

if __name__ == "__main__":
    main()