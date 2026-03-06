import arxiv
from openai import OpenAI
import json
import csv

# 1. 配置 DeepSeek API
DEEPSEEK_API_KEY = "sk-ab611349ed2c4bce8497c0d23adeb611"
client = OpenAI(
    api_key=DEEPSEEK_API_KEY, 
    base_url="https://api.deepseek.com"
)

def fetch_arxiv_papers(query, max_results=100):
    """
    通过 arXiv API 搜索论文
    """
    print(f"🔍 正在从 arXiv 搜索关于 '{query}' 的论文...")
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )
    
    papers_data = []
    try:
        for result in search.results():
            papers_data.append({
                "title": result.title,
                "summary": result.summary.replace('\n', ' '),
                "url": result.entry_id,
                "date": result.published.strftime("%Y-%m-%d"),
                "authors": [author.name for author in result.authors]
            })
    except Exception as e:
        print(f"获取 arXiv 数据时出错: {e}")
        
    return papers_data

def save_papers_to_files(papers, json_file="arxiv_papers.json", csv_file="arxiv_papers.csv"):
    """
    将抓取的论文信息保存到本地文件
    """
    # 保存为 JSON
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(papers, f, ensure_ascii=False, indent=4)
    
    # 保存为 CSV
    if papers:
        keys = papers[0].keys()
        with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
            dict_writer = csv.DictWriter(f, fieldnames=keys)
            dict_writer.writeheader()
            dict_writer.writerows(papers)
    
    print(f"💾 原始数据已保存至: {json_file} 和 {csv_file}")

def summarize_with_deepseek(papers, limit=20):
    """
    调用 DeepSeek 模型汇总研究问题、方向和方法
    注意：如果论文过多(如100篇)，一次性输入会超出Token限制或导致模型分析质量下降。
    这里默认取前 limit 篇进行汇总。
    """
    if not papers:
        return "没有找到相关论文数据。"

    # 截取前 N 篇，避免超长文本
    selected_papers = papers[:limit]
    
    context = ""
    for i, p in enumerate(selected_papers):
        context += f"论文 {i+1}:\n【标题】: {p['title']}\n【摘要】: {p['summary']}\n\n"

    prompt = f"""
    你是一位人工智能领域的资深科学家。请根据以下提供的 {len(selected_papers)} 篇最新的 arXiv 论文摘要，
    进行深度分析并输出一份学术汇总报告。

    请严格按照以下格式汇报（使用中文）：
    
    ### 1. 核心研究问题
    (归纳这些论文共同关注的痛点或待解决的科学问题)
    
    ### 2. 主要研究方向
    (对论文进行分类，列出当前大模型领域的几个热门细分方向)
    
    ### 3. 核心研究方法与技术
    (总结论文中提到的创新算法、模型架构、数据处理或评估指标)

    ---
    以下是论文原始数据：
    {context}
    """

    print(f"🚀 正在调用 DeepSeek-V3 分析前 {len(selected_papers)} 篇论文...")
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "你是一个严谨的学术助理，擅长提炼复杂的 AI 论文信息。"},
                {"role": "user", "content": prompt}
            ],
            stream=False
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"调用 DeepSeek API 时出错: {e}"

def main():
    # 搜索关键词
    search_query = 'ti:"Large Language Model" OR abs:"LLM" OR abs:"Transformer"'
    
    # 1. 抓取论文 (设定 100 篇)
    papers = fetch_arxiv_papers(query=search_query, max_results=100)
    
    if papers:
        print(f"✅ 成功从 arXiv 获取 {len(papers)} 篇论文。")
        
        # 2. 【新增】保存抓取的信息到本地
        save_papers_to_files(papers)
        
        # 3. 调用 DeepSeek 进行汇总 (由于100篇太多，我们汇总前20篇最相关的)
        summary_report = summarize_with_deepseek(papers, limit=20)
        
        # 4. 打印并保存报告
        print("\n" + "="*60)
        print("📑 DeepSeek 大模型研究趋势分析报告 (基于前20篇)")
        print("="*60 + "\n")
        print(summary_report)
        
        with open("research_report.md", "w", encoding="utf-8") as f:
            f.write(summary_report)
        print(f"\n📝 总结报告已保存至: research_report.md")
        
    else:
        print("❌ 未搜寻到相关论文。")

if __name__ == "__main__":
    main()