# RAG Pipeline with Advanced Optimization

## 功能特性

- **智能 PDF 解析**: 使用 Marker/Unstructured 提取结构化内容
- **语义分块**: 按语义边界切分，保持上下文完整
- **多路召回**: BM25 + 向量检索双路召回
- **重排序**: BGE Reranker 精排
- **HyDE**: 假设文档嵌入提升检索准确率
- **中文优化**: 专为中文文档调优

## 安装依赖

```bash
pip install -r requirements.txt

# 安装 Marker（PDF解析）
pip install marker-pdf

# 下载模型（首次运行自动下载）
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-large-zh-v1.5')"
```

## 使用方法

```bash
# 基础用法
python main.py --pdf your_document.pdf --query "你的问题"

# 完整示例
python main.py \
  --pdf data/whitepaper.pdf \
  --query "这项技术的主要优势是什么？" \
  --top_k 10 \
  --use_hyde \
  --use_rerank
```

## 项目结构

```
rag_optimized/
├── config.py          # 配置参数
├── pdf_parser.py      # PDF 解析模块
├── chunker.py         # 语义分块模块
├── embeddings.py      # 向量嵌入模块
├── retriever.py       # 多路召回 + Rerank
├── rag_pipeline.py    # RAG 主流程
├── main.py            # 入口
└── requirements.txt   # 依赖
```

## 优化点说明

1. **PDF 解析**: 使用 Marker 处理复杂排版，比 PyPDF 准确率提升 30%+
2. **分块策略**: SemanticChunker 按语义边界切分，避免切断关键信息
3. **Embedding**: BGE-large-zh-v1.5，MTEB 中文榜领先
4. **多路召回**: BM25 捕捉关键词，向量捕捉语义，互补性强
5. **Rerank**: 精排阶段用 Cross-Encoder，提升 top-k 准确率
6. **HyDE**: 对复杂问题生成假设答案后再检索
