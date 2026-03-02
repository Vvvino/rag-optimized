#!/usr/bin/env python3
"""
RAG Pipeline - 命令行入口
"""
import os
import sys
import argparse
from dotenv import load_dotenv

from rag_pipeline import RAGPipeline
from config import RAGConfig


def setup_env():
    """加载环境变量"""
    load_dotenv()
    
    # 检查必要的 API Key
    if not os.getenv("OPENAI_API_KEY"):
        print("警告: 未设置 OPENAI_API_KEY 环境变量")
        print("如需 LLM 生成回答，请设置: export OPENAI_API_KEY='your-key'")
        print("(检索功能仍可正常使用)\n")


def main():
    parser = argparse.ArgumentParser(
        description="优化的 RAG Pipeline - PDF 问答系统"
    )
    
    parser.add_argument(
        "--pdf", "-p",
        required=True,
        help="PDF 文件路径"
    )
    
    parser.add_argument(
        "--query", "-q",
        required=True,
        help="查询问题"
    )
    
    parser.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="返回的结果数量 (默认: 10)"
    )
    
    parser.add_argument(
        "--use_hyde",
        action="store_true",
        help="启用 HyDE (Hypothetical Document Embeddings)"
    )
    
    parser.add_argument(
        "--use_rerank",
        action="store_true",
        default=True,
        help="启用 Rerank (默认开启)"
    )
    
    parser.add_argument(
        "--no_rerank",
        action="store_true",
        help="禁用 Rerank"
    )
    
    parser.add_argument(
        "--parser",
        choices=["marker", "pymupdf", "unstructured", "auto"],
        default="auto",
        help="PDF 解析器类型 (默认: auto)"
    )
    
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=512,
        help="文本块大小 (默认: 512)"
    )
    
    parser.add_argument(
        "--clear",
        action="store_true",
        help="清空已有向量数据库"
    )
    
    args = parser.parse_args()
    
    # 加载环境变量
    setup_env()
    
    # 检查 PDF 文件
    if not os.path.exists(args.pdf):
        print(f"错误: PDF 文件不存在: {args.pdf}")
        sys.exit(1)
    
    # 创建配置
    config = RAGConfig(
        USE_HYDE=args.use_hyde,
        USE_RERANK=not args.no_rerank,
        FINAL_TOP_K=args.top_k,
        CHUNK_SIZE=args.chunk_size
    )
    
    # 初始化 RAG Pipeline
    print("初始化 RAG Pipeline...")
    rag = RAGPipeline(config)
    
    # 清空数据库（如果需要）
    if args.clear:
        rag.embedding_manager.clear_collection()
    
    # 索引 PDF
    doc_id = rag.index_pdf(args.pdf)
    
    # 执行查询
    print("\n" + "="*50)
    print("执行查询")
    print("="*50)
    
    result = rag.query(args.query, use_hyde=args.use_hyde)
    
    # 输出结果
    print("\n" + "="*50)
    print("回答")
    print("="*50)
    print(result['answer'])
    
    print("\n" + "="*50)
    print("参考来源")
    print("="*50)
    
    for source in result['sources']:
        print(f"\n[{source['index']}] 相似度: {source['score']:.3f}")
        if 'section' in source:
            print(f"    章节: {source['section']}")
        if 'page' in source:
            print(f"    页码: {source['page']}")
        print(f"    内容: {source['text']}")
    
    print("\n" + "="*50)
    print("统计信息")
    print("="*50)
    stats = rag.get_stats()
    print(f"向量库中的文本块数量: {stats['total_chunks']}")
    
    return 0


def interactive_mode():
    """交互式模式"""
    setup_env()
    
    print("="*60)
    print("RAG Pipeline - 交互式模式")
    print("="*60)
    
    # 询问 PDF 路径
    pdf_path = input("\n请输入 PDF 文件路径: ").strip()
    
    if not os.path.exists(pdf_path):
        print(f"错误: 文件不存在: {pdf_path}")
        return 1
    
    # 初始化
    config = RAGConfig()
    rag = RAGPipeline(config)
    
    # 索引
    doc_id = rag.index_pdf(pdf_path)
    
    print("\n" + "="*60)
    print("索引完成！现在可以提问了 (输入 'quit' 退出)")
    print("="*60)
    
    while True:
        query = input("\n问题: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q', '退出']:
            break
        
        if not query:
            continue
        
        # 查询
        result = rag.query(query)
        
        print("\n" + "-"*60)
        print("回答:")
        print("-"*60)
        print(result['answer'])
        
        if result['sources']:
            print("\n" + "-"*60)
            print(f"参考来源 ({len(result['sources'])} 条):")
            print("-"*60)
            for source in result['sources'][:3]:  # 只显示前3条
                print(f"  [{source['index']}] {source['text']}")
    
    print("\n再见！")
    return 0


if __name__ == "__main__":
    # 如果没有参数，进入交互式模式
    if len(sys.argv) == 1:
        sys.exit(interactive_mode())
    else:
        sys.exit(main())
