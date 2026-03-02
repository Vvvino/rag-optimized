"""
RAG 核心逻辑 - 适配 Web 版本
"""
import os
import sys
import uuid
import hashlib
from typing import List, Dict, Optional

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rag_core_modules import (
    RAGConfig, get_default_device,
    PDFParser, DocumentSection,
    Chunker, TextChunk,
    EmbeddingManager,
    HybridRetriever,
    HyDEGenerator
)


class RAGPipeline:
    """Web 版 RAG Pipeline"""
    
    def __init__(self, use_hyde: bool = True, use_rerank: bool = True):
        self.config = RAGConfig()
        self.config.USE_HYDE = use_hyde
        self.config.USE_RERANK = use_rerank
        
        # 强制使用 CPU（服务器环境）
        self.config.EMBEDDING_DEVICE = get_default_device()
        
        # 初始化组件
        from rag_core_modules import get_parser, get_chunker
        
        self.pdf_parser = get_parser("pymupdf")
        self.chunker = get_chunker(
            "recursive",
            chunk_size=self.config.CHUNK_SIZE,
            chunk_overlap=self.config.CHUNK_OVERLAP
        )
        self.embedding_manager = EmbeddingManager(self.config)
        self.retriever = HybridRetriever(self.embedding_manager, self.config)
        self.hyde_generator = HyDEGenerator(self.config)
        
        # 跟踪已索引的文件
        self.indexed_files = set()
    
    def index_pdf(self, pdf_path: str, doc_id: Optional[str] = None) -> str:
        """索引单个 PDF"""
        import fitz  # PyMuPDF
        
        print(f"\n索引 PDF: {pdf_path}")
        
        # 解析 PDF
        sections = self.pdf_parser.parse(pdf_path)
        print(f"  解析完成，共 {len(sections)} 个段落")
        
        # 分块
        chunks = self.chunker.chunk(sections)
        print(f"  分块完成，共 {len(chunks)} 个文本块")
        
        # 添加到向量库
        doc_id = self.embedding_manager.add_chunks(chunks, doc_id)
        
        # 构建 BM25 索引
        chunks_data = [
            {'text': chunk.text, 'id': f"{doc_id}_{i}"}
            for i, chunk in enumerate(chunks)
        ]
        self.retriever.build_bm25_index(chunks_data)
        
        self.indexed_files.add(doc_id)
        print(f"  索引完成! 文档 ID: {doc_id}")
        
        return doc_id
    
    def query(self, query_text: str, use_hyde: Optional[bool] = None) -> Dict:
        """查询"""
        do_hyde = use_hyde if use_hyde is not None else self.config.USE_HYDE
        
        # 检索
        search_query = query_text
        if do_hyde:
            hypothetical_doc = self.hyde_generator.generate(query_text)
            if hypothetical_doc:
                search_query = f"{query_text} {hypothetical_doc}"
        
        contexts = self.retriever.retrieve(search_query)
        
        if not contexts:
            return {
                'answer': "未在文档中找到相关信息。",
                'sources': []
            }
        
        # 生成回答
        answer = self._generate_answer(query_text, contexts)
        
        return {
            'answer': answer,
            'sources': self._format_sources(contexts)
        }
    
    def _generate_answer(self, query: str, contexts: List[Dict]) -> str:
        """生成回答"""
        context_texts = []
        for i, ctx in enumerate(contexts, 1):
            text = ctx['text']
            context_texts.append(f"[文档 {i}]\n{text}")
        
        context_str = "\n\n".join(context_texts)
        prompt = self.config.ANSWER_PROMPT_TEMPLATE.format(
            context=context_str,
            query=query
        )
        
        # 调用 LLM
        if self.config.LLM_API_KEY:
            try:
                from openai import OpenAI
                client = OpenAI(
                    api_key=self.config.LLM_API_KEY,
                    base_url=self.config.LLM_BASE_URL
                )
                
                response = client.chat.completions.create(
                    model=self.config.LLM_MODEL,
                    messages=[
                        {"role": "system", "content": "你是一个专业的助手，基于提供的文档内容回答问题。"},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.config.LLM_TEMPERATURE
                )
                
                return response.choices[0].message.content.strip()
            
            except Exception as e:
                print(f"LLM 调用失败: {e}")
                return f"[生成回答时出错，以下为检索结果]\n\n{context_str}"
        
        return f"[未配置 LLM，以下为检索结果]\n\n{context_str}"
    
    def _format_sources(self, contexts: List[Dict]) -> List[Dict]:
        """格式化来源"""
        sources = []
        for i, ctx in enumerate(contexts, 1):
            source = {
                'index': i,
                'text': ctx['text'][:300] + "..." if len(ctx['text']) > 300 else ctx['text'],
                'score': ctx.get('rerank_score') or ctx.get('rrf_score', 0)
            }
            
            if 'metadata' in ctx:
                meta = ctx['metadata']
                if meta.get('section_title'):
                    source['section'] = meta['section_title']
                if meta.get('page_number'):
                    source['page'] = meta['page_number']
            
            sources.append(source)
        
        return sources
    
    def clear_collection(self):
        """清空向量库"""
        try:
            self.embedding_manager.clear_collection()
            self.indexed_files.clear()
        except Exception as e:
            print(f"清空向量库失败: {e}")
