"""
RAG Pipeline - 主流程
"""
import os
from typing import List, Dict, Optional
import openai
from openai import OpenAI

from config import RAGConfig, DEFAULT_CONFIG
from pdf_parser import get_parser, DocumentSection
from chunker import get_chunker, TextChunk
from embeddings import EmbeddingManager
from retriever import HybridRetriever


class HyDEGenerator:
    """
    HyDE (Hypothetical Document Embeddings) 生成器
    为查询生成假设回答，用于提升检索效果
    """
    
    def __init__(self, config: RAGConfig):
        self.config = config
        self.client = None
        
        if config.LLM_API_KEY:
            client_kwargs = {"api_key": config.LLM_API_KEY}
            if config.LLM_BASE_URL:
                client_kwargs["base_url"] = config.LLM_BASE_URL
            self.client = OpenAI(**client_kwargs)
    
    def generate(self, query: str) -> Optional[str]:
        """
        生成假设文档
        
        Args:
            query: 原始查询
        
        Returns:
            假设文档文本，或 None（如果未配置 LLM）
        """
        if self.client is None:
            return None
        
        prompt = self.config.HYDE_PROMPT_TEMPLATE.format(query=query)
        
        try:
            response = self.client.chat.completions.create(
                model=self.config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个有帮助的助手。请生成一个简洁但信息丰富的假设文档。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.config.LLM_TEMPERATURE,
                max_tokens=500
            )
            
            hypothetical_doc = response.choices[0].message.content.strip()
            print(f"  HyDE 生成: {hypothetical_doc[:100]}...")
            return hypothetical_doc
            
        except Exception as e:
            print(f"  HyDE 生成失败: {e}")
            return None


class RAGPipeline:
    """
    RAG Pipeline 主类
    
    使用示例:
        rag = RAGPipeline()
        rag.index_pdf("document.pdf")
        result = rag.query("问题")
    """
    
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or DEFAULT_CONFIG
        
        # 初始化组件
        self.pdf_parser = get_parser("auto")
        self.chunker = get_chunker(
            "recursive",
            chunk_size=self.config.CHUNK_SIZE,
            chunk_overlap=self.config.CHUNK_OVERLAP
        )
        self.embedding_manager = EmbeddingManager(self.config)
        self.retriever = HybridRetriever(self.embedding_manager, self.config)
        self.hyde_generator = HyDEGenerator(self.config)
        
        # LLM 客户端
        self.llm_client = None
        if self.config.LLM_API_KEY:
            client_kwargs = {"api_key": self.config.LLM_API_KEY}
            if self.config.LLM_BASE_URL:
                client_kwargs["base_url"] = self.config.LLM_BASE_URL
            self.llm_client = OpenAI(**client_kwargs)
    
    def index_pdf(self, pdf_path: str, doc_id: Optional[str] = None) -> str:
        """
        索引 PDF 文档
        
        Args:
            pdf_path: PDF 文件路径
            doc_id: 文档 ID（可选）
        
        Returns:
            文档 ID
        """
        print(f"\n{'='*50}")
        print(f"索引 PDF: {pdf_path}")
        print(f"{'='*50}")
        
        # 1. 解析 PDF
        print("\n1. 解析 PDF...")
        sections: List[DocumentSection] = self.pdf_parser.parse(pdf_path)
        print(f"   解析完成，共 {len(sections)} 个段落")
        
        # 2. 分块
        print(f"\n2. 文本分块 (策略: recursive)...")
        chunks: List[TextChunk] = self.chunker.chunk(sections)
        print(f"   分块完成，共 {len(chunks)} 个文本块")
        
        # 3. 添加到向量数据库
        print(f"\n3. 构建向量索引...")
        doc_id = self.embedding_manager.add_chunks(chunks, doc_id)
        
        # 4. 构建 BM25 索引
        print(f"\n4. 构建 BM25 索引...")
        chunks_data = [
            {'text': chunk.text, 'id': f"{doc_id}_{i}"}
            for i, chunk in enumerate(chunks)
        ]
        self.retriever.build_bm25_index(chunks_data)
        
        print(f"\n{'='*50}")
        print(f"索引完成! 文档 ID: {doc_id}")
        print(f"{'='*50}\n")
        
        return doc_id
    
    def retrieve(self, query: str, use_hyde: Optional[bool] = None) -> List[Dict]:
        """
        检索相关文档
        
        Args:
            query: 查询文本
            use_hyde: 是否使用 HyDE
        
        Returns:
            检索结果列表
        """
        do_hyde = use_hyde if use_hyde is not None else self.config.USE_HYDE
        
        print(f"\n检索: {query}")
        print("-" * 50)
        
        # HyDE 增强
        search_query = query
        if do_hyde:
            print("启用 HyDE...")
            hypothetical_doc = self.hyde_generator.generate(query)
            if hypothetical_doc:
                # 混合原始查询和假设文档
                search_query = f"{query} {hypothetical_doc}"
        
        # 混合检索
        results = self.retriever.retrieve(search_query)
        
        return results
    
    def generate_answer(self, query: str, contexts: List[Dict]) -> Dict:
        """
        生成回答
        
        Args:
            query: 查询文本
            contexts: 检索到的上下文
        
        Returns:
            包含 answer 和 sources 的字典
        """
        # 构建上下文
        context_texts = []
        sources = []
        
        for i, ctx in enumerate(contexts, 1):
            text = ctx['text']
            context_texts.append(f"[文档 {i}]\n{text}")
            
            source = {
                'index': i,
                'text': text[:200] + "..." if len(text) > 200 else text,
                'score': ctx.get('rerank_score') or ctx.get('rrf_score', 0)
            }
            
            # 如果有元数据，添加到来源
            if 'metadata' in ctx:
                meta = ctx['metadata']
                if meta.get('section_title'):
                    source['section'] = meta['section_title']
                if meta.get('page_number'):
                    source['page'] = meta['page_number']
            
            sources.append(source)
        
        context_str = "\n\n".join(context_texts)
        
        # 构建 Prompt
        prompt = self.config.ANSWER_PROMPT_TEMPLATE.format(
            context=context_str,
            query=query
        )
        
        # 调用 LLM
        if self.llm_client is None:
            return {
                'answer': "[未配置 LLM，仅返回检索结果]\n\n" + context_str,
                'sources': sources
            }
        
        try:
            response = self.llm_client.chat.completions.create(
                model=self.config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个专业的助手，基于提供的文档内容回答问题。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.config.LLM_TEMPERATURE
            )
            
            answer = response.choices[0].message.content.strip()
            
            return {
                'answer': answer,
                'sources': sources
            }
            
        except Exception as e:
            return {
                'answer': f"[生成回答时出错: {e}]\n\n检索结果:\n{context_str}",
                'sources': sources
            }
    
    def query(self, query: str, use_hyde: Optional[bool] = None) -> Dict:
        """
        完整的 RAG 查询流程
        
        Args:
            query: 查询文本
            use_hyde: 是否使用 HyDE
        
        Returns:
            包含 answer 和 sources 的字典
        """
        # 检索
        contexts = self.retrieve(query, use_hyde)
        
        if not contexts:
            return {
                'answer': "未在文档中找到相关信息。",
                'sources': []
            }
        
        # 生成回答
        result = self.generate_answer(query, contexts)
        
        return result
    
    def get_stats(self) -> Dict:
        """获取系统统计信息"""
        return self.embedding_manager.get_stats()
