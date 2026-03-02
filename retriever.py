"""
检索模块 - 多路召回 + Rerank
"""
from typing import List, Dict, Optional
import numpy as np
from rank_bm25 import BM25Okapi
import jieba

from embeddings import EmbeddingManager
from config import RAGConfig


class BM25Retriever:
    """BM25 检索器 - 基于关键词"""
    
    def __init__(self):
        self.bm25 = None
        self.documents = []
        self.tokenized_corpus = []
    
    def _tokenize(self, text: str) -> List[str]:
        """中文分词"""
        # 使用 jieba 分词
        tokens = list(jieba.cut(text))
        # 过滤单字和标点
        return [t for t in tokens if len(t.strip()) > 1]
    
    def build_index(self, documents: List[str]):
        """
        构建 BM25 索引
        
        Args:
            documents: 文档列表
        """
        self.documents = documents
        self.tokenized_corpus = [self._tokenize(doc) for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        print(f"BM25 索引构建完成，共 {len(documents)} 个文档")
    
    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        BM25 检索
        
        Args:
            query: 查询文本
            top_k: 返回数量
        
        Returns:
            检索结果列表
        """
        if self.bm25 is None:
            raise ValueError("BM25 索引未构建，请先调用 build_index()")
        
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        
        # 获取 top_k 索引
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({
                    'index': int(idx),
                    'text': self.documents[idx],
                    'score': float(scores[idx])
                })
        
        return results


class Reranker:
    """重排序器 - 使用 Cross-Encoder"""
    
    def __init__(self, model_name: str = "BAAI/bge-reranker-large"):
        self.model_name = model_name
        self._model = None
    
    @property
    def model(self):
        """延迟加载模型"""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                print(f"正在加载 Rerank 模型: {self.model_name}")
                self._model = CrossEncoder(self.model_name)
            except ImportError:
                raise ImportError("请先安装 sentence-transformers")
        return self._model
    
    def rerank(self, query: str, documents: List[str], 
               top_k: int = 5) -> List[Dict]:
        """
        对文档进行重排序
        
        Args:
            query: 查询文本
            documents: 候选文档列表
            top_k: 返回数量
        
        Returns:
            重排序后的结果
        """
        if not documents:
            return []
        
        # 构建 query-doc pairs
        pairs = [[query, doc] for doc in documents]
        
        # 计算相关性分数
        scores = self.model.predict(pairs)
        
        # 按分数排序
        scored_results = list(zip(documents, scores))
        scored_results.sort(key=lambda x: x[1], reverse=True)
        
        # 返回 top_k
        results = []
        for doc, score in scored_results[:top_k]:
            results.append({
                'text': doc,
                'rerank_score': float(score)
            })
        
        return results


class HybridRetriever:
    """
    混合检索器 - 多路召回 + Rerank
    
    流程:
    1. 向量检索 (语义匹配)
    2. BM25 检索 (关键词匹配)
    3. 结果融合 (RRF)
    4. Rerank (精排)
    """
    
    def __init__(self, embedding_manager: EmbeddingManager, 
                 config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()
        self.embedding_manager = embedding_manager
        self.bm25_retriever = BM25Retriever()
        self.reranker = None
        
        if self.config.USE_RERANK:
            self.reranker = Reranker(self.config.RERANK_MODEL)
        
        self.documents = []  # 存储所有文档用于 BM25
        self.doc_id_to_text = {}  # 文档 ID 到文本的映射
    
    def build_bm25_index(self, chunks_data: List[Dict]):
        """
        构建 BM25 索引
        
        Args:
            chunks_data: 包含 text 和 id 的字典列表
        """
        self.documents = []
        self.doc_id_to_text = {}
        
        for item in chunks_data:
            text = item['text']
            doc_id = item.get('id', hash(text))
            self.documents.append(text)
            self.doc_id_to_text[doc_id] = text
        
        self.bm25_retriever.build_index(self.documents)
    
    def _reciprocal_rank_fusion(self, vector_results: List[Dict], 
                                 bm25_results: List[Dict],
                                 k: int = 60) -> List[Dict]:
        """
        RRF (Reciprocal Rank Fusion) 融合多路召回结果
        
        公式: score = sum(1 / (k + rank))
        """
        scores = {}
        texts = {}
        
        # 处理向量检索结果
        for rank, result in enumerate(vector_results):
            doc_id = result['id']
            text = result['text']
            score = 1.0 / (k + rank)
            
            scores[doc_id] = scores.get(doc_id, 0) + score
            texts[doc_id] = text
        
        # 处理 BM25 结果
        for rank, result in enumerate(bm25_results):
            # BM25 没有 doc_id，用 index
            doc_id = f"bm25_{result['index']}"
            text = result['text']
            score = 1.0 / (k + rank)
            
            # 检查是否已存在（去重）
            existing_id = None
            for sid, stext in texts.items():
                if stext == text:
                    existing_id = sid
                    break
            
            if existing_id:
                scores[existing_id] += score
            else:
                scores[doc_id] = score
                texts[doc_id] = text
        
        # 按分数排序
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        return [{'id': doc_id, 'text': texts[doc_id], 'rrf_score': score}
                for doc_id, score in sorted_results]
    
    def retrieve(self, query: str, 
                 vector_top_k: Optional[int] = None,
                 bm25_top_k: Optional[int] = None,
                 final_top_k: Optional[int] = None,
                 use_rerank: Optional[bool] = None) -> List[Dict]:
        """
        混合检索
        
        Args:
            query: 查询文本
            vector_top_k: 向量检索数量
            bm25_top_k: BM25 检索数量
            final_top_k: 最终结果数量
            use_rerank: 是否使用 Rerank
        
        Returns:
            检索结果列表
        """
        v_top_k = vector_top_k or self.config.VECTOR_TOP_K
        b_top_k = bm25_top_k or self.config.BM25_TOP_K
        f_top_k = final_top_k or self.config.FINAL_TOP_K
        do_rerank = use_rerank if use_rerank is not None else self.config.USE_RERANK
        
        print(f"检索查询: {query}")
        
        # 1. 向量检索
        print(f"  向量检索 top_k={v_top_k}...")
        vector_results = self.embedding_manager.search(query, top_k=v_top_k)
        print(f"  向量检索返回 {len(vector_results)} 条结果")
        
        # 2. BM25 检索（如果索引已构建）
        bm25_results = []
        if self.bm25_retriever.bm25 is not None:
            print(f"  BM25 检索 top_k={b_top_k}...")
            bm25_results = self.bm25_retriever.search(query, top_k=b_top_k)
            print(f"  BM25 检索返回 {len(bm25_results)} 条结果")
        
        # 3. 结果融合
        print("  RRF 融合...")
        fused_results = self._reciprocal_rank_fusion(vector_results, bm25_results)
        print(f"  融合后去重 {len(fused_results)} 条结果")
        
        # 4. Rerank（如果启用）
        if do_rerank and self.reranker is not None and fused_results:
            print(f"  Rerank 精排...")
            documents = [r['text'] for r in fused_results]
            reranked = self.reranker.rerank(query, documents, top_k=f_top_k)
            print(f"  最终返回 top_{f_top_k}")
            return reranked
        
        # 返回融合结果（截断）
        return fused_results[:f_top_k]
