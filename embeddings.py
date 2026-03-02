"""
向量嵌入模块 - 管理 Embedding 和向量数据库
"""
import os
from typing import List, Dict, Optional
import uuid
import hashlib

from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

from chunker import TextChunk
from config import RAGConfig


class EmbeddingManager:
    """Embedding 管理器"""
    
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()
        self._embedding_model = None
        self._chroma_client = None
        self._collection = None
    
    @property
    def embedding_model(self) -> SentenceTransformer:
        """延迟加载 Embedding 模型"""
        if self._embedding_model is None:
            print(f"正在加载 Embedding 模型: {self.config.EMBEDDING_MODEL}")
            self._embedding_model = SentenceTransformer(
                self.config.EMBEDDING_MODEL,
                device=self.config.EMBEDDING_DEVICE
            )
        return self._embedding_model
    
    @property
    def chroma_client(self):
        """延迟初始化 ChromaDB"""
        if self._chroma_client is None:
            os.makedirs(self.config.CHROMA_PERSIST_DIR, exist_ok=True)
            self._chroma_client = chromadb.Client(
                Settings(
                    persist_directory=self.config.CHROMA_PERSIST_DIR,
                    anonymized_telemetry=False
                )
            )
        return self._chroma_client
    
    @property
    def collection(self):
        """获取或创建集合"""
        if self._collection is None:
            self._collection = self.chroma_client.get_or_create_collection(
                name=self.config.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}  # 使用余弦相似度
            )
        return self._collection
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        将文本列表转换为向量
        
        Args:
            texts: 文本列表
        
        Returns:
            向量列表
        """
        # BGE 模型推荐使用这个指令前缀
        instruction = "为这个句子生成表示以用于检索相关文章："
        texts_with_instruction = [f"{instruction}{text}" for text in texts]
        
        embeddings = self.embedding_model.encode(
            texts_with_instruction,
            normalize_embeddings=True,  # 归一化，方便余弦相似度计算
            show_progress_bar=True,
            batch_size=32
        )
        
        return embeddings.tolist()
    
    def add_chunks(self, chunks: List[TextChunk], doc_id: Optional[str] = None) -> str:
        """
        将文本块添加到向量数据库
        
        Args:
            chunks: 文本块列表
            doc_id: 文档 ID（可选，自动生成）
        
        Returns:
            文档 ID
        """
        if not chunks:
            return doc_id or ""
        
        doc_id = doc_id or str(uuid.uuid4())
        
        # 准备数据
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embed_texts(texts)
        
        ids = []
        metadatas = []
        
        for i, chunk in enumerate(chunks):
            # 生成唯一 ID
            chunk_id = hashlib.md5(
                f"{doc_id}_{chunk.text[:100]}".encode()
            ).hexdigest()
            ids.append(chunk_id)
            
            # 准备元数据
            metadata = {
                "doc_id": doc_id,
                "chunk_index": chunk.chunk_index,
                "section_title": chunk.section_title or "",
                "page_number": chunk.page_number or 0,
                **chunk.metadata
            }
            metadatas.append(metadata)
        
        # 添加到 ChromaDB
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"已添加 {len(chunks)} 个文本块到向量数据库")
        return doc_id
    
    def search(self, query: str, top_k: int = 10, 
               filter_dict: Optional[Dict] = None) -> List[Dict]:
        """
        向量检索
        
        Args:
            query: 查询文本
            top_k: 返回数量
            filter_dict: 过滤条件
        
        Returns:
            检索结果列表，每个结果包含 text, metadata, distance
        """
        # 嵌入查询
        query_embedding = self.embed_texts([query])[0]
        
        # 检索
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_dict
        )
        
        # 格式化结果
        formatted_results = []
        for i in range(len(results['ids'][0])):
            formatted_results.append({
                'id': results['ids'][0][i],
                'text': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'distance': results['distances'][0][i]  # 余弦距离
            })
        
        return formatted_results
    
    def delete_document(self, doc_id: str):
        """删除指定文档的所有块"""
        self.collection.delete(
            where={"doc_id": doc_id}
        )
    
    def clear_collection(self):
        """清空集合"""
        self.chroma_client.delete_collection(self.config.COLLECTION_NAME)
        self._collection = None
        print(f"已清空集合: {self.config.COLLECTION_NAME}")
    
    def get_stats(self) -> Dict:
        """获取集合统计信息"""
        count = self.collection.count()
        return {
            "total_chunks": count,
            "collection_name": self.config.COLLECTION_NAME
        }
