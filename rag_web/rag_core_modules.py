"""
RAG Core Modules - Web 版本整合模块
包含所有核心功能，单文件便于部署
"""
import os
import re
import hashlib
import uuid
from typing import List, Dict, Optional
from dataclasses import dataclass
from abc import ABC, abstractmethod

import torch
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi
import jieba


# ============ 配置 ============

@dataclass
class RAGConfig:
    """RAG 配置类"""
    EMBEDDING_MODEL: str = "BAAI/bge-large-zh-v1.5"
    EMBEDDING_DEVICE: str = "cpu"
    RERANK_MODEL: str = "BAAI/bge-reranker-large"
    USE_RERANK: bool = True
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 128
    VECTOR_TOP_K: int = 20
    BM25_TOP_K: int = 20
    FINAL_TOP_K: int = 10
    USE_HYDE: bool = True
    LLM_MODEL: str = "deepseek-chat"
    LLM_BASE_URL: str = "https://api.deepseek.com/v1"
    LLM_API_KEY: str = "sk-9a0bf3ed88ab47759eb9e88766d5e67d"
    LLM_TEMPERATURE: float = 0.3
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    COLLECTION_NAME: str = "rag_documents"
    
    HYDE_PROMPT_TEMPLATE: str = """基于以下问题，生成一个假设的回答文档。

问题: {query}

假设文档:"""
    
    ANSWER_PROMPT_TEMPLATE: str = """基于以下检索到的文档内容，回答用户的问题。
如果文档中没有相关信息，请明确说明无法找到答案。

检索到的文档:
{context}

用户问题: {query}

请提供准确、简洁的回答:"""


def get_default_device() -> str:
    """自动检测最佳可用设备"""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


# ============ PDF 解析 ============

@dataclass
class DocumentSection:
    text: str
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    metadata: Dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class PDFParser(ABC):
    @abstractmethod
    def parse(self, pdf_path: str) -> List[DocumentSection]:
        pass


class PyMuPDFParser(PDFParser):
    """PyMuPDF 解析器"""
    
    def parse(self, pdf_path: str) -> List[DocumentSection]:
        import fitz
        sections = []
        doc = fitz.open(pdf_path)
        
        for page_num, page in enumerate(doc, 1):
            text = page.get_text()
            if not text.strip():
                continue
            
            paragraphs = re.split(r'\n{2,}', text.strip())
            for para in paragraphs:
                para = para.strip().replace('\n', ' ')
                if len(para) < 10:
                    continue
                
                sections.append(DocumentSection(
                    text=para,
                    page_number=page_num,
                    metadata={"parser": "pymupdf"}
                ))
        
        doc.close()
        return sections


def get_parser(parser_type: str = "auto") -> PDFParser:
    return PyMuPDFParser()


# ============ 分块 ============

@dataclass
class TextChunk:
    text: str
    section_title: Optional[str] = None
    page_number: Optional[int] = None
    chunk_index: int = 0
    metadata: dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class Chunker:
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 128):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk(self, sections: List[DocumentSection]) -> List[TextChunk]:
        raise NotImplementedError


class RecursiveChunker(Chunker):
    """递归分块器"""
    
    def _get_splitter(self):
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            
            separators = [
                "\n\n", "。", "？", "！", "；", "，",
                ". ", "? ", "! ", " ", ""
            ]
            
            return RecursiveCharacterTextSplitter(
                separators=separators,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                length_function=len,
                is_separator_regex=False
            )
        except ImportError:
            raise ImportError("请安装: pip install langchain-text-splitters")
    
    def chunk(self, sections: List[DocumentSection]) -> List[TextChunk]:
        from langchain_core.documents import Document as LangchainDocument
        
        splitter = self._get_splitter()
        chunks = []
        chunk_idx = 0
        
        for section in sections:
            text = section.text
            
            if len(text) <= self.chunk_size:
                if len(text.strip()) >= 50:
                    chunks.append(TextChunk(
                        text=text.strip(),
                        section_title=section.section_title,
                        page_number=section.page_number,
                        chunk_index=chunk_idx,
                        metadata=section.metadata
                    ))
                    chunk_idx += 1
                continue
            
            doc = LangchainDocument(
                page_content=text,
                metadata={
                    "section_title": section.section_title,
                    "page_number": section.page_number,
                    **section.metadata
                }
            )
            
            split_docs = splitter.split_documents([doc])
            
            for split_doc in split_docs:
                if len(split_doc.page_content.strip()) < 50:
                    continue
                
                chunks.append(TextChunk(
                    text=split_doc.page_content.strip(),
                    section_title=split_doc.metadata.get("section_title"),
                    page_number=split_doc.metadata.get("page_number"),
                    chunk_index=chunk_idx,
                    metadata={k: v for k, v in split_doc.metadata.items() 
                             if k not in ["section_title", "page_number"]}
                ))
                chunk_idx += 1
        
        return chunks


def get_chunker(chunker_type: str = "recursive", **kwargs) -> Chunker:
    return RecursiveChunker(**kwargs)


# ============ Embedding ============

class EmbeddingManager:
    def __init__(self, config: RAGConfig):
        self.config = config
        self._embedding_model = None
        self._chroma_client = None
        self._collection = None
    
    @property
    def embedding_model(self) -> SentenceTransformer:
        if self._embedding_model is None:
            print(f"正在加载 Embedding 模型: {self.config.EMBEDDING_MODEL}")
            self._embedding_model = SentenceTransformer(
                self.config.EMBEDDING_MODEL,
                device=self.config.EMBEDDING_DEVICE
            )
        return self._embedding_model
    
    @property
    def chroma_client(self):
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
        if self._collection is None:
            self._collection = self.chroma_client.get_or_create_collection(
                name=self.config.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )
        return self._collection
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        instruction = "为这个句子生成表示以用于检索相关文章："
        texts_with_instruction = [f"{instruction}{text}" for text in texts]
        
        embeddings = self.embedding_model.encode(
            texts_with_instruction,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32
        )
        
        return embeddings.tolist()
    
    def add_chunks(self, chunks: List[TextChunk], doc_id: Optional[str] = None) -> str:
        if not chunks:
            return doc_id or ""
        
        doc_id = doc_id or str(uuid.uuid4())
        
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embed_texts(texts)
        
        ids = []
        metadatas = []
        
        for i, chunk in enumerate(chunks):
            chunk_id = hashlib.md5(
                f"{doc_id}_{chunk.text[:100]}".encode()
            ).hexdigest()
            ids.append(chunk_id)
            
            metadata = {
                "doc_id": doc_id,
                "chunk_index": chunk.chunk_index,
                "section_title": chunk.section_title or "",
                "page_number": chunk.page_number or 0,
                **chunk.metadata
            }
            metadatas.append(metadata)
        
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        return doc_id
    
    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        query_embedding = self.embed_texts([query])[0]
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        formatted_results = []
        for i in range(len(results['ids'][0])):
            formatted_results.append({
                'id': results['ids'][0][i],
                'text': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'distance': results['distances'][0][i]
            })
        
        return formatted_results
    
    def clear_collection(self):
        try:
            self.chroma_client.delete_collection(self.config.COLLECTION_NAME)
            self._collection = None
        except Exception as e:
            print(f"清空集合失败: {e}")


# ============ 检索 ============

class BM25Retriever:
    def __init__(self):
        self.bm25 = None
        self.documents = []
        self.tokenized_corpus = []
    
    def _tokenize(self, text: str) -> List[str]:
        tokens = list(jieba.cut(text))
        return [t for t in tokens if len(t.strip()) > 1]
    
    def build_index(self, documents: List[str]):
        self.documents = documents
        self.tokenized_corpus = [self._tokenize(doc) for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
    
    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        if self.bm25 is None:
            return []
        
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        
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
    def __init__(self, model_name: str = "BAAI/bge-reranker-large"):
        self.model_name = model_name
        self._model = None
    
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
        return self._model
    
    def rerank(self, query: str, documents: List[str], top_k: int = 5) -> List[Dict]:
        if not documents:
            return []
        
        pairs = [[query, doc] for doc in documents]
        scores = self.model.predict(pairs)
        
        scored_results = list(zip(documents, scores))
        scored_results.sort(key=lambda x: x[1], reverse=True)
        
        return [
            {'text': doc, 'rerank_score': float(score)}
            for doc, score in scored_results[:top_k]
        ]


class HybridRetriever:
    def __init__(self, embedding_manager: EmbeddingManager, config: RAGConfig):
        self.config = config
        self.embedding_manager = embedding_manager
        self.bm25_retriever = BM25Retriever()
        self.reranker = None
        
        if self.config.USE_RERANK:
            self.reranker = Reranker(self.config.RERANK_MODEL)
    
    def build_bm25_index(self, chunks_data: List[Dict]):
        self.documents = []
        for item in chunks_data:
            self.documents.append(item['text'])
        self.bm25_retriever.build_index(self.documents)
    
    def _reciprocal_rank_fusion(self, vector_results: List[Dict], 
                                 bm25_results: List[Dict], k: int = 60) -> List[Dict]:
        scores = {}
        texts = {}
        
        for rank, result in enumerate(vector_results):
            doc_id = result['id']
            text = result['text']
            score = 1.0 / (k + rank)
            scores[doc_id] = scores.get(doc_id, 0) + score
            texts[doc_id] = text
        
        for rank, result in enumerate(bm25_results):
            doc_id = f"bm25_{result['index']}"
            text = result['text']
            score = 1.0 / (k + rank)
            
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
        
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        return [{'id': doc_id, 'text': texts[doc_id], 'rrf_score': score}
                for doc_id, score in sorted_results]
    
    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        final_top_k = top_k or self.config.FINAL_TOP_K
        
        # 向量检索
        vector_results = self.embedding_manager.search(
            query, top_k=self.config.VECTOR_TOP_K
        )
        
        # BM25 检索
        bm25_results = []
        if self.bm25_retriever.bm25 is not None:
            bm25_results = self.bm25_retriever.search(
                query, top_k=self.config.BM25_TOP_K
            )
        
        # RRF 融合
        fused_results = self._reciprocal_rank_fusion(vector_results, bm25_results)
        
        # Rerank
        if self.config.USE_RERANK and self.reranker is not None and fused_results:
            documents = [r['text'] for r in fused_results]
            return self.reranker.rerank(query, documents, top_k=final_top_k)
        
        return fused_results[:final_top_k]


# ============ HyDE ============

class HyDEGenerator:
    def __init__(self, config: RAGConfig):
        self.config = config
        self.client = None
        
        if config.LLM_API_KEY:
            try:
                from openai import OpenAI
                self.client = OpenAI(
                    api_key=config.LLM_API_KEY,
                    base_url=config.LLM_BASE_URL
                )
            except ImportError:
                pass
    
    def generate(self, query: str) -> Optional[str]:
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
            
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"HyDE 生成失败: {e}")
            return None
