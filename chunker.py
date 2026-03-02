"""
语义分块模块 - 智能文本切分
"""
from typing import List, Optional
from dataclasses import dataclass
import re

from pdf_parser import DocumentSection


@dataclass
class TextChunk:
    """文本块结构"""
    text: str
    section_title: Optional[str] = None
    page_number: Optional[int] = None
    chunk_index: int = 0
    metadata: dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class Chunker:
    """基础分块器"""
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 128):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk(self, sections: List[DocumentSection]) -> List[TextChunk]:
        """将文档段落分块"""
        raise NotImplementedError


class FixedSizeChunker(Chunker):
    """固定大小分块 - 简单快速但可能切断语义"""
    
    def chunk(self, sections: List[DocumentSection]) -> List[TextChunk]:
        """按固定大小切分文本"""
        chunks = []
        chunk_idx = 0
        
        for section in sections:
            text = section.text
            start = 0
            
            while start < len(text):
                end = start + self.chunk_size
                chunk_text = text[start:end]
                
                # 尝试在句子边界处截断
                if end < len(text):
                    # 找最后一个句号、问号或换行
                    for sep in ['。', '？', '！', '. ', '? ', '! ', '\n']:
                        pos = chunk_text.rfind(sep)
                        if pos > self.chunk_size * 0.5:  # 至少保留一半内容
                            end = start + pos + 1
                            chunk_text = text[start:end]
                            break
                
                chunks.append(TextChunk(
                    text=chunk_text.strip(),
                    section_title=section.section_title,
                    page_number=section.page_number,
                    chunk_index=chunk_idx,
                    metadata=section.metadata
                ))
                
                chunk_idx += 1
                start = end - self.chunk_overlap  # 重叠区域
        
        return chunks


class SemanticChunker(Chunker):
    """
    语义分块器 - 使用 LangChain 的语义分块
    根据语义相似度聚类，保持相关内容在一起
    """
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 128, 
                 embedding_model: Optional[str] = None):
        super().__init__(chunk_size, chunk_overlap)
        self.embedding_model = embedding_model or "BAAI/bge-small-zh-v1.5"
        self._splitter = None
    
    def _get_splitter(self):
        """延迟初始化 splitter"""
        if self._splitter is None:
            try:
                from langchain_text_splitters import SemanticChunker
                from langchain_community.embeddings import HuggingFaceEmbeddings
                
                embeddings = HuggingFaceEmbeddings(
                    model_name=self.embedding_model,
                    model_kwargs={'device': 'cpu'},
                    encode_kwargs={'normalize_embeddings': True}
                )
                
                self._splitter = SemanticChunker(
                    embeddings=embeddings,
                    number_of_chunks=None,  # 自动决定
                    min_chunk_size=200
                )
            except ImportError:
                raise ImportError("请先安装: pip install langchain-text-splitters langchain-community")
        
        return self._splitter
    
    def chunk(self, sections: List[DocumentSection]) -> List[TextChunk]:
        """使用语义分块"""
        from langchain_core.documents import Document as LangchainDocument
        
        splitter = self._get_splitter()
        chunks = []
        chunk_idx = 0
        
        # 合并段落为长文本（保留标题分隔）
        for section in sections:
            text = section.text
            if section.section_title:
                text = f"[{section.section_title}]\n{text}"
            
            # 创建 LangChain Document
            doc = LangchainDocument(
                page_content=text,
                metadata={
                    "section_title": section.section_title,
                    "page_number": section.page_number,
                    **section.metadata
                }
            )
            
            # 语义分块
            split_docs = splitter.split_documents([doc])
            
            for split_doc in split_docs:
                # 过滤太短的内容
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


class RecursiveChunker(Chunker):
    """
    递归分块器 - 按层级分隔符切分
    优先按段落，其次句子，最后固定长度
    """
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 128):
        super().__init__(chunk_size, chunk_overlap)
        self._splitter = None
    
    def _get_splitter(self):
        """延迟初始化 splitter"""
        if self._splitter is None:
            try:
                from langchain_text_splitters import RecursiveCharacterTextSplitter
                
                # 中文优化分隔符
                separators = [
                    "\n\n",      # 段落
                    "\n",        # 换行
                    "。",         # 中文句号
                    "？",        # 中文问号
                    "！",        # 中文叹号
                    "；",        # 中文分号
                    ",",         # 中文逗号
                    ". ",        # 英文句号+空格
                    "? ",        # 英文问号+空格
                    "! ",        # 英文叹号+空格
                    " ",         # 空格
                    ""           # 字符
                ]
                
                self._splitter = RecursiveCharacterTextSplitter(
                    separators=separators,
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                    length_function=len,
                    is_separator_regex=False
                )
            except ImportError:
                raise ImportError("请先安装: pip install langchain-text-splitters")
        
        return self._splitter
    
    def chunk(self, sections: List[DocumentSection]) -> List[TextChunk]:
        """递归分块"""
        from langchain_core.documents import Document as LangchainDocument
        
        splitter = self._get_splitter()
        chunks = []
        chunk_idx = 0
        
        for section in sections:
            text = section.text
            
            # 如果段落本身在目标大小范围内，直接作为一个块
            if len(text) <= self.chunk_size:
                if len(text.strip()) >= 50:  # 过滤太短的内容
                    chunks.append(TextChunk(
                        text=text.strip(),
                        section_title=section.section_title,
                        page_number=section.page_number,
                        chunk_index=chunk_idx,
                        metadata=section.metadata
                    ))
                    chunk_idx += 1
                continue
            
            # 需要切分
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
    """
    获取分块器
    
    Args:
        chunker_type: "fixed", "semantic", "recursive"
        **kwargs: 传递给分块器的参数
    
    Returns:
        Chunker 实例
    """
    if chunker_type == "fixed":
        return FixedSizeChunker(**kwargs)
    elif chunker_type == "semantic":
        return SemanticChunker(**kwargs)
    elif chunker_type == "recursive":
        return RecursiveChunker(**kwargs)
    else:
        raise ValueError(f"Unknown chunker type: {chunker_type}")
