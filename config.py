"""
RAG Pipeline 配置参数
"""
import os
import torch
from dataclasses import dataclass
from typing import List, Optional


def get_default_device() -> str:
    """自动检测最佳可用设备"""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"  # Apple Silicon
    else:
        return "cpu"  # Intel Mac / 其他


@dataclass
class RAGConfig:
    """RAG 配置类"""
    
    # Embedding 模型配置
    EMBEDDING_MODEL: str = "BAAI/bge-large-zh-v1.5"  # 中文优化模型
    EMBEDDING_DEVICE: str = None  # None 表示自动检测，或手动指定 "cuda"/"mps"/"cpu"
    
    # Reranker 配置
    RERANK_MODEL: str = "BAAI/bge-reranker-large"
    USE_RERANK: bool = True
    RERANK_TOP_K: int = 5
    
    # 分块配置
    CHUNK_SIZE: int = 512  # 目标块大小
    CHUNK_OVERLAP: int = 128  # 块间重叠
    USE_SEMANTIC_CHUNKING: bool = True  # 使用语义分块
    
    # 检索配置
    VECTOR_TOP_K: int = 20  # 向量检索数量
    BM25_TOP_K: int = 20    # BM25 检索数量
    FINAL_TOP_K: int = 10   # 最终返回数量
    
    # HyDE 配置
    USE_HYDE: bool = True
    HYDE_PROMPT_TEMPLATE: str = """基于以下问题，生成一个假设的回答文档。这个文档应该包含回答问题所需的关键信息。

问题: {query}

假设文档:"""
    
    # LLM 配置
    # DeepSeek API (推荐，国内可用)
    LLM_MODEL: str = "deepseek-chat"  # deepseek-chat / deepseek-reasoner
    LLM_BASE_URL: str = "https://api.deepseek.com/v1"  # DeepSeek API 地址
    LLM_API_KEY: str = "sk-9a0bf3ed88ab47759eb9e88766d5e67d"  # DeepSeek API Key
    
    # 如需使用 OpenAI，请修改上面配置为：
    # LLM_MODEL: str = "gpt-3.5-turbo"
    # LLM_BASE_URL: str = None  # 或 "https://api.openai.com/v1"
    # LLM_API_KEY: str = None  # 从环境变量读取
    
    LLM_TEMPERATURE: float = 0.3
    
    # 向量数据库配置
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    COLLECTION_NAME: str = "rag_documents"
    
    # 回答模板
    ANSWER_PROMPT_TEMPLATE: str = """基于以下检索到的文档内容，回答用户的问题。
如果文档中没有相关信息，请明确说明无法找到答案。

检索到的文档:
{context}

用户问题: {query}

请提供准确、简洁的回答:"""
    
    def __post_init__(self):
        """从环境变量读取敏感配置，自动检测设备"""
        self.LLM_API_KEY = os.getenv("OPENAI_API_KEY", self.LLM_API_KEY)
        self.LLM_BASE_URL = os.getenv("OPENAI_BASE_URL", self.LLM_BASE_URL)
        
        # 自动检测设备（如果未指定）
        if self.EMBEDDING_DEVICE is None:
            self.EMBEDDING_DEVICE = get_default_device()
            print(f"自动检测到设备: {self.EMBEDDING_DEVICE}")


# 默认配置实例
DEFAULT_CONFIG = RAGConfig()
