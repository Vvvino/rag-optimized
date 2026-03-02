"""
PDF 解析模块 - 支持多种解析方式
"""
import os
import re
from abc import ABC, abstractmethod
from typing import List, Dict, Optional
from dataclasses import dataclass


@dataclass
class DocumentSection:
    """文档段落结构"""
    text: str
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    metadata: Dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class PDFParser(ABC):
    """PDF 解析器抽象基类"""
    
    @abstractmethod
    def parse(self, pdf_path: str) -> List[DocumentSection]:
        """解析 PDF 返回段落列表"""
        pass


class MarkerPDFParser(PDFParser):
    """
    使用 Marker 解析 PDF
    优势: 对复杂排版（表格、多栏、公式）处理效果好
    """
    
    def __init__(self):
        try:
            from marker.convert import convert_single_pdf
            from marker.models import load_all_models
            self.convert_fn = convert_single_pdf
            self.models = None  # 延迟加载
        except ImportError:
            raise ImportError("请先安装 marker-pdf: pip install marker-pdf")
    
    def _load_models(self):
        """延迟加载模型"""
        if self.models is None:
            from marker.models import load_all_models
            self.models = load_all_models()
    
    def parse(self, pdf_path: str) -> List[DocumentSection]:
        """使用 Marker 解析 PDF"""
        self._load_models()
        
        full_text, images, out_meta = self.convert_fn(pdf_path, self.models)
        
        # 按段落分割，保留结构信息
        sections = self._split_into_sections(full_text, out_meta)
        return sections
    
    def _split_into_sections(self, text: str, metadata: Dict) -> List[DocumentSection]:
        """将文本按章节/段落分割"""
        # 按多个换行符分割段落
        paragraphs = re.split(r'\n{2,}', text.strip())
        
        sections = []
        current_title = None
        
        for i, para in enumerate(paragraphs):
            para = para.strip()
            if not para or len(para) < 10:  # 过滤太短的内容
                continue
            
            # 检测是否是标题（简单启发式）
            if len(para) < 100 and not para.endswith('.') and not para.endswith('。'):
                current_title = para
                continue
            
            sections.append(DocumentSection(
                text=para,
                page_number=None,  # Marker 不直接提供页码
                section_title=current_title,
                metadata={"parser": "marker", "index": i}
            ))
        
        return sections


class PyMuPDFParser(PDFParser):
    """
    使用 PyMuPDF (fitz) 解析 PDF
    优势: 速度快，支持 OCR，能获取页码
    """
    
    def parse(self, pdf_path: str) -> List[DocumentSection]:
        """使用 PyMuPDF 解析 PDF"""
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError("请先安装 PyMuPDF: pip install PyMuPDF")
        
        sections = []
        doc = fitz.open(pdf_path)
        
        for page_num, page in enumerate(doc, 1):
            text = page.get_text()
            if not text.strip():
                continue
            
            # 按段落分割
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


class UnstructuredPDFParser(PDFParser):
    """
    使用 Unstructured 解析 PDF
    优势: 能识别标题、列表、表格等结构
    """
    
    def parse(self, pdf_path: str) -> List[DocumentSection]:
        """使用 Unstructured 解析 PDF"""
        try:
            from unstructured.partition.pdf import partition_pdf
        except ImportError:
            raise ImportError("请先安装 unstructured: pip install 'unstructured[pdf]'")
        
        elements = partition_pdf(
            filename=pdf_path,
            strategy="hi_res",
            include_page_breaks=True,
        )
        
        sections = []
        current_page = 1
        current_title = None
        
        for element in elements:
            text = str(element).strip()
            if not text:
                continue
            
            # 获取元素类型和页码
            element_type = type(element).__name__
            if hasattr(element, 'metadata'):
                page_num = element.metadata.page_number if hasattr(element.metadata, 'page_number') else current_page
            else:
                page_num = current_page
            
            # 识别标题
            if element_type in ['Title', 'Header']:
                current_title = text
                continue
            
            # 过滤太短的元素
            if len(text) < 10:
                continue
            
            sections.append(DocumentSection(
                text=text,
                page_number=page_num,
                section_title=current_title,
                metadata={
                    "parser": "unstructured",
                    "element_type": element_type
                }
            ))
            
            current_page = page_num
        
        return sections


def get_parser(parser_type: str = "auto") -> PDFParser:
    """
    获取 PDF 解析器
    
    Args:
        parser_type: "marker", "pymupdf", "unstructured", 或 "auto"
    
    Returns:
        PDFParser 实例
    """
    if parser_type == "marker":
        return MarkerPDFParser()
    elif parser_type == "pymupdf":
        return PyMuPDFParser()
    elif parser_type == "unstructured":
        return UnstructuredPDFParser()
    elif parser_type == "auto":
        # 自动选择：优先 Marker，其次 Unstructured，最后 PyMuPDF
        try:
            return MarkerPDFParser()
        except ImportError:
            try:
                return UnstructuredPDFParser()
            except ImportError:
                return PyMuPDFParser()
    else:
        raise ValueError(f"Unknown parser type: {parser_type}")
