"""文档提取器的通用接口。"""

from abc import ABC, abstractmethod

from langchain_core.documents import Document


class CommonExtractor(ABC):
    @abstractmethod
    def extract(self) -> list[Document]:
        """提取文档。"""
