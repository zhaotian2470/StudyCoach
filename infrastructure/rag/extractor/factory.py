from infrastructure.rag.book_info.book_catalog import BookSpec
from infrastructure.rag.extractor.common_extractor import CommonExtractor
from infrastructure.rag.extractor.pdf_extractor import PDFExtractor
from infrastructure.rag.extractor.txt_extractor import TXTExtractor


def create_extractor(book: BookSpec) -> CommonExtractor:
    if book.relative_path.suffix.lower() == ".pdf":
        return PDFExtractor(book)
    if book.relative_path.suffix.lower() == ".txt":
        return TXTExtractor(book)
    raise ValueError(f"不支持的文件路径：{book.relative_path}")
