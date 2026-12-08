from pathlib import Path

from infrastructure.rag.extractor.common_extractor import CommonExtractor
from infrastructure.rag.extractor.pdf_extractor import PDFExtractor
from infrastructure.rag.extractor.txt_extractor import TXTExtractor


def create_extractor(path: str | Path) -> CommonExtractor:
    book_path = Path(path)
    if book_path.name.endswith("DreamofTheRedChamber.pdf"):
        return PDFExtractor(book_path, last_page=1313)
    if book_path.name.endswith("JourneytoTheWest.txt"):
        return TXTExtractor(book_path)
    raise ValueError(f"不支持的文件路径：{book_path}")
