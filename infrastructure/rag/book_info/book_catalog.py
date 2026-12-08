"""文学作品文件及其处理配置。"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from infrastructure.rag.book_info.chapter_number import parse_chinese_chapter_number

BOOKS_RELATIVE_DIR = Path("resources") / "books"
BOOKS_ABSOLUTE_DIR = Path(__file__).resolve().parents[3] / BOOKS_RELATIVE_DIR


@dataclass(frozen=True)
class BookSpec:
    filename: str
    title: str
    parse_chapter_number: Callable[[str], int] = parse_chinese_chapter_number
    chapter_heading: re.Pattern[str] | None = None
    last_page: int | None = None
    note_header: str | None = None

    @property
    def relative_path(self) -> Path:
        return BOOKS_RELATIVE_DIR / self.filename

    @property
    def absolute_path(self) -> Path:
        return BOOKS_ABSOLUTE_DIR / self.filename


DREAM_OF_THE_RED_CHAMBER = BookSpec(
    filename="DreamofTheRedChamber.pdf",
    title="红楼梦",
    chapter_heading=re.compile(
        r"^第(?P<number>[零〇一二三四五六七八九十百千两\d]+)[回章]\s*(?P<title>.*)$"
    ),
    last_page=1313,
    note_header=r"(?m)^[ \t]*注释[ \t]*\n(?=[ \t]*\d+[.．、][ \t]*)",
)
JOURNEY_TO_THE_WEST = BookSpec(
    filename="JourneytoTheWest.txt",
    title="西游记",
    chapter_heading=re.compile(
        r"^《》目录[ \t\u3000]*"
        r"(?P<label>第(?P<number>[零〇一二三四五六七八九十百千两\d]+)回|附录)"
        r"[ \t\u3000]*(?P<title>[^\r\n]*)\r?$",
        re.MULTILINE,
    ),
)

BOOKS = (DREAM_OF_THE_RED_CHAMBER, JOURNEY_TO_THE_WEST)
BOOKS_BY_FILENAME = {book.filename: book for book in BOOKS}
BOOKS_BY_TITLE = {book.title: book for book in BOOKS}


def get_all_books() -> tuple[BookSpec, ...]:
    """返回所有已配置的书籍。"""
    return BOOKS


def get_book_by_title(title: str) -> BookSpec:
    """按书名返回已配置的书籍。"""
    try:
        return BOOKS_BY_TITLE[title]
    except KeyError as exc:
        raise ValueError(f"不支持的书名：{title}") from exc


def get_book_by_path(path: str | Path) -> BookSpec:
    book_path = Path(path)
    try:
        return BOOKS_BY_FILENAME[book_path.name]
    except KeyError as exc:
        raise ValueError(f"不支持的文件路径：{book_path}") from exc
