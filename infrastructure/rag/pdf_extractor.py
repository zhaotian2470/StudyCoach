import re
from pathlib import Path

import pymupdf
from langchain_core.documents import Document


_CHAPTER_HEADING = re.compile(
    r"^第(?P<number>[零〇一二三四五六七八九十百千两\d]+)[回章]\s*(?P<title>.*)$"
)
_CHINESE_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3,
    "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}


def _chapter_number(value: str) -> int:
    if not value:
        raise ValueError("章节序号不能为空")
    if value.isdecimal():
        return int(value)
    if all(char in _CHINESE_DIGITS for char in value):
        return int("".join(str(_CHINESE_DIGITS[char]) for char in value))

    total = current = 0
    units = {"十": 10, "百": 100, "千": 1000}
    for char in value:
        if char in _CHINESE_DIGITS:
            current = _CHINESE_DIGITS[char]
        elif char in units:
            total += (current or 1) * units[char]
            current = 0
        else:
            raise ValueError(f"无法解析章节序号 {value!r}：未知字符 {char!r}")
    return total + current


def _clean_page_text(page: pymupdf.Page) -> str:
    body_blocks = []
    for block in page.get_text("dict", sort=True)["blocks"]:
        if block.get("type") != 0:
            continue

        text = "\n".join(
            "".join(span["text"] for span in line["spans"])
            for line in block["lines"]
        ).strip()
        if not text:
            continue

        x0, y0, x1, y1 = block["bbox"]
        footer = (
            y0 >= page.rect.height * 0.9
            and abs((x0 + x1) / 2 - page.rect.width / 2)
            <= page.rect.width * 0.15
            and y1 - y0 < page.rect.height * 0.05
            and len(text) <= 12
        )
        if not footer:
            body_blocks.append(text)

    return "\n\n".join(body_blocks)

def extract_chapter_documents(
    pdf_path: str | Path, *, last_page: int | None = None
) -> list[Document]:
    """按 PDF 书签提取章节；last_page 是可选的最后正文页码。"""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF 文件不存在：{path}")

    documents: list[Document] = []
    with pymupdf.open(path) as pdf:
        if last_page is not None and not 1 <= last_page <= len(pdf):
            raise ValueError(f"last_page 必须在 1 到 {len(pdf)} 之间")

        toc = pdf.get_toc()
        for index, (level, title, start_page) in enumerate(toc):
            heading = _CHAPTER_HEADING.match(title.strip())
            if heading is None or start_page < 1:
                continue
            if last_page is not None and start_page > last_page:
                break

            end_page = last_page or len(pdf)
            for next_level, _, next_page in toc[index + 1:]:
                if next_level <= level and next_page > start_page:
                    end_page = min(end_page, next_page - 1)
                    break

            parts = [
                text
                for page_index in range(start_page - 1, end_page)
                if (text := _clean_page_text(pdf[page_index]))
            ]
            if parts:
                documents.append(
                    Document(
                        page_content="\n".join(parts),
                        metadata={
                            "source": str(path.resolve()),
                            "chapter_number": _chapter_number(heading["number"]),
                            "chapter_title": " ".join(
                                heading["title"].split()
                            ) or title.strip(),
                            "start_page": start_page,
                            "end_page": end_page,
                        },
                    )
                )

    if not documents:
        raise ValueError(f"PDF 没有可用的章节书签：{path}")
    return documents


if __name__ == "__main__":
    pdf_path = (
        Path(__file__).resolve().parents[2]
        / "resources/books/DreamofTheRedChamber.pdf"
    )
    chapters = extract_chapter_documents(pdf_path, last_page=1313)

    for label, chapter in (
        ("第一回", chapters[0]),
        ("中间一回", chapters[len(chapters) // 2]),
        ("最后一回", chapters[-1]),
    ):
        content = "".join(chapter.page_content.split())
        middle = max(0, (len(content) - 100) // 2)
        print(f"\n{label}：{chapter.metadata}")
        for position, sample in (
            ("前 100 字", content[:100]),
            ("中间 100 字", content[middle:middle + 100]),
            ("后 100 字", content[-100:]),
        ):
            print(f"\n{position}：{sample}")
