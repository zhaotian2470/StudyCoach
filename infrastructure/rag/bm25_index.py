import jieba
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list[str]:
    """用 jieba 分词，并去掉空白和标点。"""
    return [
        token.lower()
        for token in jieba.lcut(text)
        if token.strip() and any(char.isalnum() for char in token)
    ]


class BM25Index:
    def __init__(self, documents: list[Document]) -> None:
        if not documents:
            raise ValueError("documents 不能为空")

        self.documents = tuple(documents)
        tokenized = [_tokenize(doc.page_content) for doc in self.documents]
        if not any(tokenized):
            raise ValueError("documents 中没有可索引的文本")

        self._token_sets = tuple(frozenset(tokens) for tokens in tokenized)
        self._bm25 = BM25Okapi(tokenized)

    def search(
        self, query: str, k: int = 10, *, source: str | None = None
    ) -> list[Document]:
        """按 BM25 分数返回与查询词及来源匹配的文档。"""
        if k <= 0:
            raise ValueError("k 必须大于 0")
        if source is not None and not source.strip():
            raise ValueError("source 不能为空")

        tokens = _tokenize(query)
        if not tokens:
            return []

        query_terms = set(tokens)
        scores = self._bm25.get_scores(tokens)
        matches = (
            index
            for index, terms in enumerate(self._token_sets)
            if terms & query_terms
            and (source is None or self.documents[index].metadata.get("source") == source)
        )
        ranked = sorted(matches, key=lambda index: (-scores[index], index))
        return [self.documents[index] for index in ranked[:k]]


if __name__ == "__main__":
    from infrastructure.rag.book_info.book_catalog import (
        DREAM_OF_THE_RED_CHAMBER,
        JOURNEY_TO_THE_WEST,
        get_all_books,
    )
    from infrastructure.rag.chunker.factory import create_chunker
    from infrastructure.rag.extractor.factory import create_extractor

    cases = {
        DREAM_OF_THE_RED_CHAMBER: ("林黛玉", 120),
        JOURNEY_TO_THE_WEST: ("孙悟空", 101),
    }
    all_chunks = []
    prepared = []
    for book in get_all_books():
        chapters = create_extractor(book).extract()
        chunks = create_chunker(book, chapters).chunk()
        all_chunks.extend(chunks)
        if book in cases:
            query, expected_chapters = cases[book]
            prepared.append((book, query, expected_chapters, len(chapters), len(chunks)))

    index = BM25Index(all_chunks)
    for book, query, expected_chapters, chapter_count, chunk_count in prepared:
        source = str(book.path.resolve())
        results = index.search(query, k=10, source=source)
        assert chapter_count == expected_chapters
        assert results, f"未找到“{query}”"
        assert all(query in result.page_content for result in results)
        assert all(result.metadata["source"] == source for result in results)

        print(
            f"《{book.title}》索引章节：{chapter_count}，"
            f"分片：{chunk_count}，命中：{len(results)}"
        )
        for result in results:
            print(f"第{result.metadata['chapter_number']}回：{result.page_content[:120]}")
