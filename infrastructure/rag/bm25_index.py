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

    def search(self, query: str, k: int = 10) -> list[Document]:
        """按 BM25 分数返回与查询词匹配的文档。"""
        if k <= 0:
            raise ValueError("k 必须大于 0")

        tokens = _tokenize(query)
        if not tokens:
            return []

        query_terms = set(tokens)
        scores = self._bm25.get_scores(tokens)
        matches = (
            index
            for index, terms in enumerate(self._token_sets)
            if terms & query_terms
        )
        ranked = sorted(matches, key=lambda index: (-scores[index], index))
        return [self.documents[index] for index in ranked[:k]]


if __name__ == "__main__":
    from pathlib import Path

    from document_chunker import chunk_chapter_documents
    from pdf_extractor import extract_chapter_documents

    pdf_path = (
        Path(__file__).resolve().parents[2]
        / "resources/books/DreamofTheRedChamber.pdf"
    )
    chapters = extract_chapter_documents(pdf_path, last_page=1313)
    chunks = chunk_chapter_documents(chapters)
    index = BM25Index(chunks)

    results = index.search("林黛玉", k=300)
    assert results, "未找到“林黛玉”"
    assert len(chapters) == 120
    assert all("林黛玉" in result.page_content for result in results)

    print(f"索引章节：{len(chapters)}，分片：{len(chunks)}，命中：{len(results)}")
    for result in results:
        print(f"第{result.metadata['chapter_number']}回：{result.page_content[:120]}")
