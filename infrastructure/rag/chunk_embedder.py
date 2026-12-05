from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def embed_chunks(
    chunks: Sequence[Document], model: Embeddings
) -> list[list[float]]:
    """按分片顺序生成向量。"""
    if not chunks:
        return []

    vectors = model.embed_documents(
        [chunk.page_content for chunk in chunks]
    )
    if len(vectors) != len(chunks):
        raise ValueError("向量数量与分片数量不一致")
    return vectors
