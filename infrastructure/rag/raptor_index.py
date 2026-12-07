"""通过语义聚类和递归摘要构建 RAPTOR 索引节点。"""

from collections.abc import Sequence
from math import ceil

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from sklearn.cluster import KMeans

from infrastructure.pg.table_embedding_books import generate_embedding_books_id
from infrastructure.rag.chunk_embedder import embed_chunks


def _cluster(vectors: Sequence[Sequence[float]], max_children: int) -> list[list[int]]:
    """按向量语义分组，返回每组在原始 vectors 中的索引。

    每组最多包含 max_children 个向量；数量未超限时直接返回单组。
    """
    count = len(vectors)
    if count <= max_children:
        return [list(range(count))]

    matrix = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    # 归一化使聚类主要依据向量方向；下限避免零向量导致除零。
    normalized = matrix / np.maximum(norms, 1e-12)
    # 聚类数不超过不同归一化向量的数量。
    cluster_count = min(ceil(count / max_children), len(np.unique(normalized, axis=0)))
    labels = KMeans(
        n_clusters=cluster_count, random_state=0, n_init=10
    ).fit_predict(normalized)
    groups = [
        [index for index, label in enumerate(labels) if label == cluster]
        for cluster in sorted(set(labels))
    ]
    # 单个聚类仍可能超限，按原始索引顺序切成多组。
    return [
        group[start:start + max_children]
        for group in groups
        for start in range(0, len(group), max_children)
    ]


def build_raptor_index(
    chunks: Sequence[Document],
    embedding_model: Embeddings,
    chat_model: BaseChatModel,
    *,
    max_children: int = 8,
    max_levels: int = 6,
) -> tuple[list[Document], list[list[float]]]:
    """保留原始分片，并逐层聚类、摘要、向量化。

    Args:
        chunks: 原始文档分片，作为 RAPTOR 的叶节点。
        embedding_model: 为叶节点和摘要节点生成向量的模型。
        chat_model: 根据同组子节点生成摘要的模型。
        max_children: 每组允许的最多子节点数。
        max_levels: 最多生成的摘要层数。

    Returns:
        节点及其向量；两个列表按位置一一对应，叶节点排在摘要节点之前。
    """
    if max_children < 2 or max_levels < 1:
        raise ValueError("max_children 至少为 2，max_levels 至少为 1")
    if not chunks:
        return [], []

    # 复制原始分片，避免向调用方传入的 Document 写入层级元数据。
    leaves = [
        Document(
            page_content=chunk.page_content,
            metadata={**chunk.metadata, "raptor_level": 0},
        )
        for chunk in chunks
    ]
    nodes = leaves.copy()
    vectors = embed_chunks(leaves, embedding_model)
    current_nodes, current_vectors = leaves, vectors

    # 每轮只聚合上一层节点，直到只剩一个节点或达到层数上限。
    for level in range(1, max_levels + 1):
        if len(current_nodes) == 1:
            break

        grouped_children = [
            [current_nodes[index] for index in indices]
            for indices in _cluster(current_vectors, max_children)
        ]
        system_message = SystemMessage(
            content="请根据这一组文本写一段不超过 600 字的准确摘要；"
            "保留人物、事件和关键关系，不添加原文没有的信息。"
        )
        prompts = [
            [system_message] + [
                HumanMessage(
                    content=f"[{child.metadata.get('chapter_title', '')}] "
                    f"{child.page_content}"
                )
                for child in children
            ]
            for children in grouped_children
        ]
        responses = chat_model.batch(prompts, config={"max_concurrency": 4})
        print(
            f"RAPTOR 第 {level} 层：已生成 {len(responses)} 组摘要，开始整理摘要节点。",
            flush=True,
        )

        summaries = []
        for group_index, (children, response) in enumerate(
            zip(grouped_children, responses, strict=True)
        ):
            if not isinstance(response.content, str) or not response.content.strip():
                raise ValueError("RAPTOR 摘要模型返回了空内容或非文本内容")

            # 汇总子节点涉及的章节，供摘要标注章节范围。
            chapter_numbers = sorted({
                number
                for child in children
                for number in child.metadata.get(
                    "chapter_numbers", [child.metadata["chapter_number"]]
                )
            })
            # 保存子节点 ID，便于从摘要追溯到其来源节点。
            summaries.append(Document(
                page_content=response.content.strip(),
                metadata={
                    "source": children[0].metadata["source"],
                    "chapter_number": chapter_numbers[0]
                    if len(chapter_numbers) == 1 else 0,
                    "chapter_numbers": chapter_numbers,
                    "chapter_title": children[0].metadata.get("chapter_title", "")
                    if len(chapter_numbers) == 1 else "跨章节摘要",
                    "chunk_index": f"raptor:{level}:{group_index}",
                    "content_type": "summary",
                    "raptor_level": level,
                    "raptor_child_ids": [
                        generate_embedding_books_id(child) for child in children
                    ],
                },
            ))

        summary_vectors = embed_chunks(summaries, embedding_model)
        # 节点与向量同步追加，保持返回列表的位置对应关系。
        nodes.extend(summaries)
        vectors.extend(summary_vectors)
        current_nodes, current_vectors = summaries, summary_vectors

    return nodes, vectors
