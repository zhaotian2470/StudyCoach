import mimetypes
import base64

from pathlib import Path
from typing import TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from prompts.prompts_essay import (
    REVIEW_ANNOTATION_SYSTEM_PROMPT,
    OCR_SYSTEM_PROMPT,
    INITIAL_ESSAY_GENERATION_SYSTEM_PROMPT,
    REVISION_FEEDBACK_SYSTEM_PROMPT,
    ESSAY_REVISION_SYSTEM_PROMPT,
)
from tools.tools_essay_review_html import build_essay_review_html
from tools.tools_env import load_env, query_env_value_positive_int
from tools.tools_model import create_chat_model, create_ocr_model

load_env()

# 最大修订轮数
MAX_REVISION_ROUNDS = query_env_value_positive_int("MAX_REVISION_ROUNDS")

# 输入长度上限
MAX_ESSAY_TITLE_LENGTH = query_env_value_positive_int("MAX_ESSAY_TITLE_LENGTH")
MAX_ESSAY_REQUIREMENTS_LENGTH = query_env_value_positive_int("MAX_ESSAY_REQUIREMENTS_LENGTH")
MAX_GRADE_LEVEL_LENGTH = query_env_value_positive_int("MAX_GRADE_LEVEL_LENGTH")
MAX_IMAGES_BASE64_SIZE = query_env_value_positive_int("MAX_IMAGES_BASE64_SIZE")

# 缺省值
DEFAULT_GRADE_LEVEL = "初中一年级"
DEFAULT_ESSAY_TITLE = "未提供"
DEFAULT_ESSAY_REQUIREMENTS = "未提供"

class EssayRevisionFeedback(BaseModel):
    """作文修订反馈意见"""
    has_feedback: bool = Field(description="当前稿是否有具体且值得修改的问题")
    feedback_text: str = Field(description="反馈意见；无需修改时填写“无需修改”")

class EssayReviewAnnotation(BaseModel):
    """单条批注"""
    quote: str = Field(description="原稿中连续且逐字一致的短句；通用批注可留空")
    comment: str = Field(description="针对此处的简洁批注，说明实际改动及效果，或尚未解决的问题")

class EssayReviewAnnotationResult(BaseModel):
    """批注集合"""
    annotations: list[EssayReviewAnnotation] = Field(description="按原稿出现顺序排列的批注")

class InitialEssayImage(TypedDict):
    """包含原始作文的图片"""
    image_file_name: str
    image_base64: str

class WritingCoachState(MessagesState, total=False):
    """写作教练状态"""
    essay_title: str                    # 参数输入，作文标题
    essay_requirements: str             # 参数输入，作文要求
    grade_level: str                    # 参数输入，年级，例如 初中一年级
    images: list[InitialEssayImage]     # 参数输入，按作文页序排列的图片列表
    has_feedback: bool                  # 内部使用，是否有反馈意见
    iteration_count: int                # 内部使用，迭代次数
    review_html: str                    # 可独立打开的作文对照 HTML

llm = create_chat_model()
ocr_model = create_ocr_model()

def validate_input(state: WritingCoachState) -> dict:
    """在调用模型前验证输入长度"""
    text_limits = (
        ("essay_title", MAX_ESSAY_TITLE_LENGTH),
        ("essay_requirements", MAX_ESSAY_REQUIREMENTS_LENGTH),
        ("grade_level", MAX_GRADE_LEVEL_LENGTH),
    )
    for field, limit in text_limits:
        value = state.get(field)
        if value is None:
            continue
        if not isinstance(value, str):
            raise ValueError(f"{field} 必须是字符串")
        if len(value) > limit:
            raise ValueError(f"{field} 不能超过 {limit} 字")

    images = state.get("images") or []
    if not isinstance(images, list):
        raise ValueError("images 必须是列表")
    total_size = 0
    for index, image in enumerate(images, start=1):
        if not isinstance(image, dict) or not isinstance(image.get("image_base64"), str):
            raise ValueError(f"第 {index} 张图片的 image_base64 必须是字符串")
        try:
            total_size += len(image["image_base64"].encode("ascii"))
        except UnicodeEncodeError as error:
            raise ValueError(f"第 {index} 张图片的 image_base64 包含非 ASCII 字符") from error
        if total_size > MAX_IMAGES_BASE64_SIZE:
            raise ValueError(f"图片 Base64 数据总大小不能超过 {MAX_IMAGES_BASE64_SIZE} 字节")
    return {}

def extract_essay_from_image(state: WritingCoachState) -> dict:
    """状态中没有作文时，按图片顺序提取作文原文"""
    if state.get("messages"):
        return {}

    images = state.get("images")
    if not images:
        return {}

    content = []
    if len(images) > 1:
        content.append({
            "type": "text",
            "text": "这些图片按顺序组成同一篇作文。请按图片顺序识别；跨图片延续的段落保持连续，不要重复正文。",
        })
    for index, image in enumerate(images, start=1):
        if not isinstance(image, dict) or not image.get("image_file_name") or not image.get("image_base64"):
            raise ValueError(f"第 {index} 张图片缺少 image_file_name 或 image_base64")
        image_file_name = image["image_file_name"]
        mime_type = mimetypes.guess_type(image_file_name)[0]
        if not mime_type or not mime_type.startswith("image/"):
            raise ValueError(f"无法根据文件名识别图片类型：{image_file_name}")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{image['image_base64']}"},
        })

    response = ocr_model.invoke([
        SystemMessage(content=OCR_SYSTEM_PROMPT),
        HumanMessage(content=content),
    ])
    essay_text = response.text.strip()
    if not essay_text:
        raise ValueError("未能从图片中提取作文文字")
    return {"messages": [HumanMessage(content=essay_text)]}

def generate_initial_essay(state: WritingCoachState) -> dict:
    """生成作文初稿"""
    """生成条件：状态中没有作文"""
    if state.get("messages"):
        return {}
    instruction = SystemMessage(
        content=INITIAL_ESSAY_GENERATION_SYSTEM_PROMPT.format(
            grade_level=state.get("grade_level", DEFAULT_GRADE_LEVEL),
            essay_title=state.get("essay_title", DEFAULT_ESSAY_TITLE),
            essay_requirements=state.get("essay_requirements", DEFAULT_ESSAY_REQUIREMENTS),
        )
    )
    return {"messages": [HumanMessage(content=llm.invoke([instruction]).content)]}

def check_revision_round_limit(state: WritingCoachState) -> Command:
    """检查是否达到最大修订轮数"""
    if state.get("iteration_count", 0) >= MAX_REVISION_ROUNDS:
        return Command(goto="generate_essay_review_html")
    return Command(goto="generate_revision_feedback")

def generate_revision_feedback(state: WritingCoachState) -> dict:
    """生成修订反馈意见："""
    instruction = SystemMessage(
        content=REVISION_FEEDBACK_SYSTEM_PROMPT.format(
            grade_level=state.get("grade_level", DEFAULT_GRADE_LEVEL),
            essay_title=state.get("essay_title", DEFAULT_ESSAY_TITLE),
            essay_requirements=state.get("essay_requirements", DEFAULT_ESSAY_REQUIREMENTS),
        )
    )
    feedback = (llm.with_structured_output(EssayRevisionFeedback, method="function_calling")
                .invoke([instruction, *state["messages"]]))
    return {
        "messages": [AIMessage(content=feedback.feedback_text)],
        "has_feedback": feedback.has_feedback,
    }

def check_revision_needed(state: WritingCoachState) -> Command:
    """根据反馈判断是否需要继续修订作文"""
    if not state.get("has_feedback", True):
        return Command(goto="generate_essay_review_html")
    return Command(goto="revise_essay")

def revise_essay(state: WritingCoachState) -> dict:
    """修改作文"""
    instruction = SystemMessage(
        content=ESSAY_REVISION_SYSTEM_PROMPT.format(
            grade_level=state.get("grade_level", DEFAULT_GRADE_LEVEL),
            essay_title=state.get("essay_title", DEFAULT_ESSAY_TITLE),
            essay_requirements=state.get("essay_requirements", DEFAULT_ESSAY_REQUIREMENTS),
        )
    )
    swapped_types = {"human": AIMessage, "ai": HumanMessage}
    messages = [
        swapped_types[message.type](content=message.content)
        if message.type in swapped_types else message
        for message in state["messages"]
    ]
    reply = HumanMessage(content=llm.invoke([instruction, *messages]).content)
    return {
        "messages": [reply],
        "iteration_count": state.get("iteration_count", 0) + 1,
    }

def generate_essay_review_html(state: WritingCoachState) -> dict:
    """生成HTML版本的review"""
    essays = [
        message.content
        for message in state["messages"]
        if isinstance(message, HumanMessage) and isinstance(message.content, str)
    ]
    if not essays or not essays[0].strip():
        return {"review_html": ""}

    feedback = [
        message.content
        for message in state["messages"]
        if isinstance(message, AIMessage)
    ]
    original, final = essays[0], essays[-1]
    if original == final:
        annotations = []
    else:
        instruction = SystemMessage(
            content=REVIEW_ANNOTATION_SYSTEM_PROMPT.format(
                grade_level=state.get("grade_level", DEFAULT_GRADE_LEVEL),
                essay_title=state.get("essay_title", DEFAULT_ESSAY_TITLE),
                essay_requirements=state.get("essay_requirements", DEFAULT_ESSAY_REQUIREMENTS),
            )
        )
        feedback_text = "\n".join(feedback)
        review = llm.with_structured_output(
            EssayReviewAnnotationResult, method="function_calling"
        ).invoke([
            instruction,
            HumanMessage(content=(
                f"原始作文：\n{original}\n\n"
                f"最终作文：\n{final}\n\n"
                f"历轮修改意见：\n{feedback_text}"
            )),
        ])
        annotations = [(item.quote, item.comment) for item in review.annotations]

    review_html = build_essay_review_html(
        original=original,
        final=final,
        annotations=annotations,
        essay_title=state.get("essay_title", ""),
    )
    return {"review_html": review_html}


# 构建graph
builder = StateGraph(WritingCoachState)

builder.add_node("validate_input", validate_input)
builder.add_node("extract_essay_from_image", extract_essay_from_image)
builder.add_node("generate_initial_essay", generate_initial_essay)
builder.add_node("check_revision_round_limit", check_revision_round_limit)
builder.add_node("generate_revision_feedback", generate_revision_feedback)
builder.add_node("check_revision_needed", check_revision_needed)
builder.add_node("revise_essay", revise_essay)
builder.add_node("generate_essay_review_html", generate_essay_review_html)

builder.add_edge(START, "validate_input")
builder.add_edge("validate_input", "extract_essay_from_image")
builder.add_edge("extract_essay_from_image", "generate_initial_essay")
builder.add_edge("generate_initial_essay", "check_revision_round_limit")
builder.add_edge("generate_revision_feedback", "check_revision_needed")
builder.add_edge("revise_essay", "check_revision_round_limit")
builder.add_edge("generate_essay_review_html", END)

graph = builder.compile()

# 测试代码
if __name__ == "__main__":
    # 测试场景：作文在图片中
    image_paths = [Path("/Users/zhaotian/Downloads/essay.jpeg")]
    param = {
        "grade_level": "初中一年级",
        "essay_title": "那一刻，我真后悔",
        "essay_requirements": "字数要求：600字左右",
        "images": [
            {
                "image_file_name": image_path.name,
                "image_base64": base64.b64encode(image_path.read_bytes()).decode("ascii"),
            }
            for image_path in image_paths
        ],
    }
    for update in graph.stream(param, stream_mode="updates"):
        for node_name, node_update in update.items():
            if isinstance(node_update, dict):
                for message in node_update.get("messages", []):
                    print(f"[{node_name}]\n{message.content}\n", flush=True)

                if node_name == "generate_essay_review_html" and node_update.get("review_html"):
                    review_path = image_paths[0].with_suffix(".review.html")
                    review_path.write_text(node_update["review_html"], encoding="utf-8")
                    print(f"作文对照页已保存：{review_path}", flush=True)

    # 测试代码：包括作文文本
    user_input = (
        "春天来了，万物复苏。小草从地下探出头来，嫩绿嫩绿的。树木长出了新芽，五颜六色的花朵竞相开放。"
        "小鸟在枝头唱着动听的歌，好像在欢迎春天的到来。"
        "星期天，我和爸爸妈妈去公园散步。微风轻轻吹过，花香扑鼻而来，让人心情愉快。"
        "春天真美啊！我爱这充满生机的春天！"
    )
    print(user_input + "\n", flush=True)
    param = {
        "messages": [("user", user_input)],
        "grade_level": "初中一年级",
        "essay_title": "春天",
        "essay_requirements": "字数要求：100字左右",
    }
    for update in graph.stream(param, stream_mode="updates"):
        for node_name, node_update in update.items():
            if isinstance(node_update, dict):
                for message in node_update.get("messages", []):
                    print(f"[{node_name}]\n{message.content}\n", flush=True)
