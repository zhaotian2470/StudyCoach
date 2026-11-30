import mimetypes
import base64

from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from prompts.prompts_essay import (
    REVIEW_ANNOTATION_SYSTEM_PROMPT,
    OCR_SYSTEM_PROMPT,
    INITIAL_ESSAY_GENERATION_SYSTEM_PROMPT,
    LATEST_ESSAY_FEEDBACK_SYSTEM_PROMPT,
    LATEST_ESSAY_REVISION_SYSTEM_PROMPT,
)
from tools.tool_html import build_essay_review_html
from tools.tools_model import create_chat_model, create_ocr_model

MAX_ITERATIONS = 3

class EssayFeedback(BaseModel):
    has_feedback: bool = Field(description="当前稿是否有具体且值得修改的问题")
    feedback_text: str = Field(description="反馈意见；无需修改时填写“无需修改”")

class ReviewAnnotation(BaseModel):
    quote: str = Field(description="原稿中连续且逐字一致的短句；通用批注可留空")
    comment: str = Field(description="针对此处的简洁批注，说明实际改动及效果，或尚未解决的问题")

class EssayReviewAnnotations(BaseModel):
    annotations: list[ReviewAnnotation] = Field(description="按原稿出现顺序排列的批注")

class WriteCraftState(MessagesState, total=False):
    essay_title: str            # 参数输入，作文标题
    essay_requirements: str     # 参数输入，作文要求
    grade_level: str            # 参数输入，年级，例如 初中一年级
    image_file_name: str        # 参数输入，图片文件名
    image_base64: str           # 参数输入，图片文件内容的 base64 字符串
    has_feedback: bool          # 内部使用，是否有反馈意见
    iteration_count: int        # 内部使用，迭代次数
    review_html: str            # 可独立打开的作文对照 HTML

llm = create_chat_model()
ocr_model = create_ocr_model()

def extract_essay_from_image_if_needed(state: WriteCraftState) -> dict:
    """没有消息且提供了图片时，提取图片中的作文文字。"""
    if state.get("messages"):
        return {}

    image_file_name = state.get("image_file_name")
    image_base64 = state.get("image_base64")
    if not image_file_name or not image_base64:
        return {}

    mime_type = mimetypes.guess_type(image_file_name)[0]
    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError(f"无法根据文件名识别图片类型：{image_file_name}")

    response = ocr_model.invoke([
        SystemMessage(content=OCR_SYSTEM_PROMPT),
        HumanMessage(content=[
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime_type};base64,{image_base64}",
                },
            },
        ])
    ])
    essay_text = response.text.strip()
    if not essay_text:
        raise ValueError("未能从图片中提取作文文字")
    return {"messages": [HumanMessage(content=essay_text)]}

def generate_initial_essay_if_needed(state: WriteCraftState) -> dict:
    """没有消息时，按作文标题和要求生成初稿"""
    if state.get("messages"):
        return {}
    instruction = SystemMessage(
        content=INITIAL_ESSAY_GENERATION_SYSTEM_PROMPT.format(
            grade_level=state.get("grade_level", "初中一年级"),
            essay_title=state.get("essay_title", "未提供"),
            essay_requirements=state.get("essay_requirements", "未提供"),
        )
    )
    return {"messages": [HumanMessage(content=llm.invoke([instruction]).content)]}

def check_feedback_end(state: WriteCraftState) -> Command:
    if state.get("iteration_count", 0) >= MAX_ITERATIONS:
        return Command(goto="generate_annotated_review")
    return Command(goto="give_feedback_on_latest_essay")

def give_feedback_on_latest_essay(state: WriteCraftState) -> dict:
    """结合聊天记录，对最后一版作文提出意见"""
    instruction = SystemMessage(
        content=LATEST_ESSAY_FEEDBACK_SYSTEM_PROMPT.format(
            grade_level=state.get("grade_level", "初中一年级"),
            essay_title=state.get("essay_title", "未提供"),
            essay_requirements=state.get("essay_requirements", "未提供"),
        )
    )
    feedback = llm.with_structured_output(
        EssayFeedback, method="function_calling"
    ).invoke([instruction, *state["messages"]])
    return {
        "messages": [AIMessage(
            content=feedback.feedback_text,
            additional_kwargs={"writecraft_feedback": True},
        )],
        "has_feedback": feedback.has_feedback,
    }

def check_revision_end(state: WriteCraftState) -> Command:
    if not state.get("has_feedback", True):
        return Command(goto="generate_annotated_review")
    return Command(goto="revise_latest_essay")

def revise_latest_essay(state: WriteCraftState) -> dict:
    """根据最新意见修改最后一版作文"""
    instruction = SystemMessage(
        content=LATEST_ESSAY_REVISION_SYSTEM_PROMPT.format(
            grade_level=state.get("grade_level", "初中一年级"),
            essay_title=state.get("essay_title", "未提供"),
            essay_requirements=state.get("essay_requirements", "未提供"),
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

def generate_annotated_review(state: WriteCraftState) -> dict:
    """根据原稿、终稿和历轮修改意见生成可交互的 HTML 对照页。"""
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
        and message.additional_kwargs.get("writecraft_feedback")
        and message.content.strip() not in ("无需修改", "请提供作文")
    ]
    original, final = essays[0], essays[-1]
    if original == final and not feedback:
        annotations = []
    else:
        instruction = SystemMessage(
            content=REVIEW_ANNOTATION_SYSTEM_PROMPT.format(
                grade_level=state.get("grade_level", "初中一年级"),
                essay_title=state.get("essay_title", "未提供"),
                essay_requirements=state.get("essay_requirements", "未提供"),
            )
        )
        review = llm.with_structured_output(
            EssayReviewAnnotations, method="function_calling"
        ).invoke([
            instruction,
            HumanMessage(content=(
                f"原始作文：\n{original}\n\n"
                f"最终作文：\n{final}\n\n"
                f"历轮修改意见：\n{chr(10).join(feedback) or '无'}"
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
builder = StateGraph(WriteCraftState)

builder.add_node("extract_essay_from_image_if_needed", extract_essay_from_image_if_needed)
builder.add_node("generate_initial_essay_if_needed", generate_initial_essay_if_needed)
builder.add_node("check_feedback_end", check_feedback_end)
builder.add_node("give_feedback_on_latest_essay", give_feedback_on_latest_essay)
builder.add_node("check_revision_end", check_revision_end)
builder.add_node("revise_latest_essay", revise_latest_essay)
builder.add_node("generate_annotated_review", generate_annotated_review)

builder.add_edge(START, "extract_essay_from_image_if_needed")
builder.add_edge("extract_essay_from_image_if_needed", "generate_initial_essay_if_needed")
builder.add_edge("generate_initial_essay_if_needed", "check_feedback_end")
builder.add_edge("give_feedback_on_latest_essay", "check_revision_end")
builder.add_edge("revise_latest_essay", "check_feedback_end")
builder.add_edge("generate_annotated_review", END)

graph = builder.compile()

# 测试代码
if __name__ == "__main__":
    MAX_ITERATIONS = 1

    image_path = Path("/Users/zhaotian/Downloads/essay.jpeg")
    param = {
        "grade_level": "初中一年级",
        "essay_title": "那一刻，我真后悔",
        "essay_requirements": "字数要求：600字左右",
        "image_file_name": image_path.name,
        "image_base64": base64.b64encode(image_path.read_bytes()).decode("ascii"),
    }
    for update in graph.stream(param, stream_mode="updates"):
        for node_name, node_update in update.items():
            if isinstance(node_update, dict):
                for message in node_update.get("messages", []):
                    print(f"[{node_name}]\n{message.content}\n", flush=True)

                if node_name == "generate_annotated_review" and node_update.get("review_html"):
                    review_path = image_path.with_suffix(".review.html")
                    review_path.write_text(node_update["review_html"], encoding="utf-8")
                    print(f"作文对照页已保存：{review_path}", flush=True)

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
