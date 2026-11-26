from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command

from prompts.prompts_essay import (
    LATEST_ESSAY_FEEDBACK_SYSTEM_PROMPT,
    LATEST_ESSAY_REVISION_SYSTEM_PROMPT,
)
from tools.tools_model import create_chat_model

MAX_ITERATIONS = 3

class WriteCraftState(MessagesState, total=False):
    iteration_count: int
    essay_title: str
    essay_requirements: str
    grade_level: str

llm = create_chat_model()

def check_iteration_count(state: WriteCraftState) -> Command:
    if state.get("iteration_count", 0) >= MAX_ITERATIONS:
        return Command(goto=END)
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
    reply = llm.invoke([instruction, *state["messages"]])
    return {
        "messages": [reply],
        "iteration_count": state.get("iteration_count", 0) + 1,
    }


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
    return {"messages": [reply]}


# 构建graph
builder = StateGraph(WriteCraftState)

builder.add_node("check_iteration_count", check_iteration_count)
builder.add_node("give_feedback_on_latest_essay", give_feedback_on_latest_essay)
builder.add_node("revise_latest_essay", revise_latest_essay)

builder.add_edge(START, "give_feedback_on_latest_essay")
builder.add_edge("give_feedback_on_latest_essay", "revise_latest_essay")
builder.add_edge("revise_latest_essay", "check_iteration_count")

graph = builder.compile()

# 测试代码
if __name__ == "__main__":
    user_input = (
        "春天来了，万物复苏。小草从地下探出头来，嫩绿嫩绿的。树木长出了新芽，五颜六色的花朵竞相开放。"
        "小鸟在枝头唱着动听的歌，好像在欢迎春天的到来。"
        "星期天，我和爸爸妈妈去公园散步。微风轻轻吹过，花香扑鼻而来，让人心情愉快。"
        "春天真美啊！我爱这充满生机的春天！"
    )
    print(user_input + "\n", flush=True)
    for update in graph.stream({
        "messages": [("user", user_input)],
        "grade_level": "初中一年级",
        "essay_title": "春天",
        "essay_requirements": "字数要求：100字左右",
    }, stream_mode="updates"):
        for node_name, node_update in update.items():
            if isinstance(node_update, dict):
                for message in node_update.get("messages", []):
                    print(f"[{node_name}]\n{message.content}\n", flush=True)
