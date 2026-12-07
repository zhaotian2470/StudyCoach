"""限制单个用户回合的工具调用次数。"""

from collections.abc import Sequence
from functools import wraps

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage


def limit_tool_calls_per_turn(
    max_calls,
    *,
    tool_model,
    fallback_model,
    system_message: SystemMessage,
    limit_message: SystemMessage,
):
    """限制聊天节点在单个用户回合中的工具调用次数。"""
    def decorator(get_messages):
        @wraps(get_messages)
        def wrapper(state):
            messages = state["messages"]
            used = count_tool_calls_since_last_user(messages)
            remaining = max(0, max_calls - used)
            prompt = [system_message, *get_messages(state)]

            if remaining:
                response = tool_model.invoke(prompt)
            else:
                prompt.insert(1, limit_message)
                response = fallback_model.invoke(prompt)

            return {"messages": [limit_response_tool_calls(response, remaining)]}

        return wrapper

    return decorator


def count_tool_calls_since_last_user(messages: Sequence[BaseMessage]) -> int:
    """计算最近一条用户消息之后请求的工具调用次数。"""
    last_user_index = max(
        (i for i, message in enumerate(messages) if isinstance(message, HumanMessage)),
        default=-1,
    )
    return sum(
        len(message.tool_calls)
        for message in messages[last_user_index + 1 :]
        if isinstance(message, AIMessage)
    )


def limit_response_tool_calls(response: AIMessage, remaining: int) -> AIMessage:
    """只保留剩余额度内的工具调用。"""
    if remaining < 0:
        raise ValueError("remaining 不能为负数")
    if len(response.tool_calls) <= remaining:
        return response
    return response.model_copy(
        update={"tool_calls": response.tool_calls[:remaining]}
    )
