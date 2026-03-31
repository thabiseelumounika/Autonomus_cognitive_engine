from langgraph.graph import StateGraph, START, END
from typing import TypedDict, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

class AgentState(TypedDict):
    messages: List[BaseMessage]

from utils import safe_print

def summarization_node(state: AgentState):
    messages = state['messages']
    task = messages[-1].content
    
    safe_print("📝 Summarization Agent Working...")
    # Simple mock summarization logic (can be replaced with LLM later)
    summary_text = f"Summary: {task.strip().capitalize()} is an important concept that can be explained briefly for better understanding."
    
    return {"messages": [AIMessage(content=summary_text)]}

# Build the graph
builder = StateGraph(AgentState)
builder.add_node("summarize", summarization_node)
builder.add_edge(START, "summarize")
builder.add_edge("summarize", END)

summarization_agent = builder.compile()
