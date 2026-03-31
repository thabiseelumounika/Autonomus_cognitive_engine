from langgraph.graph import StateGraph, START, END
from typing import TypedDict, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

class AgentState(TypedDict):
    messages: List[BaseMessage]

from utils import safe_print, get_llm

def summarization_node(state: AgentState):
    messages = state['messages']
    task = messages[-1].content
    
    safe_print("📝 Summarization Agent Working...")
    
    # Use dynamic LLM
    llm = get_llm(temperature=0)
    
    template = """You are a summarization expert. Provide a concise summary of the following content:
    {content}
    
    Summary should be clear and professional.
    """
    
    try:
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | llm | StrOutputParser()
        response = chain.invoke({"content": task})
        return {"messages": [AIMessage(content=response)]}
    except Exception as e:
        return {"messages": [AIMessage(content=f"Error in Summarization Agent: {str(e)}")]}

# Build the graph
builder = StateGraph(AgentState)
builder.add_node("summarize", summarization_node)
builder.add_edge(START, "summarize")
builder.add_edge("summarize", END)

summarization_agent = builder.compile()
