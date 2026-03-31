from langgraph.graph import StateGraph, START, END
from typing import TypedDict, List, Annotated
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

def todo_node(state: AgentState):
    messages = state['messages']
    task = messages[-1].content
    
    safe_print("📝 TODO Agent Working...")
    
    # Use dynamic LLM
    llm = get_llm(temperature=0.7)
    
    # Template for Generation
    template = """You are a productivity expert. Create a concise TODO list (max 5 items) for: {input}
    
    Format the output as a bulleted list.
    """
    
    try:
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | llm | StrOutputParser()
        response = chain.invoke({"input": task})
        return {"messages": [AIMessage(content=response)]}
    except Exception as e:
        return {"messages": [AIMessage(content=f"Error in TODO Agent: {str(e)}")]}

# Build the graph
builder = StateGraph(AgentState)
builder.add_node("generate_todo", todo_node)
builder.add_edge(START, "generate_todo")
builder.add_edge("generate_todo", END)

todo_agent = builder.compile()
