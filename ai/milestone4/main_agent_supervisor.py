from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import TypedDict, Annotated, List, Literal
from langgraph.graph.message import add_messages
import os
from dotenv import load_dotenv
from registry import AGENT_REGISTRY
from utils import safe_print

load_dotenv()

# Configuration
CURRENT_MODEL = os.getenv("OLLAMA_MODEL", "phi3")

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    next: str
    plan: str

# Nodes
def planner_node(state: AgentState):
    """Creates a plan based on the user input."""
    last_message = state["messages"][-1].content
    safe_print("🗓️ Planner: Creating execution plan...")
    
    llm = ChatOllama(model=CURRENT_MODEL, temperature=0)
    template = """You are a strategic planner. Based on the User Input, create a simple plan.
    Available Agents: todo, summarization, search.
    
    User Input: {input}
    
    If the user wants a list and a summary, plan: '1. todo, 2. summarization'.
    If the user just wants a summary, plan: '1. summarization'.
    If the user wants to search, plan: '1. search'.
    
    Output ONLY the plan steps.
    """
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm | StrOutputParser()
    plan = chain.invoke({"input": last_message})
    
    return {"plan": plan}

def supervisor_node(state: AgentState):
    """Decides the next agent to call based on the plan and history."""
    messages = state["messages"]
    plan = state.get("plan", "")
    
    safe_print("🤖 Supervisor: Orchestrating next step...")
    
    llm = ChatOllama(model=CURRENT_MODEL, temperature=0)
    template = """You are an agent supervisor. 
    Plan: {plan}
    History: {history}
    
    Decide the next agent to call (todo, summarization, search) or 'FINISH' if the plan is complete.
    If 'todo' was just called and the plan includes summarization, call 'summarization'.
    
    Response ONLY with the agent name or FINISH.
    """
    # Simple history summary for the supervisor
    history = "\n".join([f"{m.type}: {m.content[:50]}..." for m in messages[-2:]])
    
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm | StrOutputParser()
    next_agent = chain.invoke({"plan": plan, "history": history}).strip().lower()
    
    # Validation
    if "todo" in next_agent: next_agent = "todo"
    elif "summarization" in next_agent: next_agent = "summarization"
    elif "search" in next_agent: next_agent = "search"
    else: next_agent = "finish"
    
    return {"next": next_agent}

def call_agent_node(state: AgentState):
    """Invokes the selected sub-agent."""
    agent_name = state["next"]
    last_content = state["messages"][-1].content
    
    safe_print(f"🔁 Calling Agent: {agent_name}...")
    
    if agent_name in AGENT_REGISTRY:
        agent = AGENT_REGISTRY[agent_name]
        # Pass the last message content as the task
        result = agent.invoke({"messages": [HumanMessage(content=last_content)]})
        return {"messages": [AIMessage(content=result["messages"][-1].content)]}
    
    return {"messages": [AIMessage(content=f"Error: Agent {agent_name} not found.")]}

# Conditional Logic
def route_next(state: AgentState):
    if state["next"] == "finish":
        return END
    return "agent"

# Build Graph
builder = StateGraph(AgentState)
builder.add_node("planner", planner_node)
builder.add_node("supervisor", supervisor_node)
builder.add_node("agent", call_agent_node)

builder.add_edge(START, "planner")
builder.add_edge("planner", "supervisor")

builder.add_conditional_edges("supervisor", route_next, {
    "agent": "agent",
    END: END
})

builder.add_edge("agent", "supervisor") # Loop back to supervisor

graph = builder.compile()

def main():
    safe_print("🚀 Supervisor Agent Started")
    while True:
        user_input = input("\n🧠 Enter task: ")
        if user_input.lower() in ["quit", "exit"]: break
        
        initial_state = {"messages": [HumanMessage(content=user_input)]}
        for event in graph.stream(initial_state):
            pass
        
        print("\n✅ Task Completed.")

if __name__ == "__main__":
    main()
