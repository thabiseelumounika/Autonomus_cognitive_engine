import warnings
# Global suppression for noise from external libraries
warnings.filterwarnings("ignore", category=ResourceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import TypedDict, Annotated, List
from langgraph.graph.message import add_messages
from registry import AGENT_REGISTRY
from file_tools import read_file, write_file
from dotenv import load_dotenv
import argparse
import os
import sys
import urllib.request
import json
import uuid
from langsmith import Client, traceable
from utils import safe_print, check_internet, get_llm

load_dotenv()

# Configuration
SHARED_FILE = "agent_outputs.txt"

# Read from env if possible, otherwise use default
CURRENT_MODEL = os.getenv("OLLAMA_MODEL", "phi3") if os.getenv("PRIMARY_LLM_PROVIDER") != "groq" else os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

# Auto-detect offline mode to prevent LangSmith DNS errors
if not check_internet():
    safe_print("📡 Internet unreachable. Disabling LangSmith tracing.")
    os.environ["LANGCHAIN_TRACING_V2"] = "false"

def parse_arguments():
    parser = argparse.ArgumentParser(description="AI Agent with Ollama/Groq")
    parser.add_argument("--model", type=str, default=CURRENT_MODEL, help="Model to use")
    parser.add_argument("--fast", action="store_true", help="Use a faster model")
    return parser.parse_args()

args = parse_arguments()

# State Definition
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    next: str
    steps: List[str]      # List of agents to call in order
    current_step: int    # Index of the current step
    decision: str
    file_path: str
    file_content: str
    todos: List[str]             # Milestone 1: Strategic Planning
    files: List[str]             # Milestone 2: Memory/File System
    sub_agent_results: dict      # Milestone 3: Delegation Results
    run_id: str                  # For LangSmith Feedback

# Helper: Connection Check
def check_ollama():
    # Only check Ollama if we are not using an external provider like Groq
    if os.getenv("PRIMARY_LLM_PROVIDER") == "groq":
        safe_print("🚀 Using Groq Cloud (Remote Model). Skipping local Ollama check.")
        return True
        
    safe_print(f"Checking Ollama connection (model: {CURRENT_MODEL})...")
    
    # Try both 127.0.0.1 and localhost. 
    hosts = ["http://127.0.0.1:11434/", "http://localhost:11434/"]
    
    for url in hosts:
        try:
            proxy_handler = urllib.request.ProxyHandler({})
            opener = urllib.request.build_opener(proxy_handler)
            with opener.open(url, timeout=5) as response:
                if response.status == 200:
                    safe_print(f"✅ Ollama connection successful via {url}")
                    return True
        except Exception as e:
            continue
            
    safe_print(f"❌ Error: Could not connect to Ollama.")
    safe_print("Tip: Make sure Ollama is running.")
    return False

# Precision Tracing Wrappers
@traceable
def write_todos_tool(content):
    """Wrapper to show 'write_todos_tool' in the trace."""
    return True

@traceable
def Delegate_task(agent_name, context):
    """Wrapper to show 'Delegate_task' in the trace."""
    if agent_name in AGENT_REGISTRY:
        agent = AGENT_REGISTRY[agent_name]
        return agent.invoke({"messages": [HumanMessage(content=context)]})
    return None

@traceable
def route_after_orchestrator(next_step):
    """Wrapper to show 'route_after_orchestrator' in the trace."""
    return next_step

# Nodes
def planner_node(state: AgentState):
    """Initial planning phase."""
    last_message = state["messages"][-1].content
    safe_print("🗓️ Planner: Analyzing request and creating a comprehensive plan...")
    
    # Initialize shared results
    write_file.invoke({"file_path": SHARED_FILE, "content": f"--- Shared Task Results ---\nOriginal Input: {last_message}\n\n"})

    llm = get_llm(temperature=0)
    template = """You are a strategic planner. Analyze the user request and delegate it to the most appropriate sub-agents or tools.
    
    Sub-Agents:
    - todo: Use for planning, breaking down topics into items, or listing steps.
    - summarization: Use for explaining topics, providing overviews, or definitions.
    - search: Use for finding latest web info or specific facts.
    
    Strategic Guidance:
    - ALWAYS generate a multi-step plan for research or broad queries.
    - The mandatory sequence for research is: 'search, todo, summarization'.
    - Order: ALWAYS 'search' -> 'todo' -> 'summarization'.
    - Limit the total number of steps to 5.

    Output Format:
    - For sub-agents: A comma-separated sequence of agent names (e.g., "todo", "summarization")
    - For direct answers: CHAT: <response>
    
    User Request: {input}
    
    Decision:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm | StrOutputParser()
    resp = chain.invoke({"input": last_message}).strip()
    
    write_todos_tool(resp)

    if resp.startswith("CHAT:"):
        return {"decision": "chat", "steps": [resp], "current_step": 0, "next": "chat_response"}
    else:
        valid_agents = ["todo", "summarization", "search"]
        parsed_steps = []
        words = resp.replace("\n", " ").replace(",", " ").split()
        for word in words:
            clean_word = word.strip().lower().strip(".:-")
            if clean_word in valid_agents:
                if clean_word not in parsed_steps:
                    parsed_steps.append(clean_word)
        if not parsed_steps: parsed_steps = ["search"]
        
        safe_print(f"📋 Plan: {' -> '.join(parsed_steps)}")
        return {"decision": "delegate", "steps": parsed_steps, "current_step": 0, "todos": parsed_steps, "next": "orchestrator"}

def orchestrator_node(state: AgentState):
    """Sequential delegation of tasks to sub-agents."""
    steps = state.get("steps", [])
    current_step = state.get("current_step", 0)
    
    if current_step < len(steps):
        agent_name = steps[current_step]
        last_user_msg = [m.content for m in state["messages"] if isinstance(m, HumanMessage)][-1]
        context = last_user_msg if len(state["messages"]) <= 1 else f"Original Task: {last_user_msg}\n\nContext: {state['messages'][-1].content}"
        
        safe_print(f"🔁 Orchestrator: Delegating to {agent_name}...")
        result = Delegate_task(agent_name, context)
        output = result["messages"][-1].content if result else "Error."
        
        # Save output
        current_content = read_file.invoke(SHARED_FILE)
        write_file.invoke({"file_path": SHARED_FILE, "content": current_content + f"\n--- Output from {agent_name} ---\n{output}\n"})
        write_file.invoke({"file_path": f"{current_step + 1}_{agent_name}_findings.txt", "content": output})
        
        sub_results = state.get("sub_agent_results", {})
        sub_results[agent_name] = output
        
        next_idx = current_step + 1
        if next_idx < len(steps):
            next_step = steps[next_idx]
            route_after_orchestrator(next_step)
            return {"next": "orchestrator", "current_step": next_idx, "sub_agent_results": sub_results, "messages": [AIMessage(content=output)]}
        else:
            route_after_orchestrator("finalizer")
            return {"next": "finalizer", "current_step": next_idx, "sub_agent_results": sub_results, "messages": [AIMessage(content=output)]}
    
    return {"next": "finalizer"}

# Supervisor logic is now merged into orchestrator_node to match the trace pattern.

# call_agent_node is removed as Delegate_task is now nested within orchestrator_node

def finalizer_node(state: AgentState):
    """Synthesis phase."""
    all_content = read_file.invoke(SHARED_FILE)
    safe_print("✨ Finalizer: Synthesizing final report...")

    template = """You are the "Master Architect" lead analyst. Transform the following raw findings into a comprehensive, high-level project synthesis report.
    
    CRITICAL STRUCTURE (Follow strictly):
    **Final Synthesis Report: [Topic Name]**
    
    **Executive Summary:**
    [A crisp 2-3 paragraph overview of the strategy and objectives.]
    
    **Key Findings:**
    1. **[Section Name]:**
       * [Bullet Point]
       * [Bullet Point]
    2. **[Section Name]:**
       ...
    
    **Comparative Analysis:**
    [Detailed comparison or benchmarking based on data.]
    
    **Risks / Limitations:**
    [Potential hurdles and mitigation strategies.]
    
    **Conclusion:**
    [Final professional wrap-up.]

    RULES:
    - Use bold headers as shown (e.g., **Executive Summary:**).
    - Use a professional, authoritative tone.
    - NEVER mention "sub-agents", "step results", or "files".

    Gathered Information:
    {results}
    
    Final Synthesis Report:"""
    
    llm = get_llm(temperature=0)
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm | StrOutputParser()
    final_output = chain.invoke({"results": all_content})
    
    # Save the final report to a file explicitly
    report_file = "final_report.md"
    write_file.invoke({"file_path": report_file, "content": final_output})
    
    return {"messages": [AIMessage(content=final_output)], "next": "reviewer", "files": state.get("files", []) + [report_file]}

def reviewer_node(state: AgentState):
    """Automatically evaluates the final report using the Task 4 rubric."""
    safe_print("⚖️ Reviewer: Automatically evaluating final report quality...")
    
    # Read the final report which was just saved
    report_content = read_file.invoke("final_report.md")
    
    template = """You are an expert AI Research Evaluator. Your goal is to assess the quality of an Autonomous Research Report.

    Required Evaluation Criteria (Score 1-5 for each):
    - Accuracy: Is the information factually correct?
    - Completeness: Did it address all parts of the TODO list?
    - Structure: Is the report professionally formatted?

    Report Content:
    {report}

    Provide your evaluation strictly in the following format:
    
    --- LLM REVIEW SCORES ---
    Accuracy: [Score]/5
    Completeness: [Score]/5
    Structure: [Score]/5

    Accuracy: [Brief explanation]
    Completeness: [Brief explanation]
    Structure: [Brief explanation]

    Final Verdict: [Concise final summary]
    Overall Score: [Percentage]%
    """
    
    llm = get_llm(temperature=0)
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm | StrOutputParser()
    evaluation = chain.invoke({"report": report_content})

    # Programmatic Score Calculation
    import re
    scores_regex = re.findall(r"(?:Accuracy|Completeness|Structure):\s*([\d.]+)/5", evaluation)
    if len(scores_regex) >= 3:
        try:
            numeric_scores = [float(s) for s in scores_regex[:3]]
            total_score = sum(numeric_scores)
            percentage = (total_score / 15) * 100
            
            # Ensure the percentage shown in the final output is the calculated one
            if f"Overall Score: {percentage:.1f}%" not in evaluation:
                 evaluation = re.sub(r"Overall Score:.*", f"Overall Score: {percentage:.1f}%", evaluation)
        except Exception as e:
            safe_print(f"⚠️ Warning: Could not calculate programmatic score: {e}")
    
    # Save evaluation to file
    write_file.invoke({"file_path": "evaluation_results.txt", "content": evaluation})
    safe_print("📁 Evaluation report saved to: evaluation_results.txt")
    
    # NEW: Log scores to LangSmith as technical feedback
    if os.getenv("LANGCHAIN_TRACING_V2") == "true" and state.get("run_id"):
        try:
            client = Client()
            scores = {}
            # Basic parsing of "Criterion: X/5"
            for line in evaluation.split("\n"):
                if ":" in line and "/5" in line:
                    key = line.split(":")[0].strip("- *").lower()
                    try:
                        score_val = int(line.split(":")[1].split("/")[0].strip())
                        scores[key] = score_val
                    except: continue
            
            for key, val in scores.items():
                if key in ["accuracy", "completeness", "structure"]:
                    client.create_feedback(
                        state["run_id"],
                        key=key,
                        score=val/5.0, # Normalize to 0-1
                        comment=f"Automated evaluation: {val}/5"
                    )
            safe_print("📊 Evaluation scores synced to LangSmith.")
        except Exception as e:
            safe_print(f"⚠️ Failed to sync feedback to LangSmith: {e}")
    
    return {"messages": [AIMessage(content=evaluation)], "next": "finish"}

def file_op_node(state: AgentState):
    steps = state.get("steps", [])
    plan = steps[0] if steps else ""
    safe_print(f"📂 Executing File Operation...")
    
    # Track files accessed/written
    current_files = state.get("files", [])
    if "READ_FILE" in plan:
        path = plan.split("READ_FILE:")[1].strip()
        result = read_file.invoke(path)
        if path not in current_files: current_files.append(path)
    elif "WRITE_FILE" in plan:
        # Improved parsing for WRITE_FILE: path | content
        parts = plan.split("WRITE_FILE:")[1].split("|", 1)
        path = parts[0].strip()
        content = parts[1].strip() if len(parts) > 1 else ""
        result = write_file.invoke({"file_path": path, "content": content})
        if path not in current_files: current_files.append(path)
    else:
        result = "Invalid file operation format."
    
    return {"messages": [AIMessage(content=result)], "next": "finish", "files": current_files}

# Router logic
def route_after_orchestrator_logic(state: AgentState):
    next_step = state.get("next")
    if next_step == "orchestrator": return "orchestrator"
    if next_step == "finalizer": return "finalizer"
    if next_step == "reviewer": return "reviewer"
    if next_step == "chat_response": return END
    return END

def route_decision(state: AgentState):
    next_step = state.get("next")
    if next_step == "orchestrator": return "orchestrator"
    if next_step == "finalizer": return "finalizer"
    return END

# Build Graph
builder = StateGraph(AgentState)
builder.add_node("planner", planner_node)
builder.add_node("orchestrator", orchestrator_node)
builder.add_node("finalizer", finalizer_node)
builder.add_node("reviewer", reviewer_node)

builder.add_edge(START, "planner")
builder.add_conditional_edges("planner", route_decision, {
    "orchestrator": "orchestrator",
    "finalizer": "finalizer",
    END: END
})
builder.add_conditional_edges("orchestrator", route_after_orchestrator_logic, {
    "orchestrator": "orchestrator",
    "finalizer": "finalizer",
    "reviewer": "reviewer",
    END: END
})
builder.add_edge("finalizer", "reviewer")
builder.add_edge("reviewer", END)

graph = builder.compile()

def main():
    if not check_ollama(): return
    safe_print(f"🚀 Main Agent Started (Integrated Flow) - Model: {CURRENT_MODEL}")
    
    # Load database of inputs
    db_path = "database.json"
    db_inputs = []
    if os.path.exists(db_path):
        with open(db_path, "r") as f:
            db_inputs = json.load(f)

    if db_inputs:
        safe_print("\n📁 Suggested Research Topics (1-10):")
        for i, item in enumerate(db_inputs, 1):
            safe_print(f"  {i}. {item}")
        safe_print("  (Or enter your own custom task)")
    
    try:
        user_input = input("\n🧠 Enter task (or #): ")
        if user_input.lower() in ["quit", "exit"]: return
    except EOFError: return
    
    # Check if input is a number from the database
    if user_input.isdigit():
        idx = int(user_input) - 1
        if 0 <= idx < len(db_inputs):
            user_input = db_inputs[idx]
            safe_print(f"🎯 Selected from Database: {user_input}")
    
    safe_print("\n📊 LangSmith Trace Started: Main Agent Execution")
    
    # Detect Integrated Report Command
    is_report_cmd = any(word in user_input.lower() for word in ["generate report", "integrated report", "milestone report"])
    
    saved_path = "reports/final_report.md"
    initial_state = {
        "messages": [HumanMessage(content=user_input)], 
        "current_step": 0, 
        "steps": [],
        "todos": [],
        "files": [],
        "sub_agent_results": {},
        "run_id": str(uuid.uuid4())
    }
    final_result = ""
    try:
        # Precision: Set run_name to match screenshot
        current_state = initial_state
        for event in graph.stream(current_state, config={"recursion_limit": 15, "run_name": "LangGraph"}):
            for node_name, values in event.items():
                # Update local state tracker to avoid NameErrors
                current_state.update(values)
                
                if "messages" in values:
                    output = values["messages"][-1].content
                    if node_name == "finalizer":
                        safe_print(f"\n✨ FINAL INTEGRATED OUTPUT:")
                        safe_print(output)
                    elif node_name == "reviewer":
                        safe_print(f"\n⚖️ FINAL EVALUATION (Milestone 4):")
                        safe_print(output)
                    elif node_name in ["planner", "orchestrator"]:
                        safe_print(f"\n✅ Output from {node_name}:")
                        safe_print(output[:200] + "...")
                    final_result = output
    except Exception as e:
        safe_print(f"\n⚠️ Error during task execution: {e}")
        final_result = "Execution failed due to an error."
    
    if final_result:
        safe_print("\n✨ Process Completed.")
        safe_print("📁 Final report saved to: final_report.md")
        safe_print("✅ LangSmith Trace Completed: Main Agent Execution")

if __name__ == "__main__":
    main()
