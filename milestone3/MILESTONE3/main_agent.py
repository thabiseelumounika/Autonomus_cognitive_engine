from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import TypedDict, Annotated, List
from langgraph.graph.message import add_messages
from delegation_tool import delegate_task
from dotenv import load_dotenv

load_dotenv()

# Define the state
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

from utils import safe_print
import urllib.request
import json

def check_ollama(model="llama3"):
    """Checks if Ollama is running and the model is available using fast HTTP requests."""
    safe_print(f"Checking Ollama connection (model: {model})...")
    
    # 1. Check if Server is running
    try:
        with urllib.request.urlopen("http://localhost:11434/", timeout=1) as response:
            if response.status != 200:
                safe_print("❌ Error: Ollama server found but returned unexpected status.")
                return False
    except Exception as e:
        safe_print("\n❌ Error: Could not connect to Ollama.")
        safe_print("Please ensure Ollama is running by executing 'ollama serve' in a separate terminal.")
        return False

    # 2. Check if Model is available (without loading it)
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1) as response:
            data = json.loads(response.read().decode())
            models = [m['name'] for m in data.get('models', [])]
            # Handle user provided model name which might include ':latest' or not
            # Ollama tags usually look like 'llama3:latest'
            if not any(model in m for m in models):
                 safe_print(f"⚠️ Warning: Model '{model}' not found in Ollama library.")
                 safe_print(f"Available models: {', '.join(models)}")
                 safe_print(f"Attempting to pull '{model}' (this may take time)...")
                 # We won't block here, letting ChatOllama handle the pull/load
            else:
                 safe_print("✅ Ollama connection successful.")
                 
        return True
    except Exception as e:
         safe_print(f"⚠️ Warning: Could not verify model list: {e}")
         return True # Assume success if server is up, let main logic handle model errors

# Nodes
def router_node(state: AgentState):
    """
    Decides whether to delegate to a sub-agent or handle as general chat.
    This avoids using llm.bind_tools() which is not supported by all Ollama models.
    """
    messages = state["messages"]
    last_message = messages[-1].content
    
    # print(f"🤔 Analyzing task: {last_message}")

    llm = ChatOllama(model="llama3", temperature=0)
    
    # Simple classification prompt
    template = """You are a main agent router.
    Analyze the user input.
    If the user wants to SUMMARIZE text or SEARCH for information, output 'DELEGATE'.
    Otherwise (for greetings, python questions, coding, general chat), output 'CHAT'.
    
    User Input: {input}
    
    Output (DELEGATE or CHAT):"""
    
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm | StrOutputParser()
    
    decision = chain.invoke({"input": last_message}).strip().upper()
def router_node(state: AgentState):
    """
    Decides whether to delegate or answer directly.
    OPTIMIZATION: Streams the output to the console for instant user feedback.
    """
    messages = state["messages"]
    last_message = messages[-1].content
    
    llm = ChatOllama(model="llama3", temperature=0)
    
    # Prompt: Ask model to answer directly UNLESS it's a delegation task
    template = """You are a helpful AI assistant with access to sub-agents.
    
    Analyze the User Input.
    
    1. If the user explicitly asks to SUMMARIZE text or SEARCH the web for information:
       Output EXACTLY and ONLY the word: DELEGATE
       
    2. For ALL other requests (greetings, coding questions, general knowledge, python help, etc.):
       Answer the user's request directly and helpfuly. 
       CRITICAL: KEEP YOUR ANSWER CONCISE (MAX 3 LINES).
       Do NOT output 'DELEGATE'.
    
    User Input: {input}
    """
    
    try:
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | llm | StrOutputParser()
        
        # Streaming Logic
        full_response = ""
        is_delegating = False
        first_chunk = True
        
        # Newline before response
        safe_print("") 

        for chunk in chain.stream({"input": last_message}):
            full_response += chunk
            
            # Check for DELEGATE decision in the first few characters
            if len(full_response) < 10 and "DELEGATE".startswith(full_response.strip()):
                continue
            
            # If we confirmed it's DELEGATE (exact match), flag it and break stream
            if full_response.strip() == "DELEGATE":
                is_delegating = True
                break
            
            # If we are here, it's NOT delegation.
            if first_chunk:
                safe_print(full_response, end="") 
                first_chunk = False
            else:
                safe_print(chunk, end="")
        
        # End of stream
        safe_print("") # Newline
        
        if is_delegating:
            return {"decision": "delegate"}
        else:
            return {"messages": [AIMessage(content=full_response)], "decision": "chat"}
            
    except Exception as e:
        safe_print(f"Error in router: {e}")
        return {"decision": "chat", "messages": [AIMessage(content="I encountered an error processing your request.")]}

def delegate_node(state: AgentState):
    safe_print("🔁 Delegating task...")
    messages = state["messages"]
    task = messages[-1].content
    
    try:
        result = delegate_task.invoke(task)
        # We print the result here for the delegation path
        safe_print("\n✅ Final Output:")
        safe_print(result)
        return {"messages": [AIMessage(content=result)]}
    except Exception as e:
        safe_print(f"Error: {e}")
        return {"messages": [AIMessage(content=f"Error during delegation: {str(e)}")]}

# Conditional Logic
def route_decision(state: AgentState):
   
    
    messages = state["messages"]
    last_msg = messages[-1]
    
    # If the last message is from Assistant (AI), it means the router answered it -> END.
    if isinstance(last_msg, AIMessage):
        return "end"
    
    # If the last message is still Human (user), it means router didn't answer -> DELEGATE.
    # (Because loop adds HumanMessage, router returns nothing for 'messages' key if delegating).
    return "delegate"

# Build Graph
builder = StateGraph(AgentState)

builder.add_node("router_node", router_node)
builder.add_node("delegate_node", delegate_node)

builder.add_edge(START, "router_node")

builder.add_conditional_edges("router_node", route_decision, {
    "end": END,
    "delegate": "delegate_node"
})

builder.add_edge("delegate_node", END)

graph = builder.compile()


def main():
    if not check_ollama():
        return

    safe_print("🚀 Main Agent Started")
    safe_print("Type 'quit' to exit.")
    safe_print("\n💡 Try these tasks:")
    safe_print("   1. Search: 'Search for the latest AI news'")
    safe_print("   2. Summarize: 'Summarize the benefits of exercise'")
    safe_print("   3. Chat: 'Tell me a joke' or 'What is Python?'")

    while True:
        try:
            user_input = input("\n🧠 Enter your task: ")
        except UnicodeEncodeError:
            user_input = input("\nEnter your task: ")

        if user_input.lower() in ["quit", "exit"]:
            break

        safe_print("")
        safe_print("📊 LangSmith Trace Started: Main Agent Execution")

        initial_state = {"messages": [HumanMessage(content=user_input)]}
        
        # We need to detect if we are delegating to print "🔁 Delegating task..."
        # The current manual router logic in the graph decides this.
        # To print it at the right time, we can look at the stream events.

        final_response = ""
        
        try:
            for event in graph.stream(initial_state):
                pass # Logic is handled inside nodes
            
            safe_print("✅ LangSmith Trace Completed: Main Agent Execution")
            # Removed redundant "Final Output" print block here
            
        except Exception as e:
            safe_print(f"Error: {e}")

        except Exception as e:
            safe_print(f"Error: {e}")

if __name__ == "__main__":
    main()
