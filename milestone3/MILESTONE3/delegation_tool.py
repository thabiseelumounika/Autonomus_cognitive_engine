from utils import safe_print
from registry import AGENT_REGISTRY
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()

@tool
def delegate_task(task: str) -> str:
    """
    Delegates a specific task to a specialized sub-agent (summarization or search).
    Use this tool when the user asks to summarize text or search for information.
    """
    # print(f"Using Intelligent Delegation (Ollama) for task: {task}")
    
    # Simple classification prompt
    template = """You are a smart delegation assistant.
    Analyze the following user task and decide which agent should handle it.
    
    Available Agents:
    - summarization: Use for summarizing text, articles, or documents.
    - search: Use for finding current information, news, weather, or facts from the web.
    
    Task: {task}
    
    Return ONLY the name of the agent (summarization or search). If it's unclear, default to search.
    """
    
    try:
        # User requested Ollama usage
        model = ChatOllama(model="llama3", temperature=0)
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | model | StrOutputParser()
        
        selected_agent_name = chain.invoke({"task": task}).strip().lower()
        
        # safe_print(f"Router decided: {selected_agent_name}")
        
        if selected_agent_name in AGENT_REGISTRY:
            agent = AGENT_REGISTRY[selected_agent_name]
            # Invoke the LangGraph agent
            result = agent.invoke({"messages": [HumanMessage(content=task)]})
            # Extract the last message content
            return result["messages"][-1].content
        else:
            # Default fallback
            agent = AGENT_REGISTRY["search"]
            result = agent.invoke({"messages": [HumanMessage(content=task)]})
            return result["messages"][-1].content
            
    except Exception as e:
        print(f"Router failed: {e}. Falling back to default search.")
        try:
            agent = AGENT_REGISTRY["search"]
            result = agent.invoke({"messages": [HumanMessage(content=task)]})
            return result["messages"][-1].content
        except Exception as e2:
             return f"Delegation failed completely: {e2}"
