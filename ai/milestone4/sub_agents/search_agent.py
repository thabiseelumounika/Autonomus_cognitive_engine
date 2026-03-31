from langgraph.graph import StateGraph, START, END
from typing import TypedDict, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from ddgs import DDGS
import os
from dotenv import load_dotenv
import os
from dotenv import load_dotenv

load_dotenv()

class AgentState(TypedDict):
    messages: List[BaseMessage]

from utils import safe_print, check_internet, get_llm

def search_node(state: AgentState):
    messages = state['messages']
    task = messages[-1].content
    safe_print("🔎 Search Agent Working (DuckDuckGo)...")
    
    # 1. Refine the query if it's too long or complex
    # Use dynamic LLM
    llm = get_llm(temperature=0)
    
    refine_template = """Analyze the context and extract 3-5 keywords for a web search.
    STAY FOCUSED on the user's primary subject.
    Output ONLY keywords separated by spaces.
    
    Context: {text}
    
    Keywords:"""
    
    try:
        prompt = ChatPromptTemplate.from_template(refine_template)
        chain = prompt | llm | StrOutputParser()
        refined_query = chain.invoke({"text": task}).strip()
        # CLEANING: Remove newlines and extra spaces
        refined_query = " ".join(refined_query.split())
        # TRUNCATION: Max 200 characters for safety
        refined_query = refined_query[:200]
        safe_print(f"🔎 Refined Query: {refined_query}")
    except Exception as e:
        safe_print(f"⚠️ Query refinement failed, using raw task: {e}")
        # FALLBACK: Clean and truncate original task
        clean_task = " ".join(task.split())
        refined_query = clean_task[:100]
    
    result_text = ""
    # 2. Check internet before reaching out to DuckDuckGo
    if not check_internet():
        result_text = "❌ Search failed: No internet connection detected. Please check your network and try again."
        return {"messages": [AIMessage(content=result_text)]}
    
    def perform_search(query):
        try:
            with DDGS() as ddgs:
                return list(ddgs.text(query, max_results=3))
        except Exception as e:
            safe_print(f"⚠️ Search attempt failed for '{query}': {e}")
            return []

    # Try original refined query
    results = perform_search(refined_query)
    
    # Fallback: if no results, try even simpler keywords (first 2 words of refined query)
    if not results and " " in refined_query:
        safe_print("🔄 No results found. Retrying with a simpler query...")
        fallback_query = " ".join(refined_query.split()[:3])
        safe_print(f"🔎 Fallback Query: {fallback_query}")
        results = perform_search(fallback_query)

    if not results:
        safe_print("💡 No web results. Switching to Knowledge Fallback (Ollama)...")
        knowledge_template = """You are an AI with broad internal knowledge. 
        Web search failed to find results for: {query}
        
        Provide a helpful and concise response based on your internal training data.
        
        Response:"""
        try:
            prompt = ChatPromptTemplate.from_template(knowledge_template)
            chain = prompt | llm | StrOutputParser()
            result_text = "⚠️ (Internal Knowledge Fallback)\n\n" + chain.invoke({"query": task})
        except Exception as e:
            result_text = f"Search and Knowledge Fallback failed: {str(e)}"
    else:
        # Format results without links
        formatted_results = []
        for r in results:
            formatted_results.append(f"Title: {r.get('title')}\nContent: {r.get('body')}\n")
        result_text = "\n".join(formatted_results)
    
    return {"messages": [AIMessage(content=result_text)]}

# Build the graph
builder = StateGraph(AgentState)
builder.add_node("search", search_node)
builder.add_edge(START, "search")
builder.add_edge("search", END)

search_agent = builder.compile()
