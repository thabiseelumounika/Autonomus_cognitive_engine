from langgraph.graph import StateGraph, START, END
from typing import TypedDict, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from duckduckgo_search import DDGS

class AgentState(TypedDict):
    messages: List[BaseMessage]

from utils import safe_print

def search_node(state: AgentState):
    messages = state['messages']
    task = messages[-1].content
    safe_print("🔎 Search Agent Working (DuckDuckGo)...")
    
    result_text = ""
    try:
        with DDGS() as ddgs:
            # Fetch up to 5 results
            results = list(ddgs.text(task, max_results=5))
            if not results:
                result_text = "No results found."
            else:
                # Format results
                formatted_results = []
                for r in results:
                    formatted_results.append(f"Title: {r.get('title')}\nLink: {r.get('href')}\nSnippet: {r.get('body')}\n")
                result_text = "\n".join(formatted_results)

    except ImportError:
        result_text = "Search failed: duckduckgo-search package not found. Please install it with `pip install duckduckgo-search`."
    except Exception as e:
        result_text = f"Search failed: {str(e)}"
    
    return {"messages": [AIMessage(content=result_text)]}

# Build the graph
builder = StateGraph(AgentState)
builder.add_node("search", search_node)
builder.add_edge(START, "search")
builder.add_edge("search", END)

search_agent = builder.compile()
