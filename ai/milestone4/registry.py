from sub_agents.summarization_agent import summarization_agent
from sub_agents.search_agent import search_agent
from sub_agents.todo_agent import todo_agent

AGENT_REGISTRY = {
    "summarization": summarization_agent,
    "search": search_agent,
    "todo": todo_agent
}
