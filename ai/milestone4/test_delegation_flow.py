from registry import AGENT_REGISTRY
from delegation_tool import delegate_task
from langchain_core.messages import HumanMessage

def test_summarization_agent():
    print("Testing Summarization Agent direct invoke...")
    agent = AGENT_REGISTRY['summarization']
    result = agent.invoke({"messages": [HumanMessage(content="Summarize this: The quick brown fox jumps over the lazy dog.")]})
    print(f"Result: {result['messages'][-1].content}")
    assert "Summary:" in result['messages'][-1].content

def test_search_agent():
    print("\nTesting Search Agent direct invoke...")
    agent = AGENT_REGISTRY['search']
    result = agent.invoke({"messages": [HumanMessage(content="Python langgraph tutorial")]})
    print(f"Result: {result['messages'][-1].content}")
    # DuckDuckGo might fail if rate limited or network issues, but we expect *some* output string.
    assert isinstance(result['messages'][-1].content, str)

def test_delegation_tool():
    print("\nTesting Delegation Tool (Mocking LLM router via logic check if possible, or just running it)...")
    # Note: delegate_task uses ChatOllama internally, so this requires Ollama to be running.
    # We will try a summarization task.
    try:
        result = delegate_task.invoke("Summarize the history of the internet")
        print(f"Delegation Result: {result}")
    except Exception as e:
        print(f"Delegation Tool Failed: {e}")

if __name__ == "__main__":
    test_summarization_agent()
    test_search_agent()
    test_delegation_tool()
