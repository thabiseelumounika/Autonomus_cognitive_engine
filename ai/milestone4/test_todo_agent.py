from sub_agents.todo_agent import todo_agent
from langchain_core.messages import HumanMessage
from utils import safe_print

def test_todo():
    print("Testing TODO Agent...")
    initial_state = {"messages": [HumanMessage(content="Create a todo list for learning Python and summarize it")]}
    result = todo_agent.invoke(initial_state)
    print("\n--- Result ---")
    print(result["messages"][-1].content)

if __name__ == "__main__":
    test_todo()
