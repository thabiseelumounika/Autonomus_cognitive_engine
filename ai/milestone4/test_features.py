import sys
import os

# Add the current directory to sys.path to allow imports
sys.path.append(os.path.abspath("MILESTONE3"))

from main_agent import graph
from langchain_core.messages import HumanMessage

def test_chat():
    print("--- Testing Chat ---")
    state = {"messages": [HumanMessage(content="Hello!")]}
    for event in graph.stream(state):
        pass
    print("Chat test passing if no error above.\n")

def test_delegation():
    print("--- Testing Delegation (Summarize) ---")
    state = {"messages": [HumanMessage(content="Summarize the benefits of drinking water.")]}
    for event in graph.stream(state):
        pass
    print("Delegation test passing if '📝 Summarization Agent Working...' was seen.\n")

def test_write_file():
    print("--- Testing Write File ---")
    test_file = "test_output.txt"
    content = "Hello from AI Agent!"
    state = {"messages": [HumanMessage(content=f"Write content to a file: {test_file} | {content}")]}
    for event in graph.stream(state):
        pass
    if os.path.exists(test_file):
        with open(test_file, 'r') as f:
            read_content = f.read()
            if read_content == content:
                print(f"✅ Write File Success: {test_file} contains correct content.")
            else:
                print(f"❌ Write File Fail: {test_file} contains '{read_content}', expected '{content}'.")
        os.remove(test_file)
    else:
        print(f"❌ Write File Fail: {test_file} was not created.")
    print("\n")

def test_read_file():
    print("--- Testing Read File ---")
    test_file = "test_read.txt"
    content = "This is a test file for reading."
    with open(test_file, 'w') as f:
        f.write(content)
    
    state = {"messages": [HumanMessage(content=f"Read the file: {test_file}")]}
    for event in graph.stream(state):
        pass
    
    os.remove(test_file)
    print("Read File test passing if result above shows content.\n")

if __name__ == "__main__":
    test_chat()
    test_delegation()
    test_write_file()
    test_read_file()
