
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import time
import sys

# Mock safe_print
def safe_print(text, end="\n", flush=True):
    print(text, end=end, flush=flush)

# Mock Chain
class MockChain:
    def __init__(self, responses, delay=0.1):
        self.responses = responses
        self.delay = delay

    def stream(self, input):
        for chunk in self.responses:
            time.sleep(self.delay)
            yield chunk

# Router Node Logic (Adapted)
def router_node_logic(chain):
    full_response = ""
    is_delegating = False
    first_chunk = True
    
    safe_print("") 

    for chunk in chain.stream({"input": "test"}):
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

# Test Case 1: Delegate
print("--- Test 1: Delegate ---")
chain1 = MockChain(["D", "E", "L", "E", "G", "A", "T", "E"])
router_node_logic(chain1)

# Test Case 2: Chat (starts with D but not delegate)
print("\n--- Test 2: Chat (Defining) ---")
chain2 = MockChain(["D", "e", "f", "i", "n", "i", "n", "g", " ", "..."])
router_node_logic(chain2)

# Test Case 3: Chat (Normal)
print("\n--- Test 3: Chat (Hello) ---")
chain3 = MockChain(["H", "e", "l", "l", "o"])
router_node_logic(chain3)

# Test Case 4: Chat (Similar to user report)
print("\n--- Test 4: Chat (Here's a) ---")
chain4 = MockChain(["H", "e", "r", "e", "'", "s", " ", "a"])
router_node_logic(chain4)
