from main_agent import planner_node, AgentState
from langchain_core.messages import HumanMessage
import os

def test_planner():
    test_cases = [
        {"input": "ml", "expected_agents": ["todo"]},
        {"input": "explain machine learning", "expected_agents": ["summarization"]},
        {"input": "search for latest news on SpaceX", "expected_agents": ["search"]},
        {"input": "list steps to bake a cake", "expected_agents": ["todo"]},
    ]
    
    print(f"Testing Planner with Model: {os.getenv('OLLAMA_MODEL', 'phi3')}")
    
    for case in test_cases:
        state: AgentState = {
            "messages": [HumanMessage(content=case["input"])],
            "next": "",
            "steps": [],
            "current_step": 0,
            "decision": "",
            "file_path": "",
            "file_content": ""
        }
        
        print(f"\n--- Input: {case['input']} ---")
        result = planner_node(state)
        print(f"Decision: {result.get('decision')}")
        print(f"Steps: {result.get('steps')}")
        
        actual_steps = result.get("steps", [])
        expected = case["expected_agents"]
        
        # Check if expected agents are in the steps and if there are extra ones
        match = all(agent in actual_steps for agent in expected)
        has_extra = len(actual_steps) > len(expected)
        
        if match and not has_extra:
            print("Status: ✅ PASS")
        elif match and has_extra:
            print(f"Status: ⚠️ OVER-DELEGATED (Expected: {expected}, Got: {actual_steps})")
        else:
            print(f"Status: ❌ FAIL (Expected: {expected}, Got: {actual_steps})")

if __name__ == "__main__":
    test_planner()
