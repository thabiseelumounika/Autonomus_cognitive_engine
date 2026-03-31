import os
import uuid
from langsmith import Client, evaluate
from langchain_core.messages import HumanMessage
from main_agent import graph, get_llm
from dotenv import load_dotenv

load_dotenv()

# Target Dataset
DATASET_NAME = "milestone4-dataset"

# 1. Define the Agent Wrapper
def run_agent(inputs: dict) -> dict:
    """Invokes the research agent graph for a given input."""
    user_input = inputs["input"]
    
    initial_state = {
        "messages": [HumanMessage(content=user_input)],
        "current_step": 0,
        "steps": [],
        "todos": [],
        "files": [],
        "sub_agent_results": {},
        "run_id": str(uuid.uuid4())
    }
    
    # Run the graph until the end
    result = graph.invoke(initial_state, config={"recursion_limit": 15, "run_name": "LangGraph_Eval"})
    
    # Extract the final report from the latest message
    final_output = result["messages"][-1].content
    
    return {"output": final_output}

# 2. Define the 'Correctness' Evaluator
def check_correctness(run, example) -> dict:
    """LLM-based evaluator to score the report's correctness (0-10)."""
    prediction = run.outputs.get("output", "")
    input_text = example.inputs.get("input", "")
    
    llm = get_llm(temperature=0)
    
    eval_prompt = f"""You are a strict evaluator.
    User Request: {input_text}
    Agent Output: {prediction}
    
    Evaluate the agent output for "Correctness" based on the request. 
    Score it from 0 (completely wrong) to 10 (perfect).
    
    Provide your response in the following format:
    Score: [X]/10
    Reasoning: [Brief explanation]
    """
    
    response = llm.invoke(eval_prompt).content
    
    # Parse score
    import re
    score_match = re.search(r"Score:\s*(\d+)/10", response)
    score = int(score_match.group(1)) if score_match else 5
    
    return {
        "key": "correctness",
        "score": score,
        "comment": response
    }

def main():
    print(f"🚀 Starting Experiment on dataset: {DATASET_NAME}")
    
    # Run Evaluation
    results = evaluate(
        run_agent,
        data=DATASET_NAME,
        evaluators=[check_correctness],
        experiment_prefix="milestone4-exp",
        max_concurrency=1,
    )
    
    print("\n✅ Experiment Complete.")
    print(f"View results in LangSmith under dataset: {DATASET_NAME}")

if __name__ == "__main__":
    main()
