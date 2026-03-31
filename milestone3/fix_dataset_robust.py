
import os
import re
import json
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()
client = Client()

dataset_name = "ds-granular-oleo-34"

def robust_extract(data):
    """
    Carefully extract the core task/content from various formats.
    """
    # 1. If it's a dict, check for content/task
    if isinstance(data, dict):
        if "task" in data: return data["task"]
        if "content" in data: return data["content"]
        if "input" in data: return data["input"]
        if "messages" in data: return robust_extract(data["messages"])
        if "kwargs" in data: return robust_extract(data["kwargs"])
        return str(data)

    # 2. If it's a list, take the first element
    if isinstance(data, list) and len(data) > 0:
        return robust_extract(data[0])

    # 3. If it's a string, it might be a semi-serialized LangChain object
    if isinstance(data, str):
        # Look for content="..." or 'content': '...'
        match = re.search(r"content=['\"](.*?)['\"]", data, re.DOTALL)
        if match:
            return match.group(1)
        
        # Or Topic: ...
        if "Topic:" in data:
            return data.split("Topic:")[-1].strip()
            
        return data.strip()

    return str(data)

examples = list(client.list_examples(dataset_name=dataset_name))
print(f"Fixing {len(examples)} examples...")

for ex in examples:
    # Get the original 'messages' or whatever was there
    val = ex.inputs.get("messages") or ex.inputs.get("task") or ex.inputs.get("input")
    clean_val = robust_extract(val)
    
    # We want both 'task' and 'input' for maximum compatibility
    new_inputs = ex.inputs.copy()
    new_inputs["task"] = clean_val
    new_inputs["input"] = clean_val
    
    # Also ensure 'messages' is in a clean format if possible
    # (Optional, but helps if the playground is set to Chat mode)
    if "messages" not in new_inputs or not isinstance(new_inputs["messages"], list):
        new_inputs["messages"] = [{"role": "user", "content": clean_val}]
    
    client.update_example(ex.id, inputs=new_inputs)
    print(f"Updated {ex.id} -> {clean_val[:50]}...")

print("Dataset updated successfully!")
