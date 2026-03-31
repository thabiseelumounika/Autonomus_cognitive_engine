
import os
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()
client = Client()

dataset_name = "ds-granular-oleo-34"
examples = list(client.list_examples(dataset_name=dataset_name))

print(f"Normalizing 'messages' for {len(examples)} examples...")

for ex in examples:
    # 1. Get the best possible text content
    content = ex.inputs.get("task") or ex.inputs.get("input")
    
    # 2. Force 'messages' into the standard Chat format: [{role: "user", content: "..."}]
    new_inputs = ex.inputs.copy()
    new_inputs["messages"] = [{"role": "user", "content": content}]
    
    # 3. Update the example
    client.update_example(ex.id, inputs=new_inputs)
    print(f"Normalized {ex.id}")

print("Done! The Playground Chat mode should now work perfectly.")
