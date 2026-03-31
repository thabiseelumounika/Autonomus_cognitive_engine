
import os
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()
client = Client()

dataset_name = "ds-granular-oleo-34"

# Re-use the extraction logic
def extract_user_input(example):
    content = ""
    # example is a dict of inputs
    if "messages" in example:
        msg_data = example["messages"]
        while isinstance(msg_data, list) and len(msg_data) > 0:
            msg_data = msg_data[0]
        if isinstance(msg_data, dict):
            content = msg_data.get("kwargs", {}).get("content", "") or msg_data.get("content", "")

    if not content and "task" in example:
        content = example["task"]

    if not content and isinstance(example, str):
        content = example

    return content or "No task provided"

examples = list(client.list_examples(dataset_name=dataset_name))
print(f"Updating {len(examples)} examples in '{dataset_name}'...")

for ex in examples:
    user_input = extract_user_input(ex.inputs)
    if "task" not in ex.inputs or ex.inputs["task"] != user_input:
        new_inputs = ex.inputs.copy()
        new_inputs["task"] = user_input
        client.update_example(ex.id, inputs=new_inputs)
        print(f"Updated example {ex.id} with task: {user_input[:50]}...")

print("Done!")
