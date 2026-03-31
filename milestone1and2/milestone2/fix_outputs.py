
import os
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()
client = Client()

dataset_name = "ds-granular-oleo-34"
examples = list(client.list_examples(dataset_name=dataset_name))
print(f"Updating outputs for {len(examples)} examples...")

for ex in examples:
    # Use 'steps' as 'output'
    if "steps" in ex.outputs and "output" not in ex.outputs:
        new_outputs = ex.outputs.copy()
        new_outputs["output"] = "\n".join([f"{i+1}. {s}" for i, s in enumerate(ex.outputs["steps"])])
        client.update_example(ex.id, outputs=new_outputs)
        print(f"Updated outputs for {ex.id}")

print("Done!")
