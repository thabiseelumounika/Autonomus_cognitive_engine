
import os
import json
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()
client = Client()

dataset_name = "ds-granular-oleo-34"
examples = list(client.list_examples(dataset_name=dataset_name))

if examples:
    ex = examples[0]
    print("--- RAW INPUTS ---")
    print(json.dumps(ex.inputs, indent=2))
    print("--- EXTRACTED TASK ---")
    print(ex.inputs.get("task"))
else:
    print("No examples")
