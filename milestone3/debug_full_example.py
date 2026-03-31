
import os
import json
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()
client = Client()

dataset_name = "ds-granular-oleo-34"
examples = list(client.list_examples(dataset_name=dataset_name))

if examples:
    print("--- FULL EXAMPLE DETAILS ---")
    ex = examples[0]
    print("ID:", ex.id)
    print("Inputs:", json.dumps(ex.inputs, indent=2))
    print("Outputs:", json.dumps(ex.outputs, indent=2))
else:
    print("No examples")
