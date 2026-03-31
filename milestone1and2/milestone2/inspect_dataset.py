
import os
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()
client = Client()

dataset_name = "ds-granular-oleo-34"
examples = list(client.list_examples(dataset_name=dataset_name))

if examples:
    ex = examples[0]
    print(f"Keys: {list(ex.inputs.keys())}")
    for k, v in ex.inputs.items():
        v_str = str(v)
        print(f"Key: {k}, Value start: {v_str[:100]}")
else:
    print("No examples")
