import os
from langsmith import Client
from dotenv import load_dotenv

load_dotenv()

def main():
    client = Client()
    
    dataset_name = "milestone4-dataset"
    
    # Check if dataset exists
    datasets = list(client.list_datasets(dataset_name=dataset_name))
    if datasets:
        print(f"Dataset '{dataset_name}' already exists. Skipping creation.")
        dataset = datasets[0]
    else:
        print(f"Creating dataset: {dataset_name}")
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="Dataset for Milestone 4 Research Agent evaluations.",
        )

    # Define examples based on user screenshots
    examples = [
        {
            "input": {"input": "Write a structured industry report on AI healthcare."},
            "output": {"reference": "markdown_with_headings"}
        },
        {
            "input": {"input": "Predict how artificial intelligence may change education in the next 10 years."},
            "output": {"reference": "markdown_with_headings"}
        },
        {
            "input": {"input": "Create a step-by-step strategy for a company to adopt artificial intelligence in its operations."},
            "output": {"reference": "markdown_with_headings"}
        },
        {
            "input": {"input": "Analyze the impact of generative AI on software development productivity."},
            "output": {"reference": "markdown_with_headings"}
        },
        {
            "input": {"input": "Summarize the current state of autonomous vehicle regulations in the US."},
            "output": {"reference": "markdown_with_headings"}
        }
    ]

    print(f"Adding {len(examples)} examples to '{dataset_name}'...")
    for ex in examples:
        client.create_example(
            inputs=ex["input"],
            outputs=ex["output"],
            dataset_id=dataset.id,
        )
    
    print("✅ Dataset creation complete.")

if __name__ == "__main__":
    main()
