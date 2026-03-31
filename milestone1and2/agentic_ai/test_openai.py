# test_openai.py
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from .env file
load_dotenv()

# Get API key from environment
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OpenAI API key not found. Make sure it is set in the .env file.")

# Initialize OpenAI client
client = OpenAI(api_key=api_key)

# Test a simple chat completion
try:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello! Can you give me a short greeting?"}
        ]
    )

    # Print the model's response
    print("Response from OpenAI:")
    print(response.choices[0].message.content)

except Exception as e:
    print("Error calling OpenAI API:")
    print(e)



