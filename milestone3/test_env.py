from dotenv import load_dotenv
import os

load_dotenv()  # load .env

api_key = os.getenv("LANGSMITH_API_KEY")
project = os.getenv("LANGSMITH_PROJECT")  # make sure this matches your .env
tracing = os.getenv("LANGSMITH_TRACING_V2")

print("LangSmith API Key:", "SET" if api_key else "NOT SET")
print("Project Name:", project)
print("Tracing Enabled:", tracing)



