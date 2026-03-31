
import time
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

def check_speed():
    print("Initializing ChatOllama with phi3...")
    llm = ChatOllama(model="phi3", temperature=0)
    
    print("Sending request: 'Explain git in 20 words'")
    start_time = time.time()
    
    token_count = 0
    first_token_time = None
    
    try:
        for chunk in llm.stream([HumanMessage(content="Explain git in 20 words")]):
            if first_token_time is None:
                first_token_time = time.time()
                print(f"\nFirst token received in {first_token_time - start_time:.2f}s")
            
            content = chunk.content
            token_count += 1
            print(content, end="", flush=True)
            
        end_time = time.time()
        total_time = end_time - start_time
        generation_time = end_time - first_token_time if first_token_time else 0
        
        print("\n\n--- Stats ---")
        print(f"Total time: {total_time:.2f}s")
        print(f"Time to first token: {first_token_time - start_time:.2f}s" if first_token_time else "N/A")
        print(f"Total tokens (chunks): {token_count}")
        if token_count > 0 and generation_time > 0:
            print(f"Speed: {token_count / generation_time:.2f} tokens/sec")
            
    except Exception as e:
        print(f"\nError: {e}")

if __name__ == "__main__":
    check_speed()
