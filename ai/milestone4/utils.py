import sys
import socket

def check_internet(host="8.8.8.8", port=53, timeout=3):
    """
    Checks if internet is available by trying to connect to a DNS server.
    """
    try:
        socket.setdefaulttimeout(timeout)
        # Use with statement to ensure socket is closed
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.connect((host, port))
        return True
    except Exception:
        return False

def safe_print(text, end="\n", flush=True):
    """Prints text safely, handling UnicodeEncodeError on Windows terminals."""
    try:
        print(text, end=end, flush=flush)
    except UnicodeEncodeError:
        # Fallback: remove non-ascii characters or replace them
        encoded = text.encode('ascii', 'replace').decode('ascii')
        print(encoded, end=end, flush=flush)

def get_llm(temperature=0):
    """Factory to get the preferred LLM based on environment variables."""
    import os
    provider = os.getenv("PRIMARY_LLM_PROVIDER", "ollama").lower()
    
    if provider == "groq" and os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq
        # Use simple model if not specified
        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        return ChatGroq(model=model, temperature=temperature)
    else:
        # Default to Ollama
        from langchain_ollama import ChatOllama
        model = os.getenv("OLLAMA_MODEL", "phi3")
        return ChatOllama(model=model, temperature=temperature)
