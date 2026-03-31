try:
    import duckduckgo_search
    print(f"duckduckgo_search dir: {dir(duckduckgo_search)}")
except ImportError:
    print("duckduckgo_search not found")

try:
    import langchain_community
    print(f"langchain_community version: {langchain_community.__version__}")
except ImportError:
    print("langchain_community not found")
