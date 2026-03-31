try:
    import duckduckgo_search
    print(f"duckduckgo_search found. Version: {getattr(duckduckgo_search, '__version__', 'unknown')}")
except ImportError:
    print("duckduckgo_search NOT found")

try:
    import ddgs
    print(f"ddgs found. Version: {getattr(ddgs, '__version__', 'unknown')}")
except ImportError:
    print("ddgs NOT found")
