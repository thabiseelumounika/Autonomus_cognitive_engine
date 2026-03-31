try:
    from duckduckgo_search import DDGS
    print("Imported DDGS successfully")
    with DDGS() as ddgs:
        results = list(ddgs.text("python", max_results=3))
    print(f"Results: {results}")
except ImportError as e:
    print(f"ImportError: {e}")
except Exception as e:
    print(f"Error: {e}")
