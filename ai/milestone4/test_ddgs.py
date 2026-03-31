try:
    from langchain_community.tools import DuckDuckGoSearchRun
    search = DuckDuckGoSearchRun()
    print("Import successful!")
    print(search.invoke("python"))
except ImportError as e:
    print(f"Import failed: {e}")
except Exception as e:
    print(f"Usage failed: {e}")
