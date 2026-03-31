import sys

def safe_print(text, end="\n", flush=True):
    """Prints text safely, handling UnicodeEncodeError on Windows terminals."""
    try:
        print(text, end=end, flush=flush)
    except UnicodeEncodeError:
        # Fallback: remove non-ascii characters or replace them
        encoded = text.encode('ascii', 'replace').decode('ascii')
        print(encoded, end=end, flush=flush)
