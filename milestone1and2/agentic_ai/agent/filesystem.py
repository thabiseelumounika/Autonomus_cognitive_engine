from typing import Annotated, Optional
from langchain_core.tools import tool, StructuredTool
from langgraph.prebuilt import InjectedState
@tool
def ls(path: str = ".", state: Annotated[dict, InjectedState] = None) -> str:
    """List files in the virtual file system."""
    if state is None:
        return "Error: No state provided"
    
    files = state.get("files", {})
    return str(list(files.keys()))

@tool
def read_file(filename: str, state: Annotated[dict, InjectedState] = None) -> str:
    """Read the contents of a file from the virtual file system."""
    if state is None:
        return "Error: No state provided"
        
    files = state.get("files", {})
    if filename not in files:
        return f"Error: {filename} not found."
    return files[filename]

@tool
def write_file(filename: str, content: str, state: Annotated[dict, InjectedState] = None) -> str:
    """Write content to a file in the virtual file system."""
    if state is None:
        return "Error: No state provided"
        
    if "files" not in state:
        state["files"] = {}
        
    state["files"][filename] = content
    return f"Successfully wrote to {filename}"

@tool
def edit_file(filename: str, old_text: str, new_text: str, state: Annotated[dict, InjectedState] = None) -> str:
    """Edit a file in the virtual file system."""
    if state is None:
        return "Error: No state provided"
        
    files = state.get("files", {})
    if filename not in files:
        return f"Error: {filename} not found."
    
    content = files[filename]
    if old_text not in content:
        return f"Error: '{old_text}' not found in {filename}"
        
    new_content = content.replace(old_text, new_text)
    files[filename] = new_content
    return f"Successfully edited {filename}"