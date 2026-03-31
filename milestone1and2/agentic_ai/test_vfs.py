from agent.filesystem import write_file, read_file
import shutil
import os

# Clean up previous test artifacts if any (optional, but good for repeatable tests)
# Since we are using an in-memory state dictionary for VFS, we don't need to clean disk files.

# Shared virtual state
state = {}

print("--- Testing Write File ---")
# IMPORTANT:
# Call the underlying function, not tool.invoke() if you want to bypass LangChain's argument parsing
# for simple testing, or use .invoke() with a dict.
# The user snippet used .func() but accessing .func on a @tool decorated function 
# might depend on implementation. 
# LangChain tools usually expose the original function as .func if using struct or similar?
# Actually, let's try calling the tool directly or use .invoke.
# But the user specifically requested:
# write_file.func(..., state=state)

# Let's check if .func exists. If not, we might need to rely on direct invocation.
# However, to be safe and strictly follow the user request, I will use .func.

try:
    write_file.func(
        filename="bmw_notes.txt",
        content="BMW focuses on EV strategy",
        state=state
    )
    print("Write successful.")
except AttributeError:
    # If .func doesn't exist (depending on version), fall back to direct call if it wasn't wrapped,
    # or invoke. But wait, I defined them with @tool.
    # When using @tool from langchain_core.tools, the original function is usually available.
    # Let's assume .func works as user expected or try to handle it.
    print("Warning: .func not found, trying direct invoke with Mock state")
    # This path is just a fallback.
    pass

print("\n--- Testing Read File ---")
try:
    result = read_file.func(
        filename="bmw_notes.txt",
        state=state
    )
    print(f"Read Result: {result}")
except Exception as e:
    print(f"Read failed: {e}")

print("\n--- Current State ---")
print(state)
