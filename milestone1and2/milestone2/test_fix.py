
from graph.graph import app
from agent.state import create_initial_state

def test_fix():
    print("🚀 Running Test Fix...")
    
    # DEBUG: Check where agent_runnable is loaded from
    from agent.react_loop import agent_runnable
    print(f"DEBUG: agent_runnable loaded from: {agent_runnable.__code__.co_filename}")

    task = "Summarize the impact of AI in healthcare"
    state = create_initial_state(task=task)
    
    # Redirect stdout to file to ensure we capture everything
    import sys
    original_stdout = sys.stdout
    with open("test_output_full.txt", "w", encoding="utf-8") as f:
        sys.stdout = f
        try:
            print(f"DEBUG: agent_runnable loaded from: {agent_runnable.__code__.co_filename}")
            result = app.invoke(state)
            print("\n✅ Execution Successful!")
            print("Final Output:", result.get("final_output", "No output"))
            
            # Check if messages contain tool calls
            messages = result.get("messages", [])
            print(f"Total messages: {len(messages)}")
            for msg in messages:
                print(f"Message type: {type(msg)}")
                if hasattr(msg, "tool_calls"):
                    print(f"Tool calls: {msg.tool_calls}")

        except Exception as e:
            print(f"❌ Execution Failed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            sys.stdout = original_stdout

    # Print summary to console
    print("Execution finished. Output written to test_output_full.txt")


if __name__ == "__main__":
    test_fix()
