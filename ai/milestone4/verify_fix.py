from file_tools import write_file, read_file
import os

test_file = "test_output.txt"
test_content = "Hello, world!"

print(f"Testing write_file with {test_file}...")
res = write_file.invoke({"file_path": test_file, "content": test_content})
print(f"Result: {res}")

if os.path.exists(test_file):
    print("✅ File created successfully.")
    content = read_file.invoke(test_file)
    if content == test_content:
        print("✅ Content matches.")
    else:
        print(f"❌ Content mismatch: '{content}'")
    os.remove(test_file)
else:
    print("❌ File was not created.")
