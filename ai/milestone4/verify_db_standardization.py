import json
import os

def verify_db():
    db_path = "database.json"
    if not os.path.exists(db_path):
        print(f"Error: {db_path} not found")
        return

    with open(db_path, "r") as f:
        data = json.load(f)

    required_keywords = ["search", "todo", "summariz"]
    all_ok = True
    for i, entry in enumerate(data, 1):
        missing = [kw for kw in required_keywords if kw not in entry.lower()]
        if missing:
            print(f"Entry {i} is missing keywords: {missing}")
            print(f"  Content: {entry}")
            all_ok = False
    
    if all_ok:
        print("All entries in database.json are standardized correctly.")

if __name__ == "__main__":
    verify_db()
