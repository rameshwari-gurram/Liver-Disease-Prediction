# check_files.py
import os

print("Current directory:", os.getcwd())
print("\nChecking for files...")

# Check if index.html exists in different locations
paths_to_check = [
    "frontend/index.html",
    "frontend/frontend/index.html", 
    "index.html",
    "templates/index.html",
    "frontend/templates/index.html"
]

for path in paths_to_check:
    exists = os.path.exists(path)
    print(f"{path}: {exists}")

# List contents of frontend folder
if os.path.exists("frontend"):
    print("\nContents of 'frontend' folder:")
    for item in os.listdir("frontend"):
        print(f"  - {item}")
else:
    print("\n'frontend' folder not found!")