"""
Run this script to save the orders dataset.
Usage: python save_data.py
It will create orders.csv in the same directory.
"""
import csv
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
output_path = os.path.join(script_dir, "orders.csv")

print("Paste your tab-separated data below.")
print("When done, press Enter on an empty line, then type 'DONE' and press Enter.")
print("-" * 50)

lines = []
while True:
    try:
        line = input()
        if line.strip() == "DONE":
            break
        lines.append(line)
    except EOFError:
        break

if not lines:
    print("No data received!")
    exit(1)

# Parse tab-separated data and save as CSV
with open(output_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    for line in lines:
        row = line.split("\t")
        # Clean up trailing empty columns
        while row and row[-1].strip() == "":
            row.pop()
        if row:
            writer.writerow(row)

print(f"\nSaved {len(lines)} rows to: {output_path}")
