"""Affiche les résultats CSV sous forme de tableaux Markdown."""
import csv
import glob

for path in sorted(glob.glob("results_*.csv")):
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))

    if not rows:
        continue

    print(f"\n### {path}\n")
    print("| " + " | ".join(rows[0]) + " |")
    print("|" + "---|" * len(rows[0]))

    for row in rows[1:]:
        print("| " + " | ".join(row) + " |")
