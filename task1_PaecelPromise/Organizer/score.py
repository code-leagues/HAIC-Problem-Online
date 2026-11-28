"""Organizer-only scorer for Parcel Promise. Do NOT give this file or the answer key to participants.

Usage (run from the folder that contains the two files below):
    python3 score.py

Change the two paths to score a different team's file.
"""
import csv
import math

ANSWER_PATH = "answer_key.csv"      # columns: record_id,late_delivery  (true labels for every test.csv row)
SUBMISSION_PATH = "submission.csv"  # columns: record_id,late_probability


def main():
    with open(ANSWER_PATH, newline="", encoding="utf-8") as f:
        answers = {r["record_id"]: int(r["late_delivery"]) for r in csv.DictReader(f)}

    with open(SUBMISSION_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["record_id", "late_probability"]:
            print("REJECTED: header must be exactly record_id,late_probability")
            return
        rows = list(reader)

    # 1. Check the file. Any problem means the submission is rejected, not repaired.
    errors = []
    probs = {}
    for i, r in enumerate(rows, start=2):  # line 1 is the header
        rid = r["record_id"]
        if rid not in answers:
            errors.append(f"line {i}: unknown record_id {rid!r}")
            continue
        if rid in probs:
            errors.append(f"line {i}: duplicate record_id {rid}")
            continue
        try:
            p = float(r["late_probability"])
        except (TypeError, ValueError):
            errors.append(f"line {i}: probability {r['late_probability']!r} is not a number")
            continue
        if not math.isfinite(p) or not 0 <= p <= 1:
            errors.append(f"line {i}: probability {p} must be between 0 and 1")
            continue
        probs[rid] = p
    missing = len(set(answers) - {r["record_id"] for r in rows})
    if missing:
        errors.append(f"{missing} test record_id(s) are missing")
    if errors:
        print("REJECTED:", len(errors), "problem(s)")
        for e in errors[:10]:
            print(" -", e)
        return

    # 2. Score it: mean log loss, lower is better.
    total = 0.0
    for rid, y in answers.items():
        q = min(max(probs[rid], 1e-15), 1 - 1e-15)
        total -= y * math.log(q) + (1 - y) * math.log(1 - q)
    print(f"log loss: {total / len(answers):.6f}  ({len(answers)} rows)")


if __name__ == "__main__":
    main()
