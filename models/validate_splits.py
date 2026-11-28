"""Check that duplicate families do not leak between train/validation/test splits."""
import argparse, json
from collections import defaultdict

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--enforce-group-split", action="store_true", help="Also require each Telegram group to belong to a single split")
args = parser.parse_args()
family_splits = defaultdict(set)
group_splits = defaultdict(set)
for line_no, line in enumerate(open(args.input, encoding="utf-8"), 1):
    if not line.strip(): continue
    row = json.loads(line)
    if row.get("synthetic", False): continue
    split = row.get("split")
    if split not in {"train", "validation", "test"}:
        raise SystemExit(f"line {line_no}: invalid/missing split")
    family = row.get("duplicate_family_id")
    if family: family_splits[family].add(split)
    group = row.get("group_id")
    if group: group_splits[group].add(split)
leaks = [key for key, splits in family_splits.items() if len(splits) > 1]
if leaks:
    raise SystemExit(f"Duplicate-family leakage across splits: {leaks[:20]}")
if args.enforce_group_split:
    group_leaks = [key for key, splits in group_splits.items() if len(splits) > 1]
    if group_leaks:
        raise SystemExit(f"Telegram group leakage across splits: {group_leaks[:20]}")
print(f"Split integrity OK. Duplicate families checked: {len(family_splits)}")
if args.enforce_group_split: print(f"Groups checked: {len(group_splits)}")
