import json
import re
import shutil
import os
import argparse
import sys


def parse_args():
    p = argparse.ArgumentParser(description="Reorder conversation_progress.jsonl by content id then Translator->Reviewer")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_infile = os.path.join(script_dir, "conversation_progress.jsonl")
    p.add_argument("infile", nargs="?", default=default_infile)
    p.add_argument("-o","--out", help="output file (default: infile.sorted.jsonl)")
    p.add_argument("--inplace", action="store_true", help="overwrite infile (backup saved as infile.bak)")
    return p.parse_args()


def try_parse_json(s):
    if isinstance(s, (dict, list)):
        return s
    if not isinstance(s, str):
        return s
    try:
        return json.loads(s)
    except Exception:
        return s


def extract_ids(content):
    ids = []
    content = try_parse_json(content)
    def rec(o):
        if isinstance(o, dict):
            # direct id
            if "id" in o:
                ids.append(str(o["id"]))
            for v in o.values():
                rec(v)
        elif isinstance(o, list):
            for el in o:
                rec(el)
    rec(content)
    # preserve order, unique
    seen = set()
    out = []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def id_key(s):
    if s is None:
        return (float('inf'),)
    s = str(s)
    parts = re.split(r"[\.\-_]", s)
    key = []
    for p in parts:
        if p == "":
            continue
        try:
            key.append(int(p))
        except Exception:
            key.append(p)
    return tuple(key)


def role_priority(name):
    if not name:
        return 2
    n = str(name).lower()
    if "translator" in n or "termextractor" in n:
        return 0
    if "review" in n or "reviewer" in n:
        return 1
    # fallback: put others after reviewer
    return 2


def main():
    args = parse_args()
    infile = args.infile
    out = args.out or infile + ".sorted.jsonl"
    if not os.path.exists(infile):
        print(f"Input file not found: {infile}", file=sys.stderr)
        sys.exit(2)

    items = []
    with open(infile, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Warning: skipping unparsable line {idx+1}: {e}", file=sys.stderr)
                continue
            content = obj.get("content")
            ids = extract_ids(content)
            if ids:
                # choose the "smallest" id by natural ordering
                key_id = min(ids, key=lambda s: id_key(s))
            else:
                # fallback to ts or index
                key_id = obj.get("ts", idx)
            rp = role_priority(obj.get("name"))
            items.append((obj, key_id, rp, idx))

    def sort_key(t):
        obj, key_id, rp, idx = t
        return (id_key(key_id), rp, idx)

    items_sorted = sorted(items, key=sort_key)

    if args.inplace:
        bak = infile + ".bak"
        shutil.copyfile(infile, bak)

    with open(out, "w", encoding="utf-8") as fo:
        for obj, *_ in items_sorted:
            fo.write(json.dumps(obj, ensure_ascii=False) + "\n")

    if args.inplace and out != infile:
        # replace infile with out
        shutil.move(out, infile)
        print(f"Overwrote {infile} (backup at {infile}.bak)")
    else:
        print(f"Wrote reordered file: {out}")


if __name__ == "__main__":
    main()
