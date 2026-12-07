"""Count Qwen tokens per article group and per knowledge level.

Usage (from experiments/, venv active):
    python scripts/count_tokens.py
    python scripts/count_tokens.py --parquet data/splits_v2/articles_assigned.parquet
"""
import argparse

import pandas as pd
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/splits_v2/articles_assigned.parquet")
    ap.add_argument("--tokenizer", default="models/base/Qwen3-1.7B")
    ap.add_argument("--chunk-limit", type=int, default=3000)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    df = pd.read_parquet(
        args.parquet, columns=["title", "group", "know_level", "text"]
    )
    df = df[df["group"].isin(["know", "skill", "eval_unans"])].copy()
    df["tokens"] = [
        len(tok(t, add_special_tokens=False)["input_ids"]) for t in df["text"]
    ]

    print(df.groupby("group")["tokens"].agg(["count", "median", "sum", "max"]))
    know = df[df["group"] == "know"]
    for lvl in sorted(l for l in know["know_level"].unique() if l > 0):
        sub = know[know["know_level"].between(1, lvl)]
        print(
            f"knowledge up to level {lvl}: {len(sub)} articles, "
            f"{int(sub['tokens'].sum())} tokens"
        )
    over = int((df["tokens"] > args.chunk_limit).sum())
    print(f"articles over {args.chunk_limit} tokens: {over} of {len(df)}")


if __name__ == "__main__":
    main()
