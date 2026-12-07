"""Scan Spanish Wikipedia parquet shards and score articles by WWII relevance.

Phase 1 of the WWII filtering: it does NOT decide which articles belong to the
domain. It computes simple features for every article, keeps the ones with at
least --min-strong keyword hits, and prints a report so the threshold can be
chosen by looking at real titles.

v2: whole-word matching (fixes "Internazionale" matching "nazi"), removed
"frente oriental/occidental" (also used for WWI), added hit density.

Usage (from experiments/, venv active):
    python scripts/ww2_candidates.py
"""
import argparse
import glob
import random
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

# Proposed keyword patterns. Review them: this is a design choice, not a fact.
STRONG_RE = re.compile(
    r"\b(?:"
    r"segunda guerra mundial|ii guerra mundial|"
    r"wehrmacht|luftwaffe|kriegsmarine|waffen-ss|"
    r"tercer reich|blitzkrieg|holocausto|pearl harbor|"
    r"operación barbarroja|potencias del eje|gestapo|"
    r"hitler\w*|nacionalsocialis\w*|"
    r"nazi(?:s|smo|stas?)?"
    r")\b",
    re.IGNORECASE,
)
# Cheap substring pre-filter: a superset of what STRONG_RE can match, so the
# regex only runs on articles that could possibly contain a hit.
PREFILTER = (
    "guerra mundial",
    "wehrmacht",
    "luftwaffe",
    "kriegsmarine",
    "waffen-ss",
    "reich",
    "blitzkrieg",
    "holocausto",
    "pearl harbor",
    "barbarroja",
    "potencias del eje",
    "gestapo",
    "hitler",
    "nacionalsocialis",
    "nazi",
)
YEAR_RE = re.compile(r"\b(?:1939|1940|1941|1942|1943|1944|1945)\b")

# Well-known articles, only used to check whether the local shards contain them.
REFERENCE_TITLES = [
    "Segunda Guerra Mundial",
    "Batalla de Stalingrado",
    "Operación Barbarroja",
    "Holocausto",
    "Ataque a Pearl Harbor",
    "Desembarco de Normandía",
    "Adolf Hitler",
    "Wehrmacht",
    "Luftwaffe",
]

SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("url", pa.string()),
        ("title", pa.string()),
        ("n_chars", pa.int32()),
        ("strong_hits", pa.int32()),
        ("year_hits", pa.int32()),
        ("title_hit", pa.bool_()),
        ("text", pa.string()),
    ]
)


def score(title, text):
    low = text.lower()
    if any(k in low for k in PREFILTER):
        strong = len(STRONG_RE.findall(text))
    else:
        strong = 0
    years = len(YEAR_RE.findall(text)) if strong else 0
    title_hit = bool(STRONG_RE.search(title))
    return strong, years, title_hit


def scan(raw_dir, out_path, min_strong, batch_size):
    shards = sorted(glob.glob(str(Path(raw_dir) / "*.parquet")))
    if not shards:
        raise SystemExit(f"No .parquet files found in {raw_dir}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    scanned = 0
    saved = 0
    found_reference = set()
    reference = set(REFERENCE_TITLES)

    with pq.ParquetWriter(out_path, SCHEMA) as writer:
        for shard in shards:
            pf = pq.ParquetFile(shard)
            total = pf.metadata.num_rows
            bar = tqdm(total=total, desc=Path(shard).name, unit="art")
            for batch in pf.iter_batches(
                batch_size=batch_size, columns=["id", "url", "title", "text"]
            ):
                data = batch.to_pydict()
                rows = {name: [] for name in SCHEMA.names}
                for i in range(len(data["id"])):
                    title = data["title"][i] or ""
                    text = data["text"][i] or ""
                    scanned += 1
                    if title in reference:
                        found_reference.add(title)
                    strong, years, title_hit = score(title, text)
                    if strong >= min_strong or title_hit:
                        saved += 1
                        rows["id"].append(data["id"][i])
                        rows["url"].append(data["url"][i])
                        rows["title"].append(title)
                        rows["n_chars"].append(len(text))
                        rows["strong_hits"].append(strong)
                        rows["year_hits"].append(years)
                        rows["title_hit"].append(title_hit)
                        rows["text"].append(text)
                if rows["id"]:
                    writer.write_table(pa.table(rows, schema=SCHEMA))
                bar.update(len(data["id"]))
            bar.close()

    return len(shards), scanned, saved, found_reference


def report(out_path, n_shards, scanned, saved, found_reference):
    df = pq.read_table(
        out_path,
        columns=["id", "title", "n_chars", "strong_hits", "year_hits", "title_hit"],
    ).to_pandas()
    df["density"] = df["strong_hits"] / (df["n_chars"].clip(lower=1) / 1000.0)

    print("\n" + "=" * 70)
    print(f"Shards read: {n_shards} | articles scanned: {scanned} | saved: {saved}")

    print("\n-- Reference articles present in the local shards --")
    for t in REFERENCE_TITLES:
        mark = "yes" if t in found_reference else "NOT FOUND"
        print(f"  {t}: {mark}")
    print("  (a 'NOT FOUND' can also be a different exact title in Wikipedia)")

    print("\n-- Articles passing each strong_hits threshold --")
    for th in (2, 5, 10, 20, 50, 100):
        n_all = int((df["strong_hits"] >= th).sum())
        n_long = int(((df["strong_hits"] >= th) & (df["n_chars"] >= 3000)).sum())
        print(f"  >= {th:>3}: {n_all:>7} articles | {n_long:>7} with >= 3000 chars")

    print("\n-- Combined: strong_hits >= H AND density >= D (hits per 1000 chars) --")
    dens = (0.3, 0.6, 1.0, 2.0)
    print("        " + "".join(f"  D>={d:<5}" for d in dens))
    for h in (5, 10, 20):
        cells = []
        for d in dens:
            n = int(((df["strong_hits"] >= h) & (df["density"] >= d)).sum())
            cells.append(f"{n:>9}")
        print(f"  H>={h:<3}" + "".join(cells))

    base = df[df["strong_hits"] >= 5]
    buckets = [(0.0, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 1e9)]
    for lo, hi in buckets:
        sub = base[(base["density"] >= lo) & (base["density"] < hi)]
        label = f"{lo}-{hi}" if hi < 1e8 else f"{lo}+"
        print(f"\n-- Random sample: hits >= 5, density {label} ({len(sub)} articles) --")
        if len(sub) == 0:
            continue
        sample = sub.sample(min(12, len(sub)), random_state=0)
        for _, r in sample.iterrows():
            print(
                f"  [{r.strong_hits:>3} hits, {r.n_chars:>6} chars, "
                f"d={r.density:.2f}] {r.title}"
            )

    print("\n-- Top 15 by strong_hits --")
    for _, r in df.sort_values("strong_hits", ascending=False).head(15).iterrows():
        print(f"  [{r.strong_hits:>4} hits, {r.n_chars:>6} chars] {r.title}")
    print("=" * 70)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw/20231101.es")
    ap.add_argument("--out", default="data/ww2_articles/candidates.parquet")
    ap.add_argument("--min-strong", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2000)
    args = ap.parse_args()

    random.seed(0)
    n_shards, scanned, saved, found = scan(
        args.raw_dir, args.out, args.min_strong, args.batch_size
    )
    report(args.out, n_shards, scanned, saved, found)


if __name__ == "__main__":
    main()
