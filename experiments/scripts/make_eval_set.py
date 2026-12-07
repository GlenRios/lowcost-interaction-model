"""Build the paraphrase set with the teacher (llama-server must be running).

For every accepted know item (know_level <= --max-level) the teacher gives:
  - "clave": the shortest literal fragment of the answer that holds the requested fact
    (used later for automatic scoring: the model answer is correct if it contains it);
  - 3 rewordings of the question (same facts, other words).
Automatic checks on each rewording: one question only, different from the original,
same numbers, same capitalised names, no "el texto/artículo". The clave must appear
literally in the answer, be shorter than the answer and not appear in the question.

Rule used later (to avoid leakage): the FIRST valid rewording goes to the held-out
evaluation; the others are for training augmentation.

Usage (from experiments/, llama-server running):
    python scripts/make_eval_set.py --limit-batches 2     # quick test
    python scripts/make_eval_set.py                       # all items of levels 1..3
Output: data/eval/paraphrases.jsonl (resumable; one line per kept item).
"""
import argparse
import json
import re
import time
from pathlib import Path

import teacher_pilot as tp
from generate_data import DOUBLE_Q_RE

tp.SYSTEM = ("Eres un asistente que reformula preguntas en español para preparar "
             "datos de evaluación. Respondes únicamente con JSON válido, sin explicaciones.")

PROMPT = """Para cada elemento hay una pregunta y su respuesta. Tarea:
1. "clave": copia literal, de la respuesta, del fragmento MÁS CORTO que contiene el dato pedido (un nombre, una cifra, una fecha, un lugar). Máximo 8 palabras. No copies la respuesta completa.
2. "reformulaciones": {k} formas distintas de preguntar exactamente lo mismo, con otras palabras y otra estructura.

Reglas de las reformulaciones:
- Conserva todos los nombres propios, fechas y cifras de la pregunta, escritos igual. No añadas ni quites datos.
- No cambies el sentido ni uses sinónimos que lo alteren.
- Cada una es una sola pregunta, se entiende sin contexto y es distinta de la original y de las demás.

{items}

Formato: una única lista JSON como esta:
[{{"n": 1, "clave": "...", "reformulaciones": ["...", "..."]}}]
/no_think"""


def nums(s):
    return set(re.findall(r"\d+", s))


def names(q):
    """Capitalised words that are not the first word of the question."""
    words = re.findall(r"[\wáéíóúüñÁÉÍÓÚÜÑ\-]+", q)
    return {tp.norm(w) for w in words[1:] if w[0].isupper() and len(w) >= 3}


def jaccard(a, b):
    a, b = set(tp.norm(a).split()), set(tp.norm(b).split())
    return len(a & b) / max(1, len(a | b))


def valid_reword(orig, new):
    new = str(new).strip()
    if not new or new.count("?") != 1 or not new.endswith("?"):
        return "format"
    if tp.norm(new) == tp.norm(orig) or jaccard(orig, new) > 0.85:
        return "too_similar"
    if nums(new) != nums(orig):
        return "numbers"
    nn = tp.norm(new)
    if not all(n in nn for n in names(orig)):
        return "names"
    if tp.BAD_Q_RE.search(new) or DOUBLE_Q_RE.search(new):
        return "style"
    return None


def valid_clave(clave, answer, question):
    c = tp.norm(str(clave))
    n = len(c.split())
    if not c or n > 8 or n >= len(tp.norm(answer).split()):
        return False
    return c in tp.norm(answer) and c not in tp.norm(question)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--data", default="data/generated/know_qa.jsonl")
    ap.add_argument("--out", default="data/eval/paraphrases.jsonl")
    ap.add_argument("--min-level", type=int, default=1)
    ap.add_argument("--max-level", type=int, default=3)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--max-tokens", type=int, default=1800)
    ap.add_argument("--limit-batches", type=int, default=0)
    args = ap.parse_args()

    items = []
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not (args.min_level <= r["know_level"] <= args.max_level):
                continue
            for j, it in enumerate(r["items"]):
                if it.get("accepted"):
                    items.append({"id": f"{r['chunk_id']}#{j}", "chunk_id": r["chunk_id"],
                                  "article_id": r["article_id"], "title": r["title"],
                                  "know_level": r["know_level"],
                                  "pregunta": it["pregunta"].strip(),
                                  "respuesta": it["respuesta"].strip()})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out, encoding="utf-8") as f:
            done = {json.loads(l)["id"] for l in f if l.strip()}
    # items already tried are tracked in a side file so that rejected ones are not retried
    tried_path = out.with_suffix(".tried")
    tried = set(tried_path.read_text().split()) if tried_path.exists() else set()
    todo = [x for x in items if x["id"] not in tried]
    batches = [todo[i:i + args.batch] for i in range(0, len(todo), args.batch)]
    if args.limit_batches:
        batches = batches[: args.limit_batches]
    print(f"{len(items)} accepted items (levels {args.min_level}..{args.max_level}), {len(tried)} already "
          f"tried, {len(batches)} batches to do -> {out}", flush=True)

    rejected = {}
    kept_total, t0, errors = 0, time.time(), 0
    for bi, batch in enumerate(batches, start=1):
        lines = [f"{n}. Pregunta: {x['pregunta']}\n   Respuesta: {x['respuesta']}"
                 for n, x in enumerate(batch, start=1)]
        try:
            raw, fin, _, _, dt = tp.ask(args.url, PROMPT.format(k=args.k, items="\n".join(lines)),
                                        args.max_tokens, args.temperature)
            errors = 0
        except Exception as e:
            errors += 1
            print(f"  ERROR batch {bi}: {e}", flush=True)
            if errors >= 5:
                raise SystemExit("5 errors in a row: is llama-server running?")
            continue
        got = {}
        for obj in tp.parse_items(raw) or []:
            try:
                got[int(obj.get("n"))] = obj
            except (TypeError, ValueError):
                pass
        kept = 0
        with open(out, "a", encoding="utf-8") as f:
            for n, x in enumerate(batch, start=1):
                obj = got.get(n)
                if not obj:
                    rejected["missing"] = rejected.get("missing", 0) + 1
                    continue
                if not valid_clave(obj.get("clave", ""), x["respuesta"], x["pregunta"]):
                    rejected["clave"] = rejected.get("clave", 0) + 1
                    continue
                good = []
                for w in obj.get("reformulaciones") or []:
                    why = valid_reword(x["pregunta"], w)
                    if why:
                        rejected[why] = rejected.get(why, 0) + 1
                    elif str(w).strip() not in good:
                        good.append(str(w).strip())
                if not good:
                    continue
                f.write(json.dumps({**x, "clave": str(obj["clave"]).strip(),
                                    "reformulaciones": good}, ensure_ascii=False) + "\n")
                kept += 1
        with open(tried_path, "a") as f:
            f.write("\n".join(x["id"] for x in batch) + "\n")
        kept_total += kept
        el = time.time() - t0
        print(f"[{bi}/{len(batches)}] kept {kept}/{len(batch)} | total {kept_total} | "
              f"{dt:3.0f} s | ETA {el / bi * (len(batches) - bi) / 60:.0f} min", flush=True)
    print(f"\nDone. Kept {kept_total}. Rejections by reason: {rejected}")


if __name__ == "__main__":
    main()
