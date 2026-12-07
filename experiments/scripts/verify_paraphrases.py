"""Second pass over data/eval/paraphrases.jsonl: the teacher (llama-server running)
judges, at temperature 0, whether each reworded question asks EXACTLY the same fact as
the original, so that the original answer answers it completely.
Keeps only the rewordings judged "equivalente". Items left with none are dropped.

The judge is the same model as the generator, so it can still miss subtle changes of
meaning: this reduces the noise, it does not remove it.

Usage (from experiments/, llama-server running):
    python scripts/verify_paraphrases.py
Output: data/eval/paraphrases_verified.jsonl (same format; plus "descartadas").
"""
import argparse
import json
import time
from pathlib import Path

import teacher_pilot as tp

tp.SYSTEM = ("Eres un revisor estricto de preguntas en español. "
             "Respondes únicamente con JSON válido, sin explicaciones.")

PROMPT = """Para cada elemento hay una pregunta original, su respuesta y varias reformulaciones. Decide, para cada reformulación, si es "equivalente" o "distinta".

"equivalente": pide exactamente el mismo dato que la pregunta original, de modo que la respuesta dada la contesta completa y correctamente, sin pedir más ni menos información.
"distinta": pide solo una parte de lo que pedía la original, pide más, o cambia el sentido (por ejemplo "último" frente a "más alto", "día" frente a "fecha completa", "qué modelos" frente a "cuántos aparatos").

{items}

Formato: una única lista JSON con un objeto por reformulación; "motivo" solo si es "distinta" (máximo 12 palabras):
[{{"id": "1.1", "veredicto": "equivalente"}}, {{"id": "1.2", "veredicto": "distinta", "motivo": "..."}}]
/no_think"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--inp", default="data/eval/paraphrases.jsonl")
    ap.add_argument("--out", default="data/eval/paraphrases_verified.jsonl")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--limit-batches", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip()]
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in open(out, encoding="utf-8") if l.strip()}
    todo = [r for r in rows if r["id"] not in done]
    batches = [todo[i:i + args.batch] for i in range(0, len(todo), args.batch)]
    if args.limit_batches:
        batches = batches[: args.limit_batches]
    print(f"{len(rows)} items, {len(done)} already verified, {len(batches)} batches",
          flush=True)

    kept_r = dropped_r = kept_i = errors = 0
    t0 = time.time()
    for bi, batch in enumerate(batches, start=1):
        blocks = []
        for n, r in enumerate(batch, start=1):
            rw = "\n".join(f"{n}.{k} {w}" for k, w in enumerate(r["reformulaciones"], start=1))
            blocks.append(f"Elemento {n}\nPregunta original: {r['pregunta']}\n"
                          f"Respuesta: {r['respuesta']}\nReformulaciones:\n{rw}")
        try:
            raw, _, _, _, dt = tp.ask(args.url, PROMPT.format(items="\n\n".join(blocks)),
                                      args.max_tokens, 0.0)
            errors = 0
        except Exception as e:
            errors += 1
            print(f"  ERROR batch {bi}: {e}", flush=True)
            if errors >= 5:
                raise SystemExit("5 errors in a row: is llama-server running?")
            continue
        verdict = {}
        for v in tp.parse_items(raw) or []:
            verdict[str(v.get("id")).strip()] = (str(v.get("veredicto", "")).strip(),
                                                 str(v.get("motivo", "")).strip())
        with open(out, "a", encoding="utf-8") as f:
            for n, r in enumerate(batch, start=1):
                good, bad = [], []
                for k, w in enumerate(r["reformulaciones"], start=1):
                    v, why = verdict.get(f"{n}.{k}", ("sin_veredicto", ""))
                    if v == "equivalente":
                        good.append(w)
                    else:
                        bad.append({"texto": w, "veredicto": v, "motivo": why})
                kept_r += len(good)
                dropped_r += len(bad)
                if good:
                    f.write(json.dumps({**r, "reformulaciones": good, "descartadas": bad},
                                       ensure_ascii=False) + "\n")
                    kept_i += 1
        el = time.time() - t0
        print(f"[{bi}/{len(batches)}] rewordings kept {kept_r}, dropped {dropped_r} | "
              f"{dt:3.0f} s | ETA {el / bi * (len(batches) - bi) / 60:.0f} min", flush=True)
    print(f"\nDone. Items kept: {kept_i}. Rewordings kept {kept_r}, dropped {dropped_r}.")


if __name__ == "__main__":
    main()
