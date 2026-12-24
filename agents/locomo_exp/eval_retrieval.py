import argparse, re
from collections import defaultdict

from loaders import load_locomo, split_dev_test
from stores import NaiveRAGStore, estimate_context_tokens

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/locomo10.json")
ap.add_argument("--dev-size", type=int, default=2)
args = ap.parse_args()

convs, qas = load_locomo(args.data)
dev_qas, _ = split_dev_test(sorted(convs), qas, args.dev_size)
dev_qas = [q for q in dev_qas if q.category != "adversarial"]

for cs in (1, 2, 4, 6):
    store = NaiveRAGStore("cache/stores", chunk_size=cs)
    rec: dict[tuple[int, str], list[float]] = defaultdict(list)
    tok: dict[int, list[int]] = defaultdict(list)
    for cid in sorted({q.conv_id for q in dev_qas}):
        store.build_or_load(cid, convs[cid])
        for q in (x for x in dev_qas if x.conv_id == cid):
            ids = set(re.findall(r"D\d+:\d+", " ".join(q.evidence)))
            if not ids:
                continue
            for k in (3, 5, 8, 10):
                ctx = store.retrieve(q.question, top_k=k)
                text = "\n".join(ctx)
                rec[(k, q.category)].append(sum(f"[{i} " in text for i in ids) / len(ids))
                tok[k].append(estimate_context_tokens(ctx))
    for k in (3, 5, 8, 10):
        per_cat = {c: round(sum(v) / len(v), 3) for (kk, c), v in sorted(rec.items()) if kk == k}
        print(f"chunk={cs} top_k={k} avg_tokens={sum(tok[k]) / max(1, len(tok[k])):.0f} recall={per_cat}")
