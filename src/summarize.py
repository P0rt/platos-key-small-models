"""Collect the four pair results into one table (Markdown + JSON)."""
import json, glob, os, statistics

NAMES = {"qwen05": "Qwen2.5-0.5B", "qwen15": "Qwen2.5-1.5B", "smol360": "SmolLM2-360M"}
rows, out = [], []
for p in sorted(glob.glob("../results/*_to_*.json")):
    d = json.load(open(p))
    t = d["test"]
    best_ctrl = max(t[c]["acc"] for c in ("random_rotation", "shuffled_rotation", "mean_key"))
    raw = d["raw_hits"]
    rot_h, self_h, shuf_h = raw["rotation"], raw["self_swap"], raw["shuffled_rotation"]
    assert len(rot_h) == len(self_h) == len(shuf_h) == t["rotation"]["n"]
    both = sum(1 for a, b in zip(rot_h, self_h) if a and b)
    mapped_only = sum(1 for a, b in zip(rot_h, self_h) if a and not b)
    self_only = sum(1 for a, b in zip(rot_h, self_h) if not a and b)
    neither = sum(1 for a, b in zip(rot_h, self_h) if not a and not b)
    self_hits = both + self_only
    assert both + mapped_only == t["rotation"]["hits"] and self_hits == t["self_swap"]["hits"]
    shuf_on_self_hits = sum(1 for s, b in zip(shuf_h, self_h) if s and b)
    same_case = both / self_hits if self_hits else None
    shuf_on_self = shuf_on_self_hits / self_hits if self_hits else None
    r = {
        "pair": f'{NAMES[d["donor"]]} -> {NAMES[d["recipient"]]}',
        "facts_kept": d["kept"], "dropped_first_token": d["dropped_first_token"],
        "dropped_answer_in_subject": d["dropped_answer_in_subject"],
        "train": d["facts_per_split"]["train"], "test_swaps": t["rotation"]["n"],
        "layers": d["selected_layers"], "depth": d["selected_depth"],
        "rotation": t["rotation"]["acc"], "rotation_hits": t["rotation"]["hits"],
        "self_swap": t["self_swap"]["acc"], "self_swap_hits": t["self_swap"]["hits"],
        "retention": d["retention_vs_self_swap"], "retention_ci": d["retention_ci95_cluster"],
        "paired_both": both, "paired_mapped_only": mapped_only,
        "paired_self_only": self_only, "paired_neither": neither,
        "same_case_retention": round(same_case, 3) if same_case is not None else None,
        "shuffled_on_self_hits": shuf_on_self_hits,
        "shuffled_on_self_rate": round(shuf_on_self, 3) if shuf_on_self is not None else None,
        "advantage_on_self": round(same_case - shuf_on_self, 3) if same_case is not None else None,
        "rotation_ci_cluster": d["rotation_ci95_cluster"],
        "random": t["random_rotation"]["acc"], "shuffled": t["shuffled_rotation"]["acc"], "mean_key": t["mean_key"]["acc"],
        "best_control": best_ctrl,
        "ridge": t["ridge"]["acc"], "ridge_rescaled": t["ridge_rescaled"]["acc"],
        "mknn_layers": d["mknn_layers"], "mknn_depth": d["mknn_depth"],
        "rotation_at_mknn": t["rotation_at_mknn_layers"]["acc"], "rotation_at_mknn_hits": t["rotation_at_mknn_layers"]["hits"],
        "macro_rotation": d["macro_rotation"], "macro_self_swap": d["macro_self_swap"],
        "val_acc_selected": d["val_acc_selected"], "seconds": d["seconds"],
        "per_relation": d["per_relation"],
    }
    rows.append(r)

for r in rows:
    print(json.dumps({k: v for k, v in r.items() if k != "per_relation"}))
    sc = f'{r["same_case_retention"]:.3f}' if r["same_case_retention"] is not None else "n/a"
    sh = f'{r["shuffled_on_self_rate"]:.3f}' if r["shuffled_on_self_rate"] is not None else "n/a"
    adv = f'{r["advantage_on_self"]:.3f}' if r["advantage_on_self"] is not None else "n/a"
    print(
        f'   paired overlap: both={r["paired_both"]} mapped_only={r["paired_mapped_only"]} '
        f'self_only={r["paired_self_only"]} neither={r["paired_neither"]} '
        f'| same_case={sc} (total_ratio={r["retention"]:.3f}) '
        f'| shuffled_on_self={r["shuffled_on_self_hits"]}/{r["self_swap_hits"]} ({sh}) '
        f'| advantage_on_self={adv}'
    )
    print("   per relation:", {k: f'{v["rotation"]}/{v["self_swap"]}/{v["n"]}' for k, v in r["per_relation"].items()})

if rows:
    med = lambda k: statistics.median(r[k] for r in rows)
    print("MEDIANS rotation", med("rotation"), "self", med("self_swap"), "retention", med("retention"),
          "best_control", med("best_control"), "at_mknn", med("rotation_at_mknn"))
json.dump(rows, open("../results/summary.json", "w"), indent=1)
