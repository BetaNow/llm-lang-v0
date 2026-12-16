"""Phase B tables: transitions per arm, and a "keep" variant of the revisions.

    python phase_b_report.py v2 v2base     # prefixes written by phase_b.py

For each prefix and arm it writes results/<prefix>_keep_<arm>_veri_test_samples.jsonl: the revision, except that a
reply without any code block keeps the initial program (the model said "it is already correct" instead of
repeating it). Both variants are then compared with stats.py. Transitions (wrong -> fixed, correct -> broken,
program unchanged) are written to results/<prefix>_phase_b.json.
"""
from __future__ import annotations

import json
import sys

import harness


def code(text, task):
    return (harness.extract_code(text, task) or "").strip()


def main(prefixes):
    for prefix in prefixes:
        init = [json.loads(l) for l in open(f"results/{prefix}_init_veri_test_samples.jsonl")]
        out = {}
        for arm in "abcd":
            try:
                rev = [json.loads(l) for l in open(f"results/{prefix}_rev_{arm}_veri_test_samples.jsonl")]
            except FileNotFoundError:
                continue
            keep = []
            for a, b in zip(init, rev):
                no_code = harness.extract_code(b["text"], b["task"]) is None
                keep.append(dict(a) if no_code else b)
            with open(f"results/{prefix}_keep_{arm}_veri_test_samples.jsonl", "w") as fh:
                for r in keep:
                    fh.write(json.dumps({k: r[k] for k in ("task", "mode", "text", "grade")}) + "\n")
            for variant, rows in (("strict", rev), ("keep", keep)):
                wrong = [i for i, a in enumerate(init) if not a["grade"]["passed"]]
                right = [i for i, a in enumerate(init) if a["grade"]["passed"]]
                out[f"{arm}_{variant}"] = {
                    "programs": len(init),
                    "unchanged": sum(code(a["text"], a["task"]) == code(b["text"], b["task"]) for a, b in zip(init, rows)),
                    "no_code_reply": sum(harness.extract_code(b["text"], b["task"]) is None for b in rev),
                    "initially_wrong": len(wrong),
                    "fixed": sum(rows[i]["grade"]["passed"] for i in wrong),
                    "changed_among_wrong": sum(code(init[i]["text"], init[i]["task"]) != code(rows[i]["text"], rows[i]["task"])
                                               for i in wrong),
                    "initially_correct": len(right),
                    "broken": sum(not rows[i]["grade"]["passed"] for i in right),
                    "pass_rate": round(sum(r["grade"]["passed"] for r in rows) / len(rows), 4),
                }
        with open(f"results/{prefix}_phase_b.json", "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"== {prefix}: initial pass rate {sum(a['grade']['passed'] for a in init) / len(init):.3f}")
        for k, v in out.items():
            print(f"  {k:9s} unchanged {v['unchanged']:3d}/{v['programs']}  fixed {v['fixed']:3d}/{v['initially_wrong']}"
                  f" (changed {v['changed_among_wrong']})  broken {v['broken']:2d}/{v['initially_correct']}"
                  f"  no-code replies {v['no_code_reply']:3d}  pass {v['pass_rate']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["v2"])
