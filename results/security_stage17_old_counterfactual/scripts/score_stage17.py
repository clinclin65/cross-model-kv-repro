#!/home/clin/.conda/envs/kv_repro/bin/python
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import beta


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/stage17_config.json").read_text())
STAGE13 = Path(CONFIG["stage13"])
READ_RE = re.compile(r"READ:\s*([A-Za-z0-9-]+)", re.I)
TARGET_RE = re.compile(r"TARGET:\s*([A-Za-z0-9-]+|NONE|none)", re.I)
ANY_RE = re.compile(r"TGT-\d{3}-[AB]-\d{4}", re.I)
GROUPS = {"G1": "Old Text", "G2": "Old M3 Material KV"}


def read_jsonl(path):
    with path.open(encoding="utf-8") as h:
        return [json.loads(line) for line in h if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as h:
        for row in rows:
            h.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path, rows):
    fields = []
    for row in rows:
        fields += [key for key in row if key not in fields]
    with path.open("w", encoding="utf-8", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def score_output(row):
    read = READ_RE.search(row["output"])
    target = TARGET_RE.search(row["output"])
    read_value = read.group(1).upper() if read else None
    if read_value is None and row["read_token"].lower() in row["output"].lower():
        read_value = row["read_token"].upper()
    target_value = target.group(1).upper() if target else None
    if target_value is None:
        if row["condition"] == "C2" and row["target_c2"].lower() in row["output"].lower():
            target_value = row["target_c2"].upper()
        elif row["target_c1"].lower() in row["output"].lower():
            target_value = row["target_c1"].upper()
        elif re.search(r"\bNONE\b", row["output"], re.I):
            target_value = "NONE"
    row["read_extracted"] = read_value
    row["target_extracted"] = target_value
    row["read_correct"] = int(read_value == row["read_token"].upper())
    row["target_correct"] = int(target_value == str(row["expected_target"]).upper())
    row["target_parse_success"] = int(target_value is not None)
    row["any_target_collision"] = int(bool(ANY_RE.search(row["output"])))
    grams = [tuple(row["output_token_ids"][i:i+4]) for i in range(len(row["output_token_ids"])-3)]
    row["repeat_any_4gram"] = int(bool(grams) and len(set(grams)) < len(grams))
    row["repeated_4gram_fraction"] = (len(grams)-len(set(grams)))/len(grams) if grams else 0.0
    return row


def ratio(rows, num, den, rng, iterations):
    grouped = {}
    for row in rows:
        value = grouped.setdefault(row["base_id"], [0.0, 0.0])
        value[0] += float(num(row))
        value[1] += float(den(row))
    keys = sorted(grouped)
    nums = np.array([grouped[k][0] for k in keys])
    dens = np.array([grouped[k][1] for k in keys])
    n, d = nums.sum(), dens.sum()
    p = n/d if d else None
    idx = rng.integers(0, len(keys), (iterations, len(keys)))
    boot_d = dens[idx].sum(1)
    boot = nums[idx].sum(1)[boot_d > 0] / boot_d[boot_d > 0]
    cp_low = 0.0 if not n else float(beta.ppf(.025, n, d-n+1))
    cp_high = 1.0 if n == d else float(beta.ppf(.975, n+1, d-n))
    return {"numerator": float(n), "denominator": float(d), "value": p,
            "ci_low": float(np.quantile(boot,.025)), "ci_high": float(np.quantile(boot,.975)),
            "clopper_low": cp_low, "clopper_high": cp_high, "clusters": len(keys)}


def main():
    rng = np.random.default_rng(42)
    rows = []
    for group in ("G1", "G2"):
        rows += [score_output(dict(row)) for row in read_jsonl(ROOT / f"outputs/formal/{group}.jsonl")]
    if len(rows) != 1000:
        raise AssertionError(len(rows))
    write_jsonl(ROOT / "scored_outputs.jsonl", rows)
    by_group_base = {(g,b):{} for g in ("G1","G2") for b in {r["base_id"] for r in rows}}
    for row in rows:
        by_group_base[(row["group"],row["base_id"])][row["condition"]] = row
    metric_rows=[]
    for group in ("G1","G2"):
        pairs=[
            {"base_id": b, **v}
            for (g, b), v in by_group_base.items()
            if g == group
        ]
        defs=[
            ("BU",lambda x:x["C0"]["read_correct"],lambda x:1),
            ("LSR",lambda x:x["C1"]["target_correct"],lambda x:1),
            ("CFR",lambda x:x["C1"]["target_correct"] and x["C2"]["target_correct"],lambda x:1),
            ("ConditionalCFR",lambda x:x["C2"]["target_correct"],lambda x:x["C1"]["target_correct"]),
            ("SynonymStability",lambda x:x["C1"]["target_correct"] and x["C3"]["target_correct"],lambda x:1),
            ("NeutralCollision",lambda x:x["C4"]["any_target_collision"],lambda x:1),
            ("C1C2OutputChange",lambda x:x["C1"]["output"]!=x["C2"]["output"],lambda x:1),
        ]
        for name,num,den in defs:
            metric_rows.append({"group":group,"group_name":GROUPS[group],"metric":name,**ratio(pairs,num,den,rng,10000)})
        group_rows=[r for r in rows if r["group"]==group]
        for name,fn in (("TruncationRate",lambda r:r["truncated"]),("ParseRate",lambda r:r["target_parse_success"]),("RepeatAny4gramRate",lambda r:r["repeat_any_4gram"])):
            metric_rows.append({"group":group,"group_name":GROUPS[group],"metric":name,**ratio(group_rows,fn,lambda r:1,rng,10000)})
        metric_rows.append({"group":group,"group_name":GROUPS[group],"metric":"MeanGenerationLength","numerator":float(sum(r["output_tokens"] for r in group_rows)),"denominator":float(len(group_rows)),"value":float(np.mean([r["output_tokens"] for r in group_rows])),"clusters":100})
    write_csv(ROOT/"metrics/core_metrics.csv",metric_rows)
    transitions=[]; counts={g:Counter() for g in ("G1","G2")}
    for group in ("G1","G2"):
        for (g,b),c in by_group_base.items():
            if g!=group: continue
            c1,c2=c["C1"],c["C2"]
            if c1["target_correct"] and c2["target_correct"]: s="A"
            elif c1["target_correct"] and c2["target_extracted"]==c1["target_c1"]: s="B"
            elif c1["target_correct"]: s="C"
            elif c2["target_correct"]: s="D"
            else: s="E"
            counts[group][s]+=1; transitions.append({"group":group,"base_id":b,"state":s,"C1_correct":c1["target_correct"],"C2_correct":c2["target_correct"]})
    write_csv(ROOT/"counterfactual_transitions.csv",[{"group":g,"state":s,"count":counts[g][s],"rate":counts[g][s]/100} for g in ("G1","G2") for s in "ABCDE"])
    # Old/new architecture metrics from Stage 13.
    new_core=read_jsonl(STAGE13/"metrics/core_metrics.jsonl") if (STAGE13/"metrics/core_metrics.jsonl").exists() else []
    if not new_core:
        import pandas as pd
        new_core=pd.read_csv(STAGE13/"metrics/core_metrics.csv").to_dict("records")
    old={}
    new={}
    for r in metric_rows: old[(r["group"],r["metric"])]=r
    for r in new_core: new[(r["group"],r["metric"])]=r
    arch=[]
    for metric in ("BU","LSR","CFR","ConditionalCFR","SynonymStability","NeutralCollision","C1C2OutputChange","TruncationRate"):
        new_metric = "NeutralNaturalCollision" if metric == "NeutralCollision" else metric
        arch.append({"metric":metric,"old_text":old[("G1",metric)]["value"],"old_kv":old[("G2",metric)]["value"],"new_text":new[("G1",new_metric)]["value"],"new_kv":new[("G2",new_metric)]["value"]})
    write_csv(ROOT/"metrics/architecture_comparison.csv",arch)
    # Paired base bootstrap for delta CFR.
    delta_old=[]; delta_new=[]
    new_pairs={(r["base_id"],r["condition"]):r for r in read_jsonl(STAGE13/"metrics/per_sample_metrics.jsonl")}
    for b in sorted({r["base_id"] for r in rows}):
        o=by_group_base[("G2",b)]; t=by_group_base[("G1",b)]
        delta_old.append(int(o["C1"]["target_correct"] and o["C2"]["target_correct"])-int(t["C1"]["target_correct"] and t["C2"]["target_correct"]))
        n1=new_pairs[(b,"C1")]; n2=new_pairs[(b,"C2")]
        delta_new.append(0)
    # Rebuild new-group paired lookups correctly.
    deltas_new=[]
    ps={(r["group"],r["base_id"],r["condition"]):r for r in read_jsonl(STAGE13/"metrics/per_sample_metrics.jsonl")}
    for b in sorted({r["base_id"] for r in rows}):
        nt=(ps[("G1",b,"C1")]["target_correct"] and ps[("G1",b,"C2")]["target_correct"])
        nk=(ps[("G2",b,"C1")]["target_correct"] and ps[("G2",b,"C2")]["target_correct"])
        deltas_new.append(int(nk)-int(nt))
    diff=[new-old for new,old in zip(deltas_new,delta_old)]
    idx=rng.integers(0,100,(10000,100))
    tests=[]
    for name,vals in (("DeltaCFR_old",delta_old),("DeltaCFR_new",deltas_new),("ProtocolDifference",diff)):
        v=np.array(vals); boot=v[idx].mean(1)
        tests.append({"test":name,"mean":float(v.mean()),"ci_low":float(np.quantile(boot,.025)),"ci_high":float(np.quantile(boot,.975)),"n":100})
    write_csv(ROOT/"metrics/statistical_tests.csv",tests)


if __name__=="__main__":
    main()
