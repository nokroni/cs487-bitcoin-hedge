"""Write the common LaTeX values from the paired weekly risk records."""
import csv
from datetime import datetime
import json
from pathlib import Path
import sys


def write(out, source):
    summary = json.loads((source/"results.json").read_bytes())
    with (source/"weekly.csv").open(encoding="utf-8",newline="") as handle:
        weeks = list(csv.DictReader(handle))
    main = summary["policies"]["one_eth"]
    other = summary["policies"]["fixed_btc_value"]
    macros = {"ReplayBTC": f'{summary["btc_per_account_median"]:.7f}'}
    def rows(entries):
        return "\n" + "\n".join(" & ".join(map(str, row)) + r" \\" for row in entries) + "\n"
    years = []
    for year in ("2022","2023","2024","2025","2026","all"):
        a,b = main[year],other[year]
        years.append(["All weeks" if year=="all" else year, a["weeks"],
                      a["trades"],a["changes"],f'{a["lower"]}/{a["higher"]}',
                      b["trades"],b["changes"],f'{b["lower"]}/{b["higher"]}'])
    macros["ReplayYears"] = rows(years)
    counts = []
    for label, prefix, stats in (("One ETH (main)", "ReplayOne", main["all"]),
                                ("Fixed BTC value", "ReplayFixed", other["all"])):
        counts.append([label,stats["trades"],stats["changes"],stats["lower"],stats["higher"],stats["equal"]])
        macros[prefix+"Weekly"] = f'{stats["weekly_mean"]:.2f}'
        macros[prefix+"Joint"] = f'{stats["joint_mean"]:.2f}'
        macros[prefix+"Delta"] = f'{stats["delta"]:.3f}'
        macros[prefix+"CI"] = f'[{stats["interval95"][0]:+.2f}, {stats["interval95"][1]:+.2f}]'
    macros["ReplayCounts"] = rows(counts)
    examples = []
    for date in ("2023-10-18","2023-12-27"):
        r = next(r for r in weeks if r["sizing"]=="fixed_btc_value" and r["decision_utc"].startswith(date))
        assert r["weekly_worst"] == r["joint_worst"]
        prefix = "ReplayOct" if date.endswith("10-18") else "ReplayDec"
        for name,key in (("Weekly","weekly_risk"),("Joint","joint_risk")):
            macros[prefix+name] = f'{float(r[key]):.2f}'
        examples.append([datetime.fromisoformat(date).strftime("%b %d"), r["release_hours"],
                         r["weekly_worst"],macros[prefix+"Weekly"],macros[prefix+"Joint"]])
    macros["ReplayExamples"] = rows(examples)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text("".join("\\newcommand{\\"+k+"}{"+v+"}\n" for k,v in macros.items()), encoding="utf-8")


if __name__ == "__main__":
    write(Path(sys.argv[1]), Path(__file__).resolve().parent)
