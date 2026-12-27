"""Compare observed peaks and the best repeated performance across placements. Never impute an unmeasured XML."""

from collections import defaultdict
from functools import lru_cache
from statistics import median

from . import rail
from .plan import SIZES, require
from .survey_data import (
    QUEUES,
    REPEATS,
    atomic,
    buffer,
    candidate,
    catalog,
    codes,
    excluded,
    read_csv,
    save,
)
from .targets import GROUPS, decimal


def pct(x, y):
    return f"{(x / y - 1) * 100:.2f}"


def fmt(x):
    if x is None:
        return ""
    return format(x.normalize(), "f")


def status(item, records):
    if excluded(item):
        return "SKIP_" + excluded(item)
    if not records:
        return "PENDING"
    if records[-1]["status"] != "OK":
        return "ERROR_" + records[-1]["status"]
    n = sum(r["status"] == "OK" for r in records)
    return "OK" if n == REPEATS + 1 else f"PARTIAL_{n - 1}"


def point(item, code, records, mib, target):
    state = status(item, records)
    samples = [
        decimal(r[f"bw{mib}"]) for r in records if r["status"] == "OK" and int(r["round"]) > 0
    ]
    failed = sum(r["status"] != "OK" for r in records)
    v = median(samples) if state == "OK" else None
    peak = max(samples, default=None)
    return {
        "id": item["id"],
        "placement": code,
        "mib": mib,
        "status": state,
        "n": len(samples),
        "failures": failed,
        "samples": "|".join(map(fmt, samples)),
        "median": fmt(v),
        "lo": fmt(min(samples)) if samples else "",
        "peak": fmt(peak),
        "peak_round": 1 + samples.index(peak) if samples else "",
        "mad_pct": f"{100 * median(abs(x - v) for x in samples) / v:.2f}" if v else "",
        "goal": str(target),
        "delta_pct": pct(peak, target) if peak else "",
        "meets": int(peak >= target) if peak else "",
        "eligible": int(candidate(item)),
        "qualified": int(candidate(item) and peak >= target) if peak else "",
        "repeated": int(candidate(item) and v >= target) if v else "",
    }


def aggregate(item, points):
    sample = {p["placement"]: decimal(p["median"]) for p in points if p["median"]}
    peaks = {p["placement"]: decimal(p["peak"]) for p in points if p["peak"]}
    target = decimal(points[0]["goal"])
    v = max(sample.values(), default=None)
    peak = max(peaks.values(), default=None)
    complete = len(sample) == len(points)
    return {
        "id": item["id"],
        "mib": points[0]["mib"],
        "covered": len(sample),
        "expected": len(points),
        "status": (
            "OK" if complete else "SKIP_" + excluded(item) if excluded(item) else "INCOMPLETE"
        ),
        "goal": str(target),
        "peak": fmt(peak),
        "peak_placements": "|".join(k for k, x in peaks.items() if x == peak),
        "best_median": fmt(v),
        "median_placements": "|".join(k for k, x in sample.items() if x == v),
        "typical_median": fmt(median(sample.values())) if v else "",
        "lowest_median": fmt(min(sample.values())) if v else "",
        "loss_pct": f"{(v - min(sample.values())) * 100 / v:.2f}" if len(sample) > 1 else "",
        "delta_pct": pct(peak, target) if peak else "",
        "hits": sum(x >= target for x in peaks.values()),
        "eligible": int(candidate(item)),
        "meets": int(peak >= target) if peak else "",
        "qualified": int(candidate(item) and peak >= target) if peak else "",
        "repeated": int(candidate(item) and v >= target) if v else "",
        "failures": sum(p["failures"] for p in points),
    }


@lru_cache
def neighbors():
    out = defaultdict(list)
    for e in read_csv(QUEUES):
        s, v = e["syccl"], e["vericcl"]
        require(
            catalog()[s]["group"] == catalog()[v]["group"]
            and catalog()[s]["chunks"] == catalog()[v]["chunks"],
            "structural group",
        )
        if not excluded(catalog()[s]) and not excluded(catalog()[v]):
            for a, b in ((s, v), (v, s)):
                out[a].append((b, e))
    for options in out.values():
        options.sort(key=lambda p: (-float(p[1]["send"]), -float(p[1]["queue"]), p[0]))
    return out


def compare(rows, group, code, mib, b):
    observed = {r["id"]: decimal(r["peak"]) for r in rows if r["peak"]}
    where = {r["id"]: r.get("peak_placements", code) for r in rows if r["peak"]}
    repeated = {r["id"] for r in rows if r["repeated"] == 1}
    complete = {r["id"] for r in rows if r["status"] == "OK"}
    eligible = {r["id"] for r in rows if r["eligible"]}
    passed = {r["id"] for r in rows if r["qualified"] == 1}
    scope = {"group": group, "placement": code, "mib": mib, "buffer": b, "goal": rows[0]["goal"]}
    summary = dict(**scope)
    for f in ("S", "V"):
        pool = sorted(i for i in eligible if i.startswith(f))
        found = [i for i in pool if i in observed]
        best = max((observed[i] for i in found), default=None)
        summary.update(
            {
                f + "_coverage": f"{len(complete.intersection(pool))}/{len(pool)}",
                f + "_best_ids": "|".join(i for i in found if observed[i] == best),
                f + "_best": fmt(best),
                f + "_placements": "|".join(
                    i + "@" + where[i] for i in found if observed[i] == best
                ),
                f + "_repeated": "|".join(i for i in found if i in repeated),
                f + "_qualified": "|".join(i for i in found if i in passed),
            }
        )
    summary["V_vs_S_pct"] = (
        pct(decimal(summary["V_best"]), decimal(summary["S_best"]))
        if summary["V_best"] and summary["S_best"]
        else ""
    )
    matches = []
    for r in rows:
        a = r["id"]
        is_s = a.startswith("S")
        if not is_s and not int(catalog()[a]["seven"]):
            continue
        options = neighbors().get(a, [])
        # Include all equally similar IDs. Keep the closest qualifying SyCCL distinct
        # from a better structural match that missed its performance target.
        subsets = {"nearest": options}
        if not is_s:
            subsets["seven_same_chunks"] = options
            subsets["nearest_qualified_S"] = [p for p in options if p[0] in passed]
        for kind, opts in subsets.items():
            for other, e in opts or [("", {})]:
                if (
                    kind != "seven_same_chunks"
                    and opts
                    and (e["send"], e["queue"]) != (opts[0][1]["send"], opts[0][1]["queue"])
                ):
                    break
                s, v = (a, other) if is_s else (other, a)
                matches.append(
                    dict(
                        **scope,
                        query=a,
                        kind=kind,
                        S=s,
                        V=v,
                        S_at=where.get(s, ""),
                        V_at=where.get(v, ""),
                        original_match=int(
                            bool(
                                v
                                and int(catalog()[v]["seven"])
                                and s
                                and candidate(catalog()[s])
                                and float(e["inter_queue"]) == 1
                                and (group.startswith("ar-") or float(e["queue"]) == 1)
                            )
                        ),
                        S_repeated=int(s in repeated) if s in observed else "",
                        V_repeated=int(v in repeated) if v in observed else "",
                        S_gbs=fmt(observed.get(s)),
                        V_gbs=fmt(observed.get(v)),
                        S_meets=int(observed[s] >= decimal(scope["goal"])) if s in observed else "",
                        S_qualified=int(s in passed) if s in observed else "",
                        V_qualified=int(v in passed) if v in observed else "",
                        V_vs_S_pct=pct(observed[v], observed[s])
                        if s in observed and v in observed
                        else "",
                        **{k: e.get(k, "") for k in ("send", "queue", "inter_send", "inter_queue")},
                    )
                )
    return summary, matches


def environment_losses(orders, by_size, group, b):
    """Only compare medians from the identical complete XML panel on every placement."""
    if len(orders) < 2:
        return
    for m in SIZES:
        complete = {
            r["id"]: decimal(r["best_median"])
            for r in by_size["BEST", m]
            if r["eligible"] and r["status"] == "OK"
        }
        for code in orders:
            for family in ("S", "V"):
                drops = [
                    (1 - decimal(r["median"]) / complete[r["id"]]) * 100
                    for r in by_size[code, m]
                    if r["id"] in complete and r["id"].startswith(family)
                ]
                yield {
                    "group": group,
                    "buffer": b,
                    "mib": m,
                    "placement": code,
                    "family": family,
                    "matched_xml": len(drops),
                    "best_count": drops.count(0),
                    "median_loss_pct": f"{median(drops):.2f}" if drops else "",
                    "max_loss_pct": f"{max(drops):.2f}" if drops else "",
                }


def report(root, cfg, data):
    targets = rail.references()["SyCCL"]
    both = cfg["orders"] == "both"
    detail, combined, summary, matches, compact = [], [], [], [], []
    losses = []
    total = done = failed = 0
    for g in GROUPS:
        b = buffer(g, cfg["buffers"])
        orders = codes(g, both)
        by_size = defaultdict(list)
        for ident, item in catalog().items():
            if item["group"] != g:
                continue
            by_id = defaultdict(list)
            for code in orders:
                recs = data.get((ident, code), [])
                state = status(item, recs)
                total += int(not excluded(item))
                done += int(state == "OK")
                failed += int(state.startswith("ERROR"))
                short = {"group": g, "placement": code, "buffer": b, "id": ident, "status": state}
                for m in SIZES:
                    p = point(item, code, recs, m, decimal(targets[f"{g}-{m}"]))
                    detail.append(dict(group=g, name=item["name"], buffer=b, **p))
                    by_size[code, m].append(p)
                    by_id[m].append(p)
                    short[f"m{m}"] = p["peak"] + "/" + p["median"] if p["peak"] else ""
                compact.append(short)
            for m in SIZES:
                a = aggregate(item, by_id[m])
                combined.append(dict(group=g, name=item["name"], buffer=b, **a))
                by_size["BEST", m].append(a)
        losses.extend(environment_losses(orders, by_size, g, b))
        for code in (*orders, "BEST"):
            for m in SIZES:
                s, links = compare(by_size[code, m], g, code, m, b)
                summary.append(s)
                matches.extend(links)
    save(root / "environment.csv", losses)
    save(root / "results.csv", detail)
    save(root / "aggregate.csv", combined)
    save(root / "matches.csv", matches)
    save(root / "return.csv", compact)
    save(root / "comparison.csv", summary)
    lines = [
        "# SyCCL 与 VeriCCL 的 A100 实测",
        "",
        f"会话 {cfg['session']}，缓冲方案 {cfg['buffers']}，节点顺序 {cfg['orders']}。每组独立计时 {REPEATS} 次。版本 {cfg['kit'][:12]}，清单 {cfg['index'][:12]}。",
        "",
        f"已完成 **{done}/{total}** 个可运行的 XML 与节点组合，当前失败 {failed} 个。覆盖不完整时标出当前已观察到的最高值，缺测不计为零。",
        "",
        "单位为 in-place algbw（GB/s）。按 A100 表中同算子、同规模、同尺寸的 SyCCL 列逐点判定，允许 1、2、4、8 通道。BEST 取所有节点组合中通过检查的最高计时值。重复达标要求至少一组的五次中位数也达到目标。BEST 的两边可能来自不同组合，比较环境相同的结果请看对应节点行。空白表示缺测或无匹配项。",
        "",
        "results.csv 保留各组样本，environment.csv 按相同 XML 统计各双机组合的中位数损失，aggregate.csv 给出峰值及其节点、最高组内中位数和低分损失，comparison.csv 列出所有达标 ID，matches.csv 对照实测值和相同分块数的发送队列。ID 与 XML 的映射见仓库 xml/survey-catalog.csv。",
        "",
        "|算子与规模|节点顺序|MiB|目标|S 覆盖|最佳 S 与节点|S 峰值|达标 S|V 覆盖|最佳 V 与节点|V 峰值|V 相对 S (%)|",
        "|---|---|---:|---:|---|---|---:|---|---|---|---:|---:|",
    ]
    for s in sorted(summary, key=lambda x: x["placement"] != "BEST"):
        lines.append(
            "|"
            + "|".join(
                str(s[k]).replace("|", ", ")
                for k in (
                    "group",
                    "placement",
                    "mib",
                    "goal",
                    "S_coverage",
                    "S_placements",
                    "S_best",
                    "S_qualified",
                    "V_coverage",
                    "V_placements",
                    "V_best",
                    "V_vs_S_pct",
                )
            )
            + "|"
        )
    lines += [
        "",
        "## 每份 SyCCL 的最高实测带宽",
        "",
        "单元格依次为有效峰值、最佳组内中位数。粗体表示峰值达到目标，星号表示最佳组内中位数也达标。仅对照的通道数不参与候选排名。缺测用横线表示。",
        "",
        "|编号|原始 XML|范围|4 MiB|16 MiB|64 MiB|256 MiB|1 GiB|2 GiB|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, item in catalog().items():
        if not key.startswith("S"):
            continue
        cells = []
        for r in combined:
            if r["id"] != key:
                continue
            cell = (r["peak"] + "/" + (r["best_median"] or "–")) if r["peak"] else "–"
            if r["meets"] == 1:
                cell = "**" + cell + "**"
            if r["repeated"] == 1:
                cell += " ★"
            cells.append(cell)
        role = excluded(item) or ("候选" if candidate(item) else "仅对照")
        lines.append("|" + "|".join([key, item["name"], role, *cells]) + "|")
    lines += [
        "",
        "## 原 7 份 VeriCCL 调度与达标 SyCCL 的对应关系",
        "",
        "同分块数内，先按发送重合率再按队列一致率排序。下表只看 BEST。缺测、无同分块调度或尚无达标项时，SyCCL 栏留空。",
        "",
        "|规模|MiB|V|节点|V 峰值|达标 S|节点|S 峰值|发送重合率|跨机队列一致率|",
        "|---|---:|---|---|---:|---|---|---:|---:|---:|",
    ]
    for r in matches:
        if r["placement"] == "BEST" and r["kind"] == "nearest_qualified_S":
            lines.append(
                "|"
                + "|".join(
                    str(r[k]).replace("|", ", ")
                    for k in (
                        "group",
                        "mib",
                        "V",
                        "V_at",
                        "V_gbs",
                        "S",
                        "S_at",
                        "S_gbs",
                        "send",
                        "inter_queue",
                    )
                )
                + "|"
            )
    atomic(root / "report.md", lambda f: f.write("\n".join(lines) + "\n"))
    print(root / "report.md", f"complete={done}/{total} failed={failed}")
    return compact
