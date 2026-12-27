"""Rank directly measured IP peaks. Always preserve their paired out-of-place readings."""

from collections import defaultdict
from math import log
from statistics import median

from . import rail, targets
from .latency_data import release
from .plan import SIZES
from .survey_data import REPEATS, atomic, buffer, save
from .survey_report import status
from .survey_run import sizes_for


def points(items, data, cfg, goals):
    for (ident, code), rows in sorted(data.items()):
        r = items[ident]
        group = r["group"]
        state = status(r, rows)
        good = [row for row in rows if row["status"] == "OK" and int(row["round"]) > 0]
        for mib in sizes_for(cfg, SIZES):
            key = f"{group}-{mib}"
            s, v = goals[key]
            bw = [float(x[f"bw{mib}"]) for x in good]
            oop = [float(x[f"oop{mib}"]) for x in good]
            valid = state == "OK" and len(good) == REPEATS
            best = bw.index(max(bw)) if valid else None
            yield {
                "group": group,
                "placement": code,
                "mib": mib,
                "buffer": buffer(group, cfg["buffers"]),
                "id": ident,
                "name": r["name"],
                "sha256": r["sha256"],
                "status": state,
                "failures": sum(x["status"] != "OK" for x in rows),
                "ip_samples": "|".join(map(str, bw)),
                "oop_samples": "|".join(map(str, oop)),
                "ip_peak": bw[best] if valid else "",
                "ip_median": median(bw) if valid else "",
                "peak_round": best + 1 if valid else "",
                "oop_at_peak": oop[best] if valid else "",
                "oop_median": median(oop) if valid else "",
                "ip_to_nccl_proxy": round(bw[best] / oop[best], 5) if valid else "",
                "SyCCL": s,
                "VeriCCL": v,
                "meets_S": int(bw[best] >= s) if valid else "",
                "meets_V": int(bw[best] >= v) if valid else "",
                "median_meets_V": int(median(bw) >= v) if valid else "",
            }


def monotone(pool):
    """Maximize number of V goals met, then S goals, then geometric mean.

    For a fixed endpoint all future feasibility depends solely on its peak.
    Keeping its best prefix is therefore sufficient.
    """
    states = [((0, 0, 0.0), [])]
    for m in SIZES:
        following = []
        for row in pool.get(m, []):
            valid = [
                (score, seq)
                for score, seq in states
                if not seq or seq[-1]["ip_peak"] < row["ip_peak"]
            ]
            if valid:
                (x, y, z), seq = max(valid, key=lambda pair: pair[0])
                following.append(
                    ((x + row["meets_V"], y + row["meets_S"], z + log(row["ip_peak"])), seq + [row])
                )
        states = following
    return max(states, key=lambda pair: pair[0])[1] if states else []


def report(root, cfg, data):
    items, ledger, roles, _ = release()
    sy = rail.references()["SyCCL"]
    v = targets.extract(targets.BUNDLED.read_text())
    goals = {k: (float(sy[k]), float(v[k])) for k in v}
    rows = list(points(items, data, cfg, goals))
    if not rows:
        print("No launches yet")
        return
    save(root / "points.csv", rows)
    full = {(r["id"], r["placement"], r["mib"]): r for r in rows if r["status"] == "OK"}
    sizes = sizes_for(cfg, SIZES)
    sections = sorted({(r["group"], r["placement"]) for r in rows})
    winners = []
    pairs = []
    lines = [
        "# 调度复测",
        "",
        f"单尺寸独立测量 {sizes[0]} MiB。"
        if len(sizes) == 1
        else "按 2 倍递增扫描，汇总六个目标尺寸。",
        "",
        "同一 XML、节点顺序和缓冲区的五次有效计时取最高 in-place algbw，单位为 GB/s。表中 NCCL 近似值取同一轮 out-of-place algbw。每次原始读数、重试和中位数见 points.csv 与 launches.csv。",
        "",
        "主表按实测峰值排序。所有选择均限定同一组节点和同一缓冲设置。全尺寸扫描另在 winners.csv 中保存可行的严格递增序列，先最大化达到 VeriCCL 参考值的尺寸数，再比较达到 SyCCL 参考值的尺寸数和六档几何平均带宽。",
    ]
    for g, code in sections:
        scope = [i for i, r in items.items() if r["group"] == g]
        b = buffer(g, cfg["buffers"])
        count = sum((i, code, sizes[0]) in full for i in scope)
        lines += [
            "",
            f"## {g} · 节点顺序 {code} · 缓冲 {b} MiB",
            "",
            f"该组完整测得 {count}/{len(scope)} 份 XML（含对照）。以下结果仅覆盖已完成部分。",
            "",
            "| MiB | VeriCCL XML | 峰值 | 中位数 | 同轮 NCCL 近似值 | 同场 SyCCL 峰值 | 历史 S / V |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
        pool = defaultdict(list)
        for m in sizes:
            candidates = [full[i, code, m] for i in scope if (i, code, m) in full]
            pool[m] = [r for r in candidates if r["id"].startswith("V")]
            measured = max(
                (r["ip_peak"] for r in candidates if r["id"].startswith("S")), default="—"
            )
            if pool[m]:
                win = max(pool[m], key=lambda r: (r["ip_peak"], r["ip_median"], r["id"]))
                winners.append(dict(selection="peak", **win))
                lines.append(
                    f"| {m} | {win['name']} | {win['ip_peak']:.2f} | {win['ip_median']:.2f} | {win['oop_at_peak']:.2f} | {measured} | {win['SyCCL']:.2f} / {win['VeriCCL']:.2f} |"
                )
        chain = monotone(pool) if sizes == SIZES else []
        if chain:
            winners.extend(dict(selection="monotone", **r) for r in chain)
        elif sizes == SIZES:
            lines += ["", "当前没有六档严格递增的有效序列。"]
        for trial in ledger:
            if not trial["case"].startswith(g + "-"):
                continue
            for m in sizes:
                a, f = (full.get((trial[k], code, m)) for k in ("initial", "final"))
                if not a or not f:
                    continue
                pairs.append(
                    {
                        "placement": code,
                        "buffer": b,
                        "mib": m,
                        "job": trial["job"],
                        "initial": a["id"],
                        "final": f["id"],
                        "adopted": trial["adopted"],
                        "initial_peak": a["ip_peak"],
                        "final_peak": f["ip_peak"],
                        "peak_ratio": round(f["ip_peak"] / a["ip_peak"], 6),
                        "median_ratio": round(f["ip_median"] / a["ip_median"], 6),
                    }
                )
    for row in winners:
        origins = roles[row["id"]]
        job, side = min(
            origins,
            key=lambda p: (
                p[0].split("_")[0] != f"{row['group']}-{row['mib']}",
                p[1] != "final",
                p[0],
            ),
        )
        row.update(job=job, side=side)
    if winners:
        save(root / "winners.csv", winners)
    if pairs:
        save(root / "pairs.csv", pairs)
    lines += [
        "",
        "pairs.csv 仅比较同一求解任务的两端。adopted=0 时两端是同一份 XML，共用实测值。所有比值都按同节点、同尺寸、同缓冲区计算。初筛峰值需用独立会话复测。",
        "",
    ]
    atomic(root / "report.md", lambda f: f.write("\n".join(lines)))
    print(root / "report.md")
