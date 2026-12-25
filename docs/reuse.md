# 在同一批设备上跨规模、跨消息量复用逐链路校准

## 1　哪些结果可以复用

在线测量的对象是某个方向、某种原语在实际设备上传输一次的开销。拟合使用单步字节数 s，例如一个适用区间内的耗时为 `α + βs`。总消息量 D 决定 XML 的分块、轮数和并发过程。同一个 D 可以产生不同的 s，同一个 s 也可以用在不同 D 下。**D 不参与来源筛选，单步大小和并发状态参与模型适用性检查。**

在 [Repair 控制器](../repair/run.py) 中，`solve`、`all` 和 `select` 追加求解默认启用。每次求解依次进行标称初始合成、核验来源和补测、按目标拓扑重建模型、重新验证、局部修复及原生验收。保留 atom、符号执行、BDD 和局部求解。目标 XML、带宽、轨迹和多轮竞争修正均在当前任务生成。历史参考表只用于选优和独立验收。

[来源筛选](../repair/reuse.py) 限于同一会话、同一部署、相同算子、数据类型、归约方式和缓冲设置的已封存试验。需核对配置、原始输入、模型版本和摘要，以及两侧 XML 和 sidecar。优先检查同规模最近完成的试验，再检查更大规模。优先使用完整覆盖单流的来源，否则取可用单流最多的一份。每个目标只从一份来源提取数据，保留原始测量时间，默认逐段有效期为 24 小时。重复导入不会续期。可直接读取试验目录中的 `model.json`，无需解压探针档案。

## 2　固定单步测点，限制小消息的切分

所有主测和并发向量从 **128 KiB** 开始，每次翻倍。对于本实验的 Simple、float32、单步 cnt=1，`NCCL_BUFFSIZE` 为 B 时，单步上限为 B/2。不同 B 分开校准。下表按 MiB 列出 B，按 KiB 列出测点。

| B | 适用算子 | 单步测点 KiB |
|---:|---|---|
| 1 | AG | 128、256、512 |
| 2 | AG | 128、256、512、1024 |
| 4 | AG、AR | 128、256、512、1024、2048 |
| 8 | AR | 128、256、512、1024、2048、4096 |
| 16 | AR | 128、256、512、1024、2048、4096、8192 |

默认 AG 和 AR 都测 2 MiB。AG 的 1、2 MiB 小缓冲最多只能测 512 KiB、1 MiB。临时增大 B 会改变实际部署条件。独立补测只取包含目标点的连续三个测点。表内各行对六档 D 和两种规模均适用。

4 和 16 MiB 先尝试较少切分，按[候选表](selection.md)保留适用的并行方案。AG 的初始块大小为 D/(rank 数 × k)，AR 为 D/(8k)。下表以 4 MiB 为例。

| 任务 | 初始 k | 每块大小 |
|---|---|---|
| AG 4×8 | 1 | 128 KiB |
| AG 2×8 | 1、2 | 256、128 KiB |
| AR 2×8 或 4×8 | 1、2、4 | 512、256、128 KiB |

k=1 表示每个 AG rank 或每个 AR 分片不再额外切分。k=1 的方案允许 1 个通道。连续细分和重新分区都重新检查 128 KiB 下限。各档总量、切分和步长是二次幂，整块超过上限时分成多个等长步骤。封存前核对实际 XML 与模型的单步覆盖。缺少有效实测曲线的候选无法通过。延迟和并行度的取舍由目标硬件实测决定。

## 3　四机模型如何用于 gpu2 和 gpu3

以 gpu0、gpu1、gpu2、gpu3 顺序部署，每机 8 个 rank。模型先按主机和本地设备号配对，再核对 GPU UUID、PCI 地址、运行库、探针、网络、运行参数和有向边上的共享资源。映射由输入推导。以下仅适用于上述顺序。

| 对象 | 四机 | 双机 |
|---|---|---|
| gpu2 的 8 个 rank | 16–23 | 0–7 |
| gpu3 的 8 个 rank | 24–31 | 8–15 |
| 有向链路 | `link:16:24` | `link:0:8` |
| 反向链路 | `link:24:16` | `link:8:0` |
| 并发向量中的流 | `send:16:24:c3` | `send:0:8:c3` |
| 发送和接收共享资源 | `h2b1-tx`、`h3b1-rx` | `h0b1-tx`、`h1b1-rx` |

反向、rrc、copy、reduce 分别核对。并发向量必须整组保留端点、相对 rank 顺序、原语、通道和资源成员。涉及 gpu0 或 gpu1 的向量整组丢弃。目标最多允许两个通道时，包含 c3 的向量也被排除。用保留的向量重新计算每项资源的实测容量下界。未覆盖的组合按目标候选和预算补测，缺项保留在报告里。

[VeriCCL 复核逻辑](https://github.com/SlienceZDL/VeriCCL/blob/9057c7a4f52636447b4157a0c28da159269f7ba3/vericcl/verification/online/subtopology.py) 在目标设备上抽测每条跨机 send 的最大点、其他原语的代表点，以及每个有向主机对的 128 KiB send。以 `|预测值 − 当前中位数| / 当前中位数` 计算偏差，超过 15% 的点单独重测一次。身份变化或持续偏差会触发重新校准。局部过期或存在尺寸缺口时重新测该组件的完整序列。清理状态或 GPU 释放无法确认时停止。

## 4　现场试跑

仅在 gpu3 的已授权容器内执行。首次部署见[部署页](setup.md)，已部署 `48a4168` 的容器先按[升级页](recovery.md)更新控制端和工作端。使用空闲且已授权的四台机器和新的会话名。以下依次使用四机 16 MiB 与双机 64 MiB，演示同时改变规模和总消息量。

```bash
source /root/repair-a100/Repair/env.sh
A=(--session reuse01 --profile pilot)
"$PY" -m repair.run preflight --nodes 4 &&
"$PY" -m repair.run solve "${A[@]}" --case ag-4x8-16 &&
"$PY" -m repair.run solve "${A[@]}" --case ag-2x8-64
```

AR 使用相同会话及独立的 AR 模型。

```bash
"$PY" -m repair.run solve "${A[@]}" --case ar-4x8-16 &&
"$PY" -m repair.run solve "${A[@]}" --case ar-2x8-64
```

正式实验按[运行页](run.md)另开 `wide` 会话。一次选择同一算子、同一 D 的两种规模时，程序先运行四机。仅双机可用时直接进行双机校准，无需访问其他设备。希望独立冷测时另开一个新会话，并给每条会新建 trial 的命令加 `--fresh-calibration`。该选项不覆盖已封存的 trial。

## 5　核对复用与补测

```bash
"$PY" - <<'PY'
from pathlib import Path
from repair.plan import BASE, read, sha
for op, b in (("ag", 4), ("ar", 16)):
    trial = BASE / "runs/reuse01/cases" / f"{op}-2x8-64" / f"b{b}-k4"
    if not (trial / "pair.json").exists():
        print(op, "no sealed pair")
        continue
    pair = read(trial / "pair.json")
    report = Path(pair["run"]) / "reports/subtopology.json"
    if "reuse" not in pair:
        print(op, "no projection report")
        continue
    if sha(report) != pair["reuse"]["report_sha"]:
        raise ValueError("projection report changed")
    a = read(report)
    print(op, {k: a.get(k) for k in ("status", "source", "services", "required_services",
                                     "concurrent_modes", "payload_bytes", "reason")})
    print("checks", len(a["checks"]), "skipped", a["skipped"][:3])
    if a["status"] == "projected" and a["source"].startswith(op + "-4x8-"):
        if a["ranks"] != {str(i + 16): i for i in range(16)}:
            raise ValueError("unexpected rank mapping")
    print("campaigns", pair["calibration"], "refits", pair["refits"])
PY
```

`projected` 表示通过复核并建立目标模型，实际复用数看 `services / required_services`。`miss` 表示没有可用来源，查看 `reason`、`skipped` 及终端的跳过原因。详细核对同一 run 内的 `reports/per-link-*.json`、`reports/refit-*.json`、两侧的 `coverage` 和 `unmeasured_modes`。来源或回执发生冲突时保留现场记录。只在终端查看和手动复制获准的明文。

双机默认缓冲的全覆盖例子中，冷测单流规划为 AG 144 × 5 = 720 项和 AR 288 × 7 = 2016 项。模拟样本全命中且无重试时，复核分别为 24 和 30 项。这是单流探针任务数。每项包含多次启动，另有并发补测、整轮校准、正确性检查和实机计时。实际耗时、带宽与排序精度需在目标设备验证。
