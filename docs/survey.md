# 在四台 A100 上逐份复测 SyCCL 和 VeriCCL

先跑 `focus`，可以用 6 页终端文本回答最紧迫的问题，即原来 7 份 VeriCCL 对应的 SyCCL 是否真的在同尺寸达标。随后在同一会话跑 `all`，补齐其余 VeriCCL。两步共用已通过检查的记录。也可以直接运行 `all`。两套 XML 实测相互独立，结构相似度只在汇总时使用。

## 1　判定和范围

**主指标为有效峰值**。固定 XML、算子、规模、消息尺寸和缓冲后，在所有获准且空闲的节点组合和正式计时中取最高的 in-place algbw。每次正式值都是 nccl-tests 对 20 次迭代的报告值，单位 GB/s。保留所有高低分，不做离群值裁剪，不用其他组合的低分下调峰值。

- **峰值达标**要求有效峰值大于等于 [A100-Algbw.md](../references/A100-Algbw.md) 同一格的 SyCCL 值。两家用同一目标，按 nccl-tests 打印精度直接比较，不放宽 5%。另报**重复达标**，即至少一个组合的 5 次中位数达到该值。仅一次高分也记录为峰值达标。
- **节点影响**用同一 XML 在每一组的中位数与该 XML 的最佳组内中位数比较。`BEST` 比较双方分别达到的上限，可能来自不同机器。要比较同一环境，查同一个节点顺序的两行。两者分开解释。
- **覆盖**按 XML × 节点顺序统计。未测齐时标明当前峰值和完成度。未测和失败保持空白。多个尺寸的峰值可以属于不同 XML、不同组合，不强制曲线单调，也不用前后修复倍数筛选。不重合成、不改 XML、不用旧测量或照片填补空值。
- **安全边界**仅在已授权且由用户自行登录的现有容器中运行。容器外限 `nvidia-smi` 等低权限只读操作。仅 gpu3 经核实的容器入口向工作端单向分发。禁止从现场向外传文件、推送 Git、上传日志、编码导出、改变宿主或其他容器配置、停止其他任务。只通过终端人工复制获准的结果文本。

### 输入清单

[XML 索引](../xml/survey-catalog.csv)按完整 SHA-256 去重，记录短 ID、文件名、来源、别名、Initial/Final 身份、通道、分块和每卡最大 TB 数。`unchanged` 表示该次求解未采纳变更，同一内容在其他任务可以有别的身份。正式修复关系仍查 [pairs.csv](../xml/pairs.csv) 和 [rail-jobs.csv](../xml/rail-jobs.csv)。

| 范围 | 可测 SyCCL | 可测 VeriCCL | 跳过 S / V | 默认节点组合 | XML × 组合 |
|---|---:|---:|---:|---:|---:|
| AG 2×8 | 9 | 26 | 0 / 2 | 6 | 210 |
| AR 2×8 | 6 | 67 | 4 / 2 | 6 | 438 |
| AG 4×8 | 9 | 35 | 0 / 2 | 1 | 44 |
| AR 4×8 | 7 | 60 | 8 / 0 | 1 | 67 |
| 合计 | 31 | 188 | 12 / 6 | | 759 |

- [SyCCL 包](../xml/syccl-survey.zip)包括 [test/SyCCL](https://github.com/SlienceZDL/test/tree/0bfd2ca3ae7a5e37e77cb30b03d6cfdf8142de66/SyCCL) 的 8 份 AR 和既往 `SyCCL-ablation/xml` 的 18 份 AG、18 份 AR。`S003` 有两个同内容文件名，共 43 个独立内容。未纳入消融目录中已知错误的旧转换器输出。原照片无法单独证明 XML 的哈希，现场按实际加载的 XML 重新建立对应关系。
- VeriCCL 取 [原包](../xml/vericcl-pairs.zip) 136 份和 [新包](../xml/vericcl-rail.zip) 64 份的并集，6 份相同，得到 194 份。包含单独可运行但没有可运行修复搭档的 XML。
- 任一 rank 超过 108 个 TB 标 `SKIP_TB`。FP32 元素数不能被 `nchunksperloop` 整除标 `SKIP_FP32`。两者重叠时同时标注。N=192 的两份 AR 在六档均不整除。跳过的 18 份均在清单和结果中占行。S006、S007 分别为 3、6 通道，仅测作参考，`meets` 记录其是否达到目标。`qualified`、`repeated` 和正式排名只接受 1、2、4、8 通道。

## 2　部署

1. 先核对 [现场约束](nic.md#site-check) 和 [各容器设置](setup.md)。脚本使用逻辑名 gpu0 至 gpu3。如果现场叫 f0 至 f3，在授权容器确认身份后分别映射到 gpu0 至 gpu3，沿用部署的 `identity` 和私有 `hosts.json`。不要按机器名字猜地址。gpu3 负责控制，即使所测的两台都不含 gpu3，也要保留它的控制端授权和连接。
2. 已安装按 [配对指南第 2 节](nic.md#update-kit) 在 gpu3 更新到 `nicusage-backup` 并刷新清单。首次部署按 [第 3 节](nic.md#new-install) 和 [setup.md 第 1.1 至 1.4 节](setup.md) 安装。这里仅复用部署与工具栈，忽略旧指南中双机固定 gpu2、gpu3 的选机规则。跳过 `repair.nic prepare`、校准、配对筛选、旧 smoke 和热图流程。
3. 在 gpu3 专用 Bash 执行以下命令。`plan` 核对三个压缩包、SHA-256、XML 头、每卡 TB、六档覆盖以及参考表。只读输入，不解压到实验目录。

```bash
source /root/repair-a100/Repair/env.sh
(cd xml && sha256sum -c SHA256SUMS)
"$PY" -m repair.survey plan --buffers cap
```

4. [第 4.2 节](nic.md) 的同步操作每台工作端只选一种。以下示例覆盖三台均获准且已有同一原生栈的情况。按需只刷新本次会用的工作端。工作端只有身份标记且没有任何安装时，改用第二种。切勿覆盖已有安装。

```bash
# 已安装的工作端
"$PY" -m repair.site refresh gpu0
"$PY" -m repair.site refresh gpu1
"$PY" -m repair.site refresh gpu2
```

```bash
# 仅用于三台均是全新工作端的情况
"$PY" -m repair.site stage gpu0 gpu1 gpu2
```

## 3　按空闲窗口测量

`--available` 填本轮已获授权、已同步并允许探测的机器编号。脚本检查其中每台的 8 张 GPU、可见计算进程、拓扑、四条 RoCE 链路、驱动、二进制、MPI 实际 rank 位置。排队时检测到忙机便将涉及该机的组合延至下次调用。空闲检测不授予资源使用权。每次发起 mpirun 前再次检查空闲状态，发现冲突即停。每个时刻只跑一个 MPI 作业，避免同时运行两个双机作业引入交换网络竞争。

**推荐首轮**。只在 gpu3 启动。示例假定先有 f0 和 f1 空闲。首条试跑一份 SyCCL 的一次完整测量，成功后计入本会话。`--limit` 的单位是 XML 与节点组合，每个组合包含一次检查和 5 次独立计时。

```bash
source /root/repair-a100/Repair/env.sh
SESSION=pair01
RUN="$BASE/runs/survey-$SESSION"
survey_run() { "$PY" -m repair.survey run --session "$SESSION" --buffers cap "$@"; }

survey_run --available 01 --groups ag-2x8 --family syccl --limit 1
head -n 18 "$RUN/report.md"
du -sh "$RUN"
```

**优先对照原 7 份**。以下按实际空闲窗口选用，无需先等四机同时空闲。`focus` 覆盖所有 SyCCL 和原 7 份 VeriCCL，共 128 个可运行组合。已完成的部分自动跳过。

```bash
survey_run --available 01 --family focus
survey_run --available 23 --family focus
survey_run --available 0123 --family focus
```

**补全全部 XML**。这一步取消候选子集限制。可以按下面第一条在四机空闲时一次运行，也可在不同窗口反复用其他命令补齐。不要并发运行。

```bash
survey_run --available 0123
# 分窗口示例
survey_run --available 02
survey_run --available 13
survey_run --available 03
survey_run --available 12
survey_run --available 01
survey_run --available 23
survey_run --available 0123 --groups ag-4x8 ar-4x8
```

- 双机六组为 `01 23 02 13 03 12`。例如 `--available 013` 自动选 01、03、13。双机中第一台承担 rank 0–7，第二台承担 8–15，GPU 顺序保持 0–7。四机 `0123` 各连续 8 个 rank。未列出的机器不参加计算。控制端可在其他授权任务占用其 GPU 时控制不含它的组合。
- 想区分 f1+f0 和 f0+f1，使用独立会话 `"$PY" -m repair.survey run --session order01 --available 0123 --buffers cap --both`。双机同时测正反 12 个顺序，四机仍测一次，共 1,407 个组合。后续续跑也要带 `--both`。默认模式下 `--available 10` 与 `01` 指同一对。
- `--buffers cap` 固定 AG 4 MiB，AR 16 MiB。要比较全统一档，单独运行 `"$PY" -m repair.survey run --session b04 --available 0123 --buffers 4` 或 `"$PY" -m repair.survey run --session b16 --available 0123 --buffers 16`。每个会话独立报告，禁止跨档合并峰值。
- 默认完整一轮共 759 次校验、3,795 次正式 mpirun。每次同时扫过 4 MiB 至 2 GiB 的 10 个二倍档。报告取 4、16、64、256、1024、2048 MiB，共 4,554 个 XML × 节点组合 × 尺寸点，22,770 个正式带宽样本。中间四档保留在原始 CSV。不同组合按固定种子打乱 XML 顺序，不按已测分数提前停止。

## 4　如何确认一次结果有效

程序固定 Open MPI 4.1.5、CUDA 12.4、项目内 MSCCL、FP32、每 rank 一卡、管理网 bond0、数据网 mlx5_bond_1 至 4 和 GID 3。`NCCL_BUFFSIZE` 传字节数。每个 rank 只装载一份 XML，核对内容摘要和设备顺序。每个作业的 XML 是从输入包临时分发的只读实验输入，完成后清理，原包不变。

1. `-b 4194304 -e 2147483648 -f 2 -d float -g 1`，AR 另加 `-o sum`。校验用 `-w 2 -n 3 -c 1`。对所有尺寸检查数值错误为 0，逐 rank 核对 MSCCL/Simple 每个尺寸 5 次命中，包括预调用、3 次计时和一次校验。常规 out-of-place 允许 Ring。校验作业任何值都不进入峰值。
2. 通过后用相同配置执行 5 次 `-w 10 -n 20 -c 0`。每次启动都检查 XML 加载、缓冲、rank、网卡和 INFO 回执。逐调用 TRACE 证据来自前置校验作业，计时阶段关闭 TRACE 以减少扰动。脚本核对十行完整性、类型、元素数、检查状态、带宽与耗时换算，取 in-place 三列 time、algbw、busbw。AG 的显示尺寸为总输出，单 rank 输入是显示尺寸除以 rank 数。
3. 单卡 TB 超限或不整除在启动前跳过。缺少任一 rank 回执、NCCL 告警、错误输出或 MPI 异常都会使该次作业无效。`launches.csv` 记录状态和原始输出摘要，原始终端输出和 TRACE 不落盘。脚本不更改原有配对实验的计分规则。

## 5　恢复、复核和读取报告

```bash
"$PY" -m repair.survey report --session "$SESSION"
cat "$RUN/report.md"
du -sh "$RUN"
```

只在作业结束后读汇总。每次启动结果同步写入 `launches.csv`，正常结束时刷新报告。重新进入 Bash 时重做第 3 节的 `source`、会话变量和函数定义。重复同一命令续跑，保留已完成的计时，忙机和未启动的点可补测。代码、已登记机器及缓冲配置需一致。换机、重启或更换二进制后新建会话。

如果 MPI 失败或异常中断，先在已授权容器中确认作业退出、所涉 GPU 空闲。不要终止其他任务。仅当 `$BASE/survey-active.csv` 存在且会话相符时执行 `recover`。它核实节点并仅清理对应临时输入，不会杀进程。首次报错后先检查本地控制台。再次运行默认略过已记为失败的点，排除原因后用 `--retry-failed` 补测，保留原失败记录。

```bash
if test -e "$BASE/survey-active.csv"; then
    "$PY" -m repair.survey recover --session "$SESSION"
fi
"$PY" -m repair.survey report --session "$SESSION"
grep 'ERROR_' "$RUN/return.csv" | head
# 确认本轮允许使用哪些机器后调整编号
survey_run --available 0123 --retry-failed
```

实验记录仅含 Markdown 与 CSV。输入代码、压缩包、部署清单和测试程序沿用容器中的安装。不会保存每次运行的日志目录。默认全量的模拟记录约 4 MB，实际大小随失败重试和并列项变化。既有部署的磁盘安全余量检查仍生效。

| 文件 | 需要看的内容 |
|---|---|
| `report.md` | 总覆盖、每档最佳 S/V 与节点、每份 SyCCL 的峰值和最佳组内中位数、7 份 VeriCCL 对照 |
| `config.csv`、`hosts.csv` | 会话与程序版本，节点身份和硬件环境摘要。保留在现场 |
| `launches.csv` | 每次启动的时间、节点顺序、摘要、缓冲、状态和十档实测数据。轮次 0 为校验，1–5 为正式值 |
| `results.csv` | 逐 XML、逐组合和尺寸的 5 个正式值、中位数、峰值、首个峰值轮次、最小值和中位绝对偏差占比 |
| `aggregate.csv` | 每个 XML 每个尺寸的最高值及所在组合、最佳组内中位数、跨组表现、覆盖、达标与重复达标。`loss_pct` 为最佳和最差组内中位数之差占最佳值的百分比 |
| `environment.csv` | 仅对全部双机组合测齐的同一批候选，按算子、尺寸、家族分别计算每个组合相对各自最佳中位数的损失，再取 XML 间中位数。`matched_xml=0` 时留空。可用于寻找普遍低分的组合，无法单独判定硬件故障原因 |
| `comparison.csv` | 各档两家最高峰值、所在组合、所有达标及重复达标 ID。`V_vs_S_pct` 为 (V / S − 1) × 100 |
| `matches.csv` | 每份 SyCCL 最近的同分块 VeriCCL、原 7 份的同分块对照，以及最近的达标 SyCCL。`original_match=1` 标明原高相似规则命中 |
| `return.csv` | 短 ID、节点顺序、档位、状态、六档峰值与中位数。通过下一节的 `show` 从终端复制 |

### 七份调度的判读

| VeriCCL ID | XML | 原高相似 SyCCL ID |
|---|---|---|
| V020 | vericcl-ag-2x8-7.xml | S009、S012、S015 |
| V142 | vericcl-ag-2x8-28.xml | S010、S013 |
| V153 | vericcl-ag-4x8-33.xml | S018、S021、S024 |
| V155 | vericcl-ag-4x8-35.xml | S019、S022 |
| V178 | vericcl-ar-2x8-69.xml | S003 |
| V184 | vericcl-ar-4x8-50.xml | S004 |
| V189 | vericcl-ar-4x8-55.xml | S005 |

在 `matches.csv` 中筛选 `kind=seven_same_chunks`、`original_match=1`、`S_qualified=1` 即可查到原对应关系中哪些 SyCCL 真正达标。对同一节点顺序的 `V_gbs` 与 `S_gbs` 做直接比较。`nearest_qualified_S` 只表示同分块中最接近的达标项，可能与原对照不同。例如 V178 对 S003 的跨机发送队列完全一致，加入 S028 后，S028 的全部发送重合率更高，但跨机队列不同。必须逐项看实测结果。

[结构对照表](../xml/survey-queues.csv)按同算子、同规模、同分块数比较。将 AG 的原地输入换算到输出偏移，暂存区按数据来源还原逻辑块。发送重合率比较源、目的、通道、偏移的多重集，队列一致率比较每条有向通道上的全部偏移序列，详见[计算方法](rail.md)。S029 在可运行的 VeriCCL 中没有相同分块数，仍然独立计时。原始 7 份的结构关系不等于性能命中。

## 6　只回传获准的终端文本

优先回传 `focus`。默认六组时，双机 AG、AR 各 2 页，四机 AG、AR 各 1 页。直接选中从 `survey-v1,` 开始到 `END,` 结束的整页，分消息粘贴到对话中。保留每页头尾。每格为 `有效峰值/五次中位数`，单位 GB/s。未完成时仅有峰值或为空。`PENDING`、`PARTIAL_n`、`ERROR_*`、`SKIP_*` 都应保留。

```bash
for group in ag-2x8 ar-2x8 ag-4x8 ar-4x8; do
    "$PY" -m repair.survey show --session "$SESSION" --group "$group" --family focus
done
```

全部 XML 测完后，去掉 `--family focus`。可按组或单个组合分页复制。每页最多 40 行，头部最后两项为页码和总页数。同一组的多页应在同一批数据上生成。数据增加后重新打印该组。

```bash
"$PY" -m repair.survey show --session "$SESSION" --group ar-2x8 --page 1
"$PY" -m repair.survey show --session "$SESSION" --group ag-2x8 --placement 01
```

接收端可在同一版本的仓库根目录执行 `python3.12 -m repair.survey verify`，粘贴同一会话的完整页组后按 Ctrl+D。校验会发现缺页、混用版本、ID 错位、重复页和文本变化。页面摘要用于核对转录完整性。报告只含短 ID、逻辑节点编号及实验结果，不需要提供 IP、GPU UUID、主机日志或任何现场文件。
