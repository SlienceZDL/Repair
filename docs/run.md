# 2　试跑、完整实验和验收

全部控制命令在 gpu3 容器内执行。每次新开专用 Bash 后先 `source /root/repair-a100/Repair/env.sh`。`$BASE` 对应 `/root/repair-a100`，`$PY` 为其下的 Python 3.12。用已获准的稳定终端会话运行长任务，确保整个阶段处于授权时间内。不要并发运行两个控制器或与其他 GPU 作业混跑。

## 2.1 试跑一个真实工作负载

先做 [部署和预检](setup.md)。预检只验证运行环境和 MPI 进程位置，pilot 才会使用 GPU、网络和 CPU 求解。以下在独立的 `smoke` 会话对双机 64 MiB AG 执行完整路径，包括逐链路测量、一次修复预算、候选校验、实机带宽和热图。

```bash
source /root/repair-a100/Repair/env.sh
"$PY" -m repair.run plan --profile pilot --case ag-2x8-64
"$PY" -m repair.run all --profile pilot --session smoke --case ag-2x8-64 &&
"$PY" -m repair.plot "$BASE/runs/smoke/热图"
"$PY" -m repair.run status --session smoke --case ag-2x8-64
du -sh "$BASE/runs/smoke"
df -h "$BASE"
```

应看到该组已有 1 个 `pair.json`、`selected`、`timed`、`heat`。用下面命令直接查本机记录。

```bash
cd "$BASE/runs/smoke"
cat cases/ag-2x8-64/b4-k4/pair.json
cat cases/ag-2x8-64/selected/selection.json
cat cases/ag-2x8-64/result.json
cat events/ag-2x8-64/audit.json
head -n 2 热图/2x8-AG.csv
cd "$BASE/Repair"
```

重点核对 `rounds`、`stop`、`failures`、逐次校准的缺项、`changed`、两侧 XML 的 SHA-256、时钟误差和计时波动。试跑质量不合格时不要进入正式批次。首次四机作业建议对 `ar-4x8-64` 重复上述 pilot，另用 `--session smoke4`。试跑不生成正式 24 行表。

## 2.2 选定搜索范围

| profile | 每个 workload 的独立工作流 | 全矩阵 | 用途 |
|---|---:|---:|---|
| pilot | 1 | 不作为正式结果 | 每个算子使用缓冲上限，k=4，最多 1 轮修复 |
| standard | 3 | 72 | 固定 AG 4 MiB、AR 16 MiB，每个 k 都优化，最多 12 轮 |
| wide（默认） | 9 | 216 | 对每个 k 搜索 3 种缓冲配置，最多 12 轮，正式推荐 |

`k` 是初始切分参数，各工作流内部仍有多种计划、channel 和局部调整。`wide` 实验量很大，运行前用 pilot 核实时间、空间和预约窗口。`standard` 缩小了搜索域，保留相同验证和校准要求。不能把不同 profile 拼到同一会话或将试跑结果当正式数据。工作流不会替已失败的试验编造分数。

## 2.3 正式全量运行

四机均可用时，可选择下列一条命令跑完全部阶段。`all` 先遍历完选定范围的全部合成，再逐对校验并比较，冻结赢家后测量带宽、采集热图，最后在全矩阵模式核验并导出。

```bash
source /root/repair-a100/Repair/env.sh
"$PY" -m repair.run all --profile wide --session main &&
"$PY" -m repair.plot "$BASE/runs/main/热图"
```

也可以按以下阶段拆开。**这两种方式任选一种**。按阶段操作时先检查每条的退出状态，确认成功后再进入下一步。

```bash
source /root/repair-a100/Repair/env.sh
A=(--profile wide --session main)
"$PY" -m repair.run solve  "${A[@]}" &&
"$PY" -m repair.run select "${A[@]}" &&
"$PY" -m repair.run bench  "${A[@]}" &&
"$PY" -m repair.run heat   "${A[@]}" &&
"$PY" -m repair.run export "${A[@]}" &&
"$PY" -m repair.plot "$BASE/runs/main/热图"
```

若先只有 gpu1 和 gpu2 可用，优先分批完成合成，等四机可用后完成其余合成，再开始正式实验。不要提前启动依赖 gpu0 或 gpu3 GPU 的作业。

```bash
source /root/repair-a100/Repair/env.sh
A=(--profile wide --session main)
"$PY" -m repair.run solve "${A[@]}" --nodes 2
# 完成四机部署和预检后
"$PY" -m repair.run solve "${A[@]}" --nodes 4
"$PY" -m repair.run status --session main
# 确认每项都有 9 个完整 pair。再执行下列命令
"$PY" -m repair.run select "${A[@]}" &&
"$PY" -m repair.run bench  "${A[@]}" &&
"$PY" -m repair.run heat   "${A[@]}" &&
"$PY" -m repair.run export "${A[@]}" &&
"$PY" -m repair.plot "$BASE/runs/main/热图"
```

`solve`、`select`、`bench`、`heat` 可分别带 `--nodes 2`、`--nodes 4` 或一个或多个 `--case`。比如 `--case ag-2x8-64 --case ar-2x8-64`。所有子集完成后统一运行 `export`，此命令不接受子集。只指定非 64 MiB 的 case 时没有热图任务。长任务进度可另开终端，只读查看 `cat /root/repair-a100/in-progress.json`，或对当前 `.../examples/solve/output/s*/events.jsonl` 使用 `tail -n 5`。`status` 和其他编排命令共用控制锁，在两个阶段之间使用。

### 各阶段应产生什么

1. `solve` 按 `cases/<工作负载>/b<缓冲MiB>-k<切分>/` 写入四份 `input/*.json` 和原工作流的 `examples/solve/output/<run_id>/`。读取输出下的 `reports/before-tuning.json`、`best/accepted.json`、`reports/per-link-*.json`、`reports/calibration-resource-state.json`，再回验两份 XML 和 sidecar。成功才写 `pair.json`，同目录有 `model.json` 及两份原样的 XML 和 sidecar。`pair.json.run` 指向本次生效的原始工作流目录。
2. `select` 先给各试验的两侧分别跑 `-c 1`，再交错运行 3 轮 `-w 5 -n 10 -c 0`。独立比较各 Final 的 in-place algbw 中位数，冻结 `selected/`。`selection.json.controls` 包含各 Initial 的同条件对照，`below_best_initial=true` 表示当前最快 Final 依旧输给了某份 Initial。保留该警告，不能把 Initial 改名为 Final。
3. `bench` 只用冻结的配对，重新验证两侧，并分别获得 3 个独立计时样本。`formal/check/` 和 `formal/0..2/` 是核验与计时证据，`result.json` 记录原始值、最小值、最大值、中位数和总体标准差除以均值的 CV。看见回退、明显漂移或 CV 超过 5% 时检查现场，保留原记录，用独立会话复跑，报告两次结果，避免择优删样本。
4. `heat` 在同一对 64 MiB XML 上分别调用原生插桩。`events/<工作负载>/` 中保留每次完整调用和模型事件，`audit.json` 给出两侧五个时长、入选重复编号、最大时钟不确定度、跨节点短区间数量、共同色标和 CSV 哈希。
5. `export` 重新解析选优、正确性检查和正式计时的 stdout，核对 24 对证据、所有 rank、4 张网格和轨迹绑定，输出带宽表和 48 行的 `selection.csv`。`repair.plot` 单独渲染四张 PDF，可重复执行，无需再次测量。

## 2.4 查看实际缓冲和计时命令

```bash
source /root/repair-a100/Repair/env.sh
D="$BASE/runs/main"
cat "$D/修复/修复前后algbw.csv"
cat "$D/selection.csv"
C="$D/cases/ag-2x8-64"
cat "$C/selected/selection.json"
sha256sum "$C/selected/"*.xml
find "$C/formal/0" -name '*.txt' -exec tail -n 8 {} \;
```

要单独核对某次调用，读取对应目录下 `result.json` 的 `token`。同名 `<token>.json` 保存 MPI 启动参数，`<token>.ranks` 保存 rankfile，`<token>.txt` 是原始输出。每个参与容器的 `$BASE/logs/<token>-<全局rank>.log` 记录 NCCL 初始化及校验时的分派。日志只在授权容器内查看。`rank.py` 在 exec 前设定环境，单独复制 MPI 命令并脱离原环境不能完整复现。

## 2.5 绘图与明文核对

默认在 gpu3 的私有目录直接生成 PDF。已获得许可的两份 Times New Roman 字体可放在私有目录，常规和粗体分别名为 `labels.ttf`、`labels-bold.ttf`。没有授权字体时，脚本尝试系统已有字体，否则使用随 matplotlib 提供的 STIXGeneral 并提示。精确复刻需使用与参考图相同的字体文件和 matplotlib 3.11.2。不得把字体提交到公共仓库。

```bash
source /root/repair-a100/Repair/env.sh
D="$BASE/runs/main"
"$PY" -m repair.plot "$D/热图"
# 已有授权字体时可改用
"$PY" -m repair.plot "$D/热图" --fonts "$BASE/fonts"
wc -l "$D/修复/修复前后algbw.csv" "$D/selection.csv" "$D/热图/"*.csv
find "$D/热图" -name '*.pdf' -size +0 -print
```

带宽文件连表头为 25 行，选择表为 49 行。热图文件行数等于 `1 + 240 × 有向链路数`。应有 4 个非空 PDF。检查标题、两侧独立结束线、Rank 顺序、Intra 与 Inter 分隔、统一色标及右侧留白。仅对明文获准复制时，使用以下可选步骤。

```bash
file="$D/热图/2x8-AG.csv"
"$PY" -m repair.plain "$file"
"$PY" -m repair.plain "$file" --page 1 --rows 100
```

第一条输出总行数、页数和规范化 SHA-256。第二条只在交互终端显示指定页。逐页调整页码，仅人工复制获准的 CSV 文本行到本地同名文件。不要复制状态行、提示符、换行折叠符或敏感日志。固定 `--rows`，按顺序拼接，表头只出现一次。若仅需查看结果，保留现场 PDF 即可。严禁以文件、二进制编码、代理服务或脚本上传方式绕过限制。

在**另一台允许接收上述手工明文的本地电脑**上，可以从本仓库根目录运行以下命令，完全不需要服务器凭据或 VeriCCL 私有代码。核对时忽略行末空格与 CRLF/LF 差异。以目标端显示的实际摘要替换 `HASH`，每个文件单独核对。若摘要不一致，按页核查错误后重试。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install matplotlib==3.11.2
.venv/bin/python -m repair.plain ./热图/2x8-AG.csv --check HASH
.venv/bin/python -m repair.plot ./热图 --fonts ./fonts
```

## 2.6 中断与恢复

| 现象 | 应检查的证据与处理 |
|---|---|
| 身份、密钥、端口、MPI 预检失败 | 暂停启动。核对已获准容器的管理地址、可信主机密钥、端口 17997、固定目录和 MPI 路径。39517 被占用时等待已有任务结束或安排独占窗口。不要清空 known_hosts |
| 设备繁忙、GPU UUID 变化、空间不足 | 核对可见设备、预约、容器私有空间，停止新任务。等待恢复或在新环境新建会话。不要关闭他人进程、扩大配额或自行释放他人文件 |
| 校准无效或 `no_qualified_baseline` | 查 `events.jsonl`、`reports/per-link-*.json` 中 `missing`、`missing_modes` 和 `issues`，核对 IB 设备、GID、样本噪声、预算和端点。不能拿标称模型、旧模型或兄弟链路填补直接服务 |
| MSCCL 没有命中或出现 #wrong | 核对实际库、`NCCL_BUFFSIZE`、XML 数量、大小区间、rank 顺序、`MSCCL_XML_FILES` 及每个 rank 的 DEBUG 日志。不要接受只打印 parsed、Socket 回退或少 rank 的结果 |
| 热图采集失败 | 查看对应 `events/.../examples/heat/output/` 的 trace 报告、原始记录、同步范围、容量、重复与丢失情况。核对 CUDA 路径和插桩构建。不能用带宽倒推单步或将丢失样本补零 |
| 某次求解太慢或预算到期 | 先定位卡在标称合成、精确事件回放、在线测量还是局部求解。优先选择更长窗口和已批准的 CPU 加速。若改为 standard，另开会话并按缩小后的范围报告 |
| shell 退出或执行失败 | 先记录错误与 `in-progress.json`。在各参与容器中只读核对本次 MPI、探针、native、nccl-tests 的进程与 GPU 释放情况。核对原生任务回执、`jobs` 与校准清理状态，不确定时不要重启 |

每次调用有独立编号。已完整封存的配对和计时回执可以复用，未封存的求解使用新的 run_id 重新开始。中断时可能保留 `in-progress.json`。只有确认本次进程已退出、所有使用的 GPU 已释放、没有未完成的远端操作且故障原因已解决后，才在 gpu3 把这个标记改名留证。此命令不会清除 VeriCCL 的所有权状态，也不会终止进程。

```bash
source /root/repair-a100/Repair/env.sh
cat "$BASE/in-progress.json"
# 确认上文全部条件成立后执行
mv -n "$BASE/in-progress.json" "$BASE/interrupted-$(date +%s).json"
"$PY" -m repair.run preflight --nodes 2
```

按实际规模替换 `--nodes`，使用原 session、profile、case 重跑失败阶段。环境或代码已变、样本疑似受干扰、数据校验冲突时，保留原证据，使用新会话完整重做受影响的实验。遇到清理状态不明或活动所有权记录，先联系该环境管理员，禁止强制清除锁、注册表和运行目录。
