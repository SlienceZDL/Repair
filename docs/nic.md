# 在 A100 容器内测试 VeriCCL 分尺寸修复对

要在全部空闲双机组合上逐份实测两家的 XML，使用[跨节点复测指南](survey.md)。该实验独立保存结果。

gpu3 负责分发、启动 MPI、汇总带宽和采集轨迹。先完成第 1 节。已有 Repair 部署走第 2 节，新部署走第 3 节。两条路径在第 4 节汇合。推荐用第 5 节先完成双机，再完成四机。要降低筛选开销，参见[第 4.1 节的提前停止选项](#early-stop)。

配对实验合并两批 VeriCCL 求解，按 XML 内容去重，保留同次求解中确实采纳且两端均满足单卡 TB 限制的修复。共 **178 份可配对 XML、115 份不同 Final、284 个有向对**。文件号沿用发布编号，允许有空缺。要比较同尺寸下 Initial 或 Final 能否达到 SyCCL，改用[单份调度实验](rail.md)，其候选范围和验收规则不同。

| 算子与规模 | 4 MiB | 16 MiB | 64 MiB | 256 MiB | 1 GiB | 2 GiB | 合并去重对数 | 不同 Final | 不同 XML |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AG 2×8 | 31 | 31 | 24 | 16 | 27 | 34 | 63 | 20 | 25 |
| AG 4×8 | 34 | 35 | 37 | 31 | 41 | 43 | 70 | 26 | 34 |
| AR 2×8 | 52 | 49 | 43 | 44 | 44 | 44 | 78 | 36 | 62 |
| AR 4×8 | 56 | 50 | 54 | 53 | 50 | 43 | 73 | 33 | 57 |

六个尺寸列按**合成时的尺寸**统计各自不同的有向对。同一对可在多档出现。合成尺寸与测试尺寸可以不同。默认对每组全部 XML 跑六档，开启提前停止后按需测试。

## 适用边界与证据

- [原包](../xml/vericcl-pairs.zip)、[原配对记录](../xml/pairs.csv) 和[新包](../xml/vericcl-rail.zip)、[新求解记录](../xml/rail-jobs.csv) 都来自四台开发机，采用 A100 标称拓扑，关闭在线校准。配对中两端通过 VeriCCL 验证，Final 在原求解条件下的模型耗时更短。详见[新合成方法](rail.md)及[原合成方法](../synthesis/README.md)。
- 旧包有 6 份单卡 128 TB 的 XML，AG 2×8 的 13、20 号，AG 4×8 的 14、22 号，AR 2×8 的 34、46 号。程序连同涉及的配对一起跳过。使用 `prepare` 解包，勿手工批跑原 ZIP。每次启动前按各 rank 的实际 `<tb>` 数和连续编号复核，上限 108，编号 0 至 107。
- `fastest` 的优化范围是本批候选中的真实 Final 和选定的缓冲档位。`strict` 沿用 [A100 参考表](../references/A100-Algbw.md) 及历史要求，两条曲线都要随尺寸严格递增。这两种全量策略共用筛选数据，正式实验分别保存。`first` 用独立会话，优先满足提升倍数区间，整组无解时仅取消该区间。第 6 节说明选择规则。基于实测增益筛出的子集不代表无条件平均修复收益。
- 三种策略都只将同一次求解中的 Initial 和 Final 配在一起。五次筛选计时取中位数，锁定后独立计时三次。四张热图用各组正式带宽实验 64 MiB 的原 XML、相同 `NCCL_BUFFSIZE` 和 GPU 顺序，两侧分别采集 5 次，取实测总时长居中的完整轨迹。模型预测不参与画图。
- 只在本人已登录、已授权的现有容器内运行。容器外限 `nvidia-smi` 等低权限只读检查。仅从许可源拉取代码及依赖。gpu3 可向已核实的参与容器单向 scp，内部 MPI、命令和结果回传沿原有授权通道。现场只允许在终端人工复制获准的表格文本。禁止上传文件、向外 scp、推送 Git、通过编码转移文件、修改宿主机或其他容器、停止他人任务。下文 `export` 仅在本容器内校验并写表。

<a id="site-check"></a>

## 1　核对目标环境与可用窗口

双机使用 gpu2、gpu3，rank 依次为 0–7、8–15。四机使用 gpu0、gpu1、gpu2、gpu3，依次为 0–7、8–15、16–23、24–31。每个 rank 对应一张 GPU。gpu3 同时参加运算。图片中 gpu0 忙、gpu3 的 GPU0/1 被占、部分磁盘已用 89%–94%，仅代表拍照时的状态。当前每台参加的机器都需整机 8 卡已获授权且空闲。不能通过重映射少数卡绕过检查。

在各自已有容器内逐台执行。对照已有身份记录确认容器、GPU 编号、网络和分配权限。所有脚本块使用 Bash，任何检查失败先停下查明原因。

```bash
id -u
hostname
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,process_name --format=csv
nvidia-smi topo -m
df -h /root /dev/shm
df -i /root
/usr/local/cuda-12.4/bin/nvcc --version
/usr/local/mpi/bin/mpirun --version
ip -4 addr show bond0
for i in 1 2 3 4; do
    dev=/sys/class/net/bond$i
    port=/sys/class/infiniband/mlx5_bond_$i/ports/1
    echo "bond$i"
    ip -4 addr show "bond$i"
    cat "$dev"/{speed,mtu,bonding/mode,bonding/slaves}
    cat "$port"/{state,link_layer,gids/3,gid_attrs/types/3,gid_attrs/ndevs/3}
done
```

| 核对项 | 预期与处理 |
|---|---|
| GPU 与驱动 | 每台 8 张 A100 SXM 80GB，任意两张间 NV12。gpu1 的驱动快照是 550.163.01，其余为 550.144.03。预检要求各卡显存使用低于 1024 MiB，利用率为 0，无可见计算进程。另需人工确认调度器授权 |
| 网络 | bond0 用于管理、MPI 启动和引导。数据使用 `mlx5_bond_1` 至 `mlx5_bond_4`，端口 1，ACTIVE、Ethernet，GID 3 为对应 bond 的 IPv4 映射 RoCE v2。各 bond 为 802.3ad，speed 200000 Mb/s，MTU 1500。人工核对每对本地 GPU 与 NIC 的 PCIe 亲和性。热图行是逻辑有向 GPU 对 |
| 工具链 | Open MPI 4.1.5，固定 CUDA 12.4。gpu1、gpu3 的默认 nvcc 快照为 13.1，因此始终使用绝对路径。不要更改系统软链接。无需安装 pandas、UCX、gnuplot 或更改 HugePages |
| 实际通信库 | 历史环境的 `/mnt/agtest/msccl/build/lib` 是原实验库。这里沿用 Repair 私有编译的带跟踪能力的 MSCCL，测试与轨迹都指向 `/root/repair-a100/rt/build/lib/libnccl.so.2`。避免系统、E2ETrain 或 PyTorch 的其他 NCCL 混入。库构建和现场负载都可能影响与参考表的接近程度 |
| 空间与控制 | gpu3 至少 32 GiB 可用。首次 stage 的工作端要求大于 16 GiB，运行时至少 12 GiB。另留日志、缓存、轨迹和 inode 余量。检查 SSH 容器口 17997、控制口 39517 和内部 MPI 通信已获授权。不要修改网络配置 |

<a id="update-kit"></a>

## 2　已有 Repair 部署的升级

若 `/root/repair-a100/manifest.json` 存在，先确认没有活动任务、残留进程或未释放的 GPU。对旧 pilot 中断按[恢复说明](recovery.md)检查释放证据。若 VeriCCL 还在 `48a4168`，先按该说明完成原部署升级到 `9057c7a` 并核对旧工作端，停止在启动新求解之前。下列命令用于已安装这个固定版本的 gpu3。已装有新版且清单一致时直接到第 4 节。请使用新的会话名，旧部署的结果只保留作历史对照。

在 gpu3 的专用 Bash 中操作。先校验旧程序，保留旧清单和 stage 包，然后从指定分支拉取版本并更新工具。旧运行结果、已编译的 CUDA 库、Python 和用户的 main 分支均保留。退出时记录备份路径。

```bash
source /root/repair-a100/Repair/env.sh
(
    set -euo pipefail
    exec 9>>"$BASE/controller.lock"
    flock -n 9
    test ! -e "$BASE/in-progress.json"
    test ! -e "$BASE/survey-active.csv"
    test "$(git remote get-url origin)" = https://github.com/SlienceZDL/Repair.git
    git diff --exit-code HEAD --
    test "$(git -C "$BASE/VeriCCL" rev-parse HEAD)" = 9057c7a4f52636447b4157a0c28da159269f7ba3
    git -C "$BASE/VeriCCL" diff --exit-code HEAD --
    "$PY" -m repair.site files gpu3
    "$PY" -c 'from repair.site import controller; controller()'
    backup=$(mktemp -d "$BASE/kit-backup.XXXXXXXX")
    echo "$backup"
    git rev-parse HEAD > "$backup/repair.before"
    git remote set-url --push origin disabled://no-upload
    git fetch --no-tags origin refs/heads/nicusage-backup
    git switch --detach FETCH_HEAD
    git rev-parse HEAD
    source ./env.sh
    (cd references && sha256sum -c SHA256SUMS)
    (cd xml && sha256sum -c SHA256SUMS)
    "$PY" -m unittest discover -s tests
    "$PY" -m repair.nic plan --buffers cap
    mv "$BASE/manifest.json" "$backup/"
    if [[ -f "$BASE/stage.tar" ]]; then mv "$BASE/stage.tar" "$backup/"; fi
    "$PY" -m repair.site manifest
)
```

脚本使用 detached HEAD 固定拉取到的提交。在新清单生效前若失败，先解决本次失败再切换。需要退回时在没有作业的独占窗口，用 `git switch --detach "$(cat "$backup/repair.before")"` 恢复旧工具代码，`backup` 需先赋值为上面打印的实际目录。将新清单和新 `stage.tar` 另存，按移动情况移回旧清单和旧包，复查 `"$PY" -m repair.site files gpu3`。已刷新过的工作端也要逐一核实、恢复匹配的版本，禁止混用两种清单。旧实验目录不做覆盖。

<a id="new-install"></a>

## 3　首次部署

按 [setup.md 的 1.1–1.4](setup.md) 依次操作。该文件已在本分支中指定 `nicusage-backup`。下面列出执行顺序。**与 setup.md 里的同一步只执行一次**。

1. 用户在已获授权的各容器中自行登录，按 1.2 为每台机器设置自己的 `ME` 并建立权限 700 的 `/root/repair-a100/identity`。已有目录先查清归属。工作端首次 stage 前该目录只能包含身份标记。
2. 在 gpu3 下载下列代码。完整的 VeriCCL 获取逻辑、已有本地克隆的复用、`hosts.json` 录入和 SSH 身份测试见 1.3。四台的 bond0 IPv4 都填入私有文件，不能使用旧主机名推断。

```bash
cd /root/repair-a100
git clone --depth 1 --branch nicusage-backup https://github.com/SlienceZDL/Repair.git Repair
git -C Repair remote set-url --push origin disabled://no-upload
git -C Repair rev-parse HEAD
(cd Repair/references && sha256sum -c SHA256SUMS)
(cd Repair/xml && sha256sum -c SHA256SUMS)
```

3. 接着执行 1.3 中从 `PIN=9057...` 开始的部分。只通过已有、可信的 SSH 容器入口验证身份。gpu3 以外的节点无需访问 GitHub 。
4. 在 gpu3 运行 1.4 的构建和链接检查。默认从 `/mnt/agtest/nccl-tests` 的 `b4300cc7` 源码构建 v2.14.1。若现场只有经核验的原版本兼容二进制，首次构建可以改用 `PERF_SOURCE=existing bash build.sh`。不要在两种方式之间切换后复用同一个会话。

```bash
cd /root/repair-a100/Repair
bash build.sh
source ./env.sh
for exe in "$BASE"/bin/*_perf "$BASE"/native/build/bin/vericcl-native; do
    ldd "$exe" | grep -E 'libnccl|libvericcl|libmpi|libcudart|not found'
done
```

检查每个可执行文件实际解析的库，不能出现 `not found` 或 CUDA 13。构建包含原工具的 CPU 兼容性测试和探针编译。本流程不发送在线校准探针。

## 4　校验包、分发程序和预检

<a id="early-stop"></a>

### 4.1 控制端检查

**开启提前停止**　已有部署先按第 2 节更新 gpu3，再按第 4.2 节更新参与的工作端。在下方命令块中把 `S=size01` 改为未用过的会话名，例如 `S=quick02`，把 `POLICY=fastest` 改为 `POLICY=first`。保留 `B=cap` 即按 AG 4 MiB、AR 16 MiB 测试。全量筛选和提前停止使用不同会话。

**提升倍数为优先条件，无需额外开关。** `first` 先找六档全部满足 AG 1.15～1.30 或 AR 1.20～1.40 的曲线。确认该组在所启用的缓冲下无解后，只取消倍数区间，继续使用同一会话的测量结果。整组只用一个固定缓冲。升级前的旧会话保留作对照，新的 `config.json` 中 `early_stop` 应为 `first-prefer-ratio-v2`。

直接调用 Python 时，`--early-stop` 等价于 `--policy first`，同传时以前者为准，结果在 `$RUN/first/`。从 `prepare` 到 `plot` 使用同一选项。以下命令只显示计划，不启动 MPI。

```bash
source /root/repair-a100/Repair/env.sh
"$PY" -m repair.nic plan --group ag-2x8 --buffers cap --early-stop
```

以下命令都在 gpu3 的授权容器内执行。命令块保留全量默认值，每次重新打开 Bash 都恢复同一组变量。`S` 是会话名。`B=cap` 固定 AG 4 MiB、AR 16 MiB。`B=4` 或 `B=16` 让两个算子全程统一用同一个值。更换 B、部署或设备分配要换新 S。`POLICY` 选择筛选规则，修改后同时更新 `D`。`RUN` 下保存共用的筛选证据，`D` 下保存相应策略的锁定结果和正式复测。

```bash
source /root/repair-a100/Repair/env.sh
S=size01
B=cap
POLICY=fastest
RUN="$BASE/runs/nic-$S"
D="$RUN/$POLICY"
nicrun() { "$PY" -m repair.nic "$@" --session "$S" --buffers "$B" --policy "$POLICY"; }
git rev-parse HEAD
(cd references && sha256sum -c SHA256SUMS)
(cd xml && sha256sum -c SHA256SUMS)
"$PY" -m repair.targets check
"$PY" -m repair.nic_catalog
nicrun plan
nicrun prepare
find "$RUN/xml" -name '*.xml' -type f | wc -l
head -n 1 "$RUN/xml/ag-2x8/vericcl-ag-2x8-1.xml"
```

- `repair.targets check` 校验随仓库提供的 24 个参考值和固定摘要。若现场有旧的 `a100-reference.json`，内容也要相同。`plan` 不访问 GPU，展示每档步长、最大轮数和启动数。`prepare` 按哈希校验与解包，重复执行时复核原文件。
- 本次应有 178 份独立 XML，组内保留原始编号。原生头为 `minBytes="4194304" maxBytes="2147483649"`。不要复制成六份，不改 XML 头。`MSCCL_XML_FILES` 每次只指定一份 XML，避免多份同时命中。
- `xml/pairs.csv` 和 `xml/rail-jobs.csv` 的 `case` 表示合成来源。`$RUN/cases/<档>/` 表示实际测试尺寸。例如 `ag-2x8-2048` 的候选池包含在 `ag-2x8-64` 下生成的 XML。禁止把旧编号直接映射到新文件。

### 4.2 只选择与现有部署相符的分发命令

**已经安装过且校验正常的工作端**逐个运行增量更新。双机只需 gpu2。等四机窗口就绪后再更新 gpu0、gpu1。`refresh` 保留原工作端代码备份，并核对旧清单与新原生栈。

```bash
"$PY" -m repair.site refresh gpu2
# 仅在四机窗口执行
"$PY" -m repair.site refresh gpu0
"$PY" -m repair.site refresh gpu1
```

**只有身份标记的新工作端**才运行 `stage`。混合部署按每台的状态分别选择。已有实际安装的目录禁止重新 stage。

```bash
"$PY" -m repair.site stage gpu2
# 仅在四机窗口执行
"$PY" -m repair.site stage gpu0 gpu1
```

工作端不需要整包 XML。gpu3 启动时按 SHA-256 单向分发本次使用的 XML。每个 rank 在 exec 前核对本地文件内容。单次控制进程内相同内容只传一次。

### 4.3 预检与独立小试

先在双机运行。第一条复核工具链、程序清单、拓扑、可用空间、RDMA、GPU 空闲和 MPI rank 位置。后两条分别运行一次正确性检查、一次单独的试计时。试跑结果保存在 `pilot/`，不进入筛选或正式中位数。以下示例使用各组第 1 号文件，只检查执行路径。

```bash
"$PY" -m repair.run preflight --nodes 2
nicrun smoke --case ag-2x8-64 --number 1
nicrun smoke --case ar-2x8-64 --number 1
df -h "$BASE"
df -i "$BASE"
du -sh "$BASE/logs" "$BASE/xml" "$RUN"
```

在四台机器都已就绪时执行四机小试。AR 1 号在这里仅用于验证运行链路。

```bash
"$PY" -m repair.run preflight --nodes 4
nicrun smoke --case ag-4x8-64 --number 1
nicrun smoke --case ar-4x8-64 --number 1
```

可在 gpu3 核查真实命令和证据。以下输出含现场信息，只允许在容器内查看。检查 `cmd` 中的 rankfile、MPI 参数、进程数及 XML 哈希。另看每个 rank 的实际命中记录。

```bash
P="$RUN/pilot/ag-2x8-64/vericcl-ag-2x8-1/check"
"$PY" - "$P" <<'PY'
import json, pathlib, shlex, sys
p = pathlib.Path(sys.argv[1])
r = json.loads((p / "result.json").read_text())
cmd = json.loads((p / (r["token"] + ".json")).read_text())["cmd"]
print(shlex.join(cmd))
print(r["binding"], r["values"], r["ranks"])
print((p / (r["token"] + ".txt")).read_text())
PY
```

## 5　批量运行、筛选、锁定和复测

### 5.1 计划与成本

[批量入口](../repair/nic.py) 串行调度每个 MPI 作业，复用 [mpirun 启动器](../repair/bench.py) 和 [逐 rank 环境与审计](../repair/rank.py)。同一个 XML 在同一消息量和同一缓冲下只筛选一次，该结果供所有包含它的有向对复用。每一对两侧的缓冲区相同。实际传入 `NCCL_BUFFSIZE` 的值为 MiB 数乘以 1048576。

| 组 | 每档 XML 数 | cap 缓冲 MiB | 六档筛选启动数上限 |
|---|---:|---:|---:|
| AG 2×8 | 25 | 4 | 900 |
| AG 4×8 | 34 | 4 | 1224 |
| AR 2×8 | 62 | 16 | 2232 |
| AR 4×8 | 57 | 16 | 2052 |

固定一档缓冲后共 1068 种 XML 和消息量组合，每种一次正确性检查加五次计时，共 **6408 次筛选启动**。提前停止模式的上限相同。每种策略另需 192 次正式阶段启动和 40 次轨迹采集，不含预检、小试和重试。请先估算窗口，检查磁盘和 inode 余量，串行运行各组。

### 5.2 提前停止与单档试跑

**节省多少取决于实际命中位置。** 若六档均在第一对命中且两列都递增，每组只需 6 档 × 2 份 XML × 6 次启动，即 72 次筛选启动，四组合计 288 次。正式复测仍为每组 48 次，64 MiB 仍采集 10 次。`plan` 给出成功时的最少次数和全量上限。查看 `$D/groups/<组>.json` 中的 `screening`，`screen_mpirun` 统计有效筛选回执，`saved_mpirun` 给出相对所选 B 配置的全量节省数，均不含失败重试。

完成升级或首次部署、分发和预检后，在 gpu3 用第 4.1 节的 `POLICY=first` 会话运行。以下示例直接跑双机 AG，其他组见第 5.4 节。`all` 会在命中后立即继续独立复测和设备轨迹采集。

```bash
test "$POLICY" = first && nicrun all --group ag-2x8 && nicrun plot --group ag-2x8
```

筛选结束后可单独查看本组实际启动数、节省数和入选配对。如果没有可行曲线，查看同一文件的 `report`。

```bash
"$PY" - "$D/groups/ag-2x8.json" <<'PY'
import json, sys
group = json.load(open(sys.argv[1]))
print(group["screening"], "ratio_fallback", group["ratio_fallback"])
if group["ratio_fallback"]:
    print("preferred_status", group["preferred_status"])
for case, p in group["selected"].items():
    print(case, p["pair_id"], p["initial"], p["final"], p["buf"], "MiB")
PY
```

**只试一档时**，使用下方命令即可，不必先跑上面整组。提前停止模式的 `screen --case` 优先寻找倍数在区间内的配对，单档无解时才取消倍数要求，摘要放入 `preview/`。之后执行 `screen --group` 或 `all --group` 自动复核并复用回执。单档试跑不锁定正式结果。整组封存后再次试跑只复核整组证据，查看该档正式筛选摘要。

```bash
time nicrun screen --case ag-2x8-64
point="$RUN/cases/ag-2x8-64"
if [[ "$POLICY" == first && ! -f "$point/screen.json" ]]; then point="$point/preview"; fi
head -n 10 "$point/ranking.csv"
"$PY" - "$point/matches.json" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]))
print(m["fastest"])
print("target",m["target"],"nearest",m["nearest"],"eligible pairs",m["eligible_pairs"])
if "ratio_required" in m:
    print("ratio_required", m["ratio_required"])
PY
du -sh "$BASE/logs" "$BASE/xml" "$RUN"
df -h "$BASE"
df -i "$BASE"
```

`ranking.csv` 列出两个端点均已在同档同缓冲测完的实际配对，按实际 Final 筛选中位数降序展示。`matches.json` 另给最快项、最接近参考值的项和满足局部条件的配对。若尚未测到完整配对，`fastest` 为 `null`，表中仅有表头。完整筛选回执在后续同会话命令中复用。锁定前需完成同组六档。

### 5.3 分阶段运行一组

以双机 AG 为例。每一步成功后再进行下一步。`select` 仅做本地计算。`bench` 与 `heat` 使用已封存的选择。`assess` 可在采轨迹前判断独立复测是否达标。复测失败时，仍可单独执行 `heat` 和 `export` 保留诊断证据。它们不会替换已选文件。

```bash
nicrun screen --group ag-2x8
nicrun select --group ag-2x8
cat "$D/cases/ag-2x8-64/selected/selection.json"
nicrun bench --group ag-2x8
nicrun assess --group ag-2x8
nicrun heat --group ag-2x8
nicrun export --group ag-2x8
nicrun plot --group ag-2x8
cat "$D/修复/ag-2x8/export.json"
```

### 5.4 一键分组或全部运行

`all` 的顺序是六档筛选、按策略选择、六档正式复测、64 MiB 采集，最后校验汇总。采集完成后用第 7 节的 `nicrun plot` 绘图，已采集过的组不会再占用 GPU。先完成双机再等四机窗口时，按下列顺序运行。若上节已经完成 AG 双机组，可跳过第一条。使用同一会话完成所有组。

```bash
nicrun all --group ag-2x8
nicrun all --group ar-2x8
# 完成第 4 节四机分发和预检后
nicrun all --group ag-4x8
nicrun all --group ar-4x8
nicrun export
```

四机在整个窗口都可用时，也可直接执行下列命令替代以上分组命令。

```bash
nicrun all
```

`fastest` 在筛选完整且通过正确性检查时逐点锁定。`strict` 和 `first` 若整组无解，保留诊断并继续处理其他组，汇总时返回 2。其他设备、网络、正确性或证据异常会停止执行，按第 9 节排查。每组单独运行只写分组明细。合并五列带宽表需四组齐全后执行不带 `--group` 的 `export` 或 `assess`。

以下切换只适用于原先使用 `fastest` 的全量会话。`first` 使用独立的两阶段筛选，如需全量对照请开新会话。若要复用 `fastest` 的筛选数据做 `strict` 实验，在同一个 Bash 保持 S、B、RUN 不变，切换以下两个变量。`select` 复核已有筛选，未跑过的组先执行 `screen`。示例对一组运行，另外三组替换组名。无解时先读 `$D/groups/ag-2x8.json`，不要继续该组复测。切回默认时依次设置 `POLICY=fastest` 和 `D="$RUN/$POLICY"`。

```bash
POLICY=strict
D="$RUN/$POLICY"
nicrun select --group ag-2x8 && nicrun bench --group ag-2x8
```

### 5.5 实际执行的参数

- `mpirun --prefix /usr/local/mpi --timeout 900 --bind-to none --rankfile … --mca pml ob1 --mca btl tcp,self,vader --mca osc ^ucx -np 16` 或 `-np 32`。使用工具自带的端口 17997 传输脚本，gpu3 直接启动，保持主机密钥校验。环境变量由 `env.sh` 和各 rank 的包装程序设置。
- `NCCL_NET=IB`、`NCCL_IB_DISABLE=0`、`NCCL_SOCKET_IFNAME=bond0`、`NCCL_IB_GID_INDEX=3`、`NCCL_IB_HCA=mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4`、`NCCL_PROTO=Simple`。这里把 bond0 留给管理和引导。`NCCL_ALGO=MSCCL,RING` 允许同进程的 out-of-place 分支使用 Ring。
- `MSCCL_XML_FILES` 只指定当前 XML，计时关闭逐步 trace。AG 用 `all_gather_perf`，AR 用 `all_reduce_perf -o sum`。共同参数为 `-b size_bytes -e size_bytes -d float -g 1`。同一配置先跑 `-w 2 -n 3 -c 1`，两个正确性列均要为 0。每个 rank 在正确性检查的 TRACE 日志里要找到 5 次匹配该尺寸的 `Algo 2 proto 2`。独立性能启动用 `-w 10 -n 20 -c 0`、INFO 日志，验证库、XML、缓冲和网络初始化。计时阶段的分派依据相同配置的正确性启动复核，INFO 本身没有逐调用分派证据。
- 只读 nccl-tests 的 in-place algbw，即空白分隔第 11 列（GB/s）。核对 `size_bytes / time_us / 1000`，拒绝错行、错尺寸、越界、缺 rank 或 NCCL 告警。AG 每卡输入 `size_bytes/P`，AR 为 `size_bytes`，P 为总 rank 数。
- 全量模式每档先遍历全部候选检查，再按正、反、正、反、正顺序各测一轮。提前停止模式每次只测当前所需的一份 XML，单次检查通过后连续启动五次计时，再用中位数判断。锁定后重新逐侧验证正确性，三轮正式计时的顺序依次是 Initial/Final、Final/Initial、Initial/Final。各侧分别取中位数，再计算两个中位数的比值。

## 6　筛选依据和相似度

### 6.1 参考值与硬约束

脚本从仓库 [A100-Algbw.md](../references/A100-Algbw.md) 逐行读取 `VeriCCL algbw`。下表方便人工检查，单位为 GB/s。

| 算子和规模 | 4 MiB | 16 MiB | 64 MiB | 256 MiB | 1 GiB | 2 GiB |
|---|---:|---:|---:|---:|---:|---:|
| AG 2×8 | 38.10 | 77.13 | 103.34 | 120.44 | 136.37 | 138.94 |
| AR 2×8 | 20.36 | 40.64 | 50.28 | 52.50 | 56.15 | 56.53 |
| AG 4×8 | 21.50 | 55.08 | 67.53 | 76.76 | 95.77 | 97.59 |
| AR 4×8 | 15.89 | 31.32 | 35.56 | 36.33 | 38.03 | 38.96 |

### 6.2 选优规则

设同档、同缓冲 Initial 与 Final 的筛选中位数为 x 和 y，参考值为 T。每个合法端点组合必须在 [原配对表](../xml/pairs.csv) 或[新记录](../xml/rail-jobs.csv) 的 `adopted=1` 行中有据可查，并通过两端的 TB 检查。严禁用无关的两个 XML 凑比值，也不自动反转已有方向。重复测量取中位数，后续比值使用两个中位数相除。

- **`fastest`** 从全部已采纳的 Final 与启用的缓冲组合中逐档最大化 y。并列依次优先提升比在规定范围内、结构更相近和字典序较小的 pair_id。保留参考偏差、提升比和递增检查结果，不因偏离历史曲线而换掉最快项。只担任 Initial 的 XML 也参与全尺寸测试，不能冒充修复结果。
- **`strict`** 限制 `0.95T ≤ y ≤ 1.05T`。AG 还要求 `1.15x ≤ y ≤ 1.30x`，AR 要求 `1.20x ≤ y ≤ 1.40x`，均包含边界。比值用十进制乘法判断。每组六档 x、y 各自严格递增。同组缓冲固定，不同尺寸可以选不同 XML。通过[动态规划](../repair/nic_select.py)枚举两列都更低的前驱，每个端点只保留最好的可达前缀。先最大化六档 y 之和，再最大化相似度之和，再最小化绝对相对误差之和。仍相同按尺寸顺次优先字典序较小的 Final、Initial 文件名。
- **`first` 或 `--early-stop`** 先按 `strict` 的条件查找。确认该组无解后，六档一起移除提升倍数条件，保留 `0.95T ≤ y ≤ 1.05T`、x 和 y 各自严格递增、真实有向配对、配对内同一缓冲和正确性检查。放宽后不再用倍数筛选或打破平局，实际比值可以小于或等于 1。若已有多条可行曲线，仍按六档 y 之和、相似度、参考误差等顺序选优。命中即停，未测候选仍可能更快。其他组各自从优先条件开始。
- **独立复测** 对三种策略均检查参考接近度、比值和两列递增性。`first` 无论筛选时是否放宽，正式比值越界都只记录提示。参考偏差和两列递增仍参与验收。`cv_gt_5pct` 标记任一侧三次结果的总体标准差除以均值大于 5%。保留全部正式结果，不以正式数据二次选择。

#### 提前停止怎样选择下一份 XML

1. [筛选脚本](../repair/nic_first.py)从小到大处理消息尺寸。每档使用该组的固定缓冲。Final 优先考虑有该尺寸来源的 XML，然后按通道 4、8、2、1 的顺序、配对相似度从高到低和名称依次排序。这些信息只确定试跑次序，达标判断全部依据实测。
2. 先测 Final。若偏离 T 超过 5%，跳过仅为它所需的 Initial。若达标，则按该尺寸来源优先、相似度从高到低尝试同一缓冲、已有修复关系的 Initial。每个 XML 在同一尺寸和缓冲下只测一次。每测完一份就检查所有已测的真实配对，命中提升比即暂停该档。
3. 各档单独合格时，仍可能有相邻带宽倒挂。脚本定位第一个无法接续的尺寸，再反向找出发生冲突的连续区间。只在区间内轮流补测，允许更换先前暂选的配对。每补测一份就重新检查整条曲线。找到解立即停止，记录 `first_feasible`。
4. **确认无解后再放宽。** 若某档已用尽候选仍无合格配对，或某个连续区间用尽候选仍不能递增，改变区间外的配对也无法满足原条件。此时整组去掉倍数限制，先用已测数据重算，仍缺配对或存在冲突时只补测所需的未测候选。命中后记录 `first_without_ratio`，继续复测及采集。仍无解则记录 `no_feasible_curve`，保留诊断，跳过该组的复测和采集。网络、设备、正确性和证据错误均直接报错。
5. 同一会话恢复时，校验已完成的配置和所有计时回执，从首个缺失的未封存启动继续。`select`、`bench`、`heat`、`export` 和 `plot` 校验筛选顺序、摘要和原始计时。封存后若回执缺失、被改动或重复使用，脚本停止，保留现场核查。

### 6.3 结构比较

[数据流回放](../repair/nicxml.py) 按 TB 内顺序、显式依赖和同一发送端/接收端/channel 的 FIFO 次序对齐 send 与 receive。按 in-place 地址别名重建每次写入，记录 AG 的数据源和 AR 各归约输入的贡献，检查同一输出片的来源是否完整且无重复。另检查两块容量的 FIFO 依赖图可拓扑排序。原始归档的验证记录、离线结构检查和现场实际正确性检查分别保留。

[配对索引](../repair/nic_catalog.py) 只为实际修复关系保存相似度。每条流使用源 rank、目的 rank 和该源输入内的相对字节区间标识。AG 对每个源跟到相应输出分片，AR 对每个源的贡献逐个跟到每个不同目的 rank。将两份 XML 每卡分片数的最小公倍数作为公共网格，以等长字节区间对齐。比较所有有序异端 rank 对，不把同一分片的片号直接当作另一种切分的片号。

| 字段 | 权重 | 计算口径 |
|---|---:|---|
| `path` | 50% | 中转和最终接收 rank 序列逐跳完全相同的区间占比 |
| `routed_channel` | 20% | 上述序列和每一跳 channel 都完全相同的区间占比 |
| `instructions` | 10% | 含 rank、TB、收发邻居、channel、步序及所有 step 属性的多重集 Dice 系数，公共计数的两倍除以两侧总计数 |
| `chunks` | 10% | 两份 `nchunksperloop` 中较小值除以较大值 |
| `channels` | 10% | 两份 `nchannels` 中较小值除以较大值 |

权重为此方案预先固定的选择，路径和通道占 70%。综合分取加权和并保留 10 位小数用于排名。路径是 XML 的逻辑 rank 路径，物理交换机路由、LAG 成员选择、分时争用不在该分数内。若两条路径仅一跳不同，该区间不计为完全相同。channel 重编号会影响通道项。`flows` 是对齐后的贡献区间数，不等同于网络包数。

容器内可另存结构分项，输出路径要求尚未存在。

```bash
"$PY" -m repair.nic_catalog --output "$RUN/similarity.csv"
head -n 3 "$RUN/similarity.csv"
```

### 6.4 XML、真实轮次与缓冲

本批使用 in-place、float32、Simple、`cnt=1`。设 `N=nchunksperloop`，`S=size_bytes/N`，`B_bytes=NCCL_BUFFSIZE`，单步为 `min(S,B_bytes/2)`，轮数为 `ceil(S/(B_bytes/2))`。所有测试点均整除。以双机 AG 的 N=128 为例，64 MiB 时每块 512 KiB，4 MiB 缓冲只需一轮。2 GiB 时每块 16 MiB，同一缓冲分八轮。AR 的最大缓冲为 16 MiB，单步不超过 8 MiB。离线无探针，128 KiB 的探针起点不限制 XML 本身的合法粒度。

## 7　查看带宽、轨迹和图

### 7.1 现场验收

```bash
nicrun export
cat "$D/修复/export.json"
wc -l "$D/修复/"*.csv "$D/热图/"*.csv
"$PY" - "$D/修复/配对明细.csv" <<'PY'
import csv,sys
for r in csv.DictReader(open(sys.argv[1])):
    print(r["case"], r["initial"], r["final"], "B_MiB", r["buf_MiB"],
          "screen", r["screen_initial"], r["screen_final"],
          "held-out", r["initial_GBs"], r["final_GBs"], "ratio", r["ratio"],
          "similarity", r["score"], "issues", r["issues"])
PY
```

每组先看 `groups/<组>.json` 的 `report` 和 `selected`。四组采集与复测完整时 `complete=true`。全部通过当前策略的验收条件时，`export.json` 中 `measured_cases=24`、`passed=true`、`heat_verified=true`，再核对 `unstable`。含失败时请连同失败原因一起报告。

`first` 额外记录筛选与复测各自的判断。报告带宽时请保留实际比值，包括修复后变慢的点。

| 位置 | 如何解读 |
|---|---|
| `groups/<组>.json` | `ratio_fallback` 表示是否尝试取消倍数限制。发生放宽时，`preferred_status` 按已测配对展示原条件下各档的状态。最终结果看 `screening.stop` |
| `修复/配对明细.csv` | `ratio_fallback` 标记该组是否放宽。`screen_ratio_ok` 和 `ratio_ok` 分别标记筛选、独立复测的比值是否落在优先区间 |
| `修复/assessment.json` 和 `修复/export.json` | `ratio_fallback_groups` 列出放宽后入选的组，`ratio_outside` 列出正式比值越界的尺寸。两者均可在 `passed=true` 时非空 |

| 未标前缀时相对于 `$D` 的位置 | 内容 |
|---|---|
| `$RUN/config.json`、`$RUN/site-2.json`、`$RUN/site-4.json` | 会话配置、版本与设备身份，仅保存在容器 |
| `$RUN/cases/<档>/screen.json`、同目录的 `matches.json`、`ranking.csv` | 实测筛选样本、中位数、回执哈希和匹配明细。`first` 另存试跑顺序和实测配置数 |
| `cases/<档>/selected/` | `initial.xml`、`final.xml`、`selection.json`，含来源、B、SHA-256、几何信息和分项得分 |
| `cases/<档>/formal/<侧>/`、`result.json` | 正确性、3 次独立启动及每侧统计。汇总 `result.json` 在档位目录下 |
| `修复/修复前后algbw.csv` | 兼容原五列 `group,size_bytes,initial(GB/s),final(GB/s),up(x)`，仅在 24 点都有正式数据时生成，含表头共 25 行 |
| `修复/配对明细.csv` | 原 XML 名、缓冲、轮数、步长、参考偏差、带宽比、CV、相似度及哈希 |
| `events/<64 MiB 档>/` | `binding.json`、`audit.json`、XML 对应的 sidecar、每侧 5 次设备事件和原生采集回执 |
| `热图/` | `2x8-AG`、`2x8-AR`、`4x8-AG`、`4x8-AR` 的实测 CSV、PDF、重算记录 `*.audit.json` 和文件摘要 `*.plot.json` |

### 7.2 在 gpu3 采集设备轨迹并绘图

**每组只用正式带宽实验锁定的 64 MiB Initial 和 Final。** 请在 gpu3 已授权容器中恢复第 4.1 节的所有变量和函数。第 5 节已跑完 `all` 或 `heat` 的组可直接绘图。如果只做完 `bench`，先执行采集。四机采集需四台都在授权窗口内。

```bash
# 按组采集尚未完成的组。已经完成的组可跳过
nicrun heat --group ag-2x8
nicrun heat --group ar-2x8
nicrun heat --group ag-4x8
nicrun heat --group ar-4x8
```

四组采集齐全后执行以下命令。只准备好一组时，可把第一条换为 `nicrun plot --group ag-2x8` 等单组命令。绘图只读本次实验的证据并写本地结果，不启动 MPI 或 GPU 作业。

```bash
nicrun plot
ls -lh "$D/热图"
```

| 步骤 | 处理方法 |
|---|---|
| 1. 复核配对 | [实验入口](../repair/nic.py) 复算六档选择，检查正式计时回执、两个 XML 的 SHA-256 和同一 `NCCL_BUFFSIZE`。沿用同一 rank 顺序和私有 MSCCL 库。带宽使用关闭逐步跟踪的 nccl-tests，热图另开带插桩的调用，两个时长分别报告 |
| 2. 实机采集 | [适配器](../repair/nic_heat.py) 将实际 XML 逐字节回读核对，用 sidecar 对应 rank、TB 和运行时 step。[采集程序](../repair/heat.py) 每次预热 3 次，清空跟踪缓冲后只记录一次完整执行。两侧交替先后顺序，各 5 次，每组共 10 次。检查正确性、全 rank 完成、时钟对齐、缺步、溢出和原生回执 |
| 3. 对齐和选择 | 先对齐各卡全局计时器。每次以最早的 `tb_reach` 为零点，取最晚的 `transfer_end` 为结束。每侧独立按完整时长排序，取第 3 条完整轨迹。保留其他四条。禁止逐格选优、把多个调用拼接或把两侧时长分别归一化 |
| 4. 计算负载 | 按 XML 逐轮核对发送、接收、channel、字节数及真实轮次。一对收发只计一次。输入就绪至发送开始，计入该轮整块待发字节。传输开始后，按实测区间将剩余字节线性降到零。机内结束取发送端完成，跨机结束取接收端完成。同一有向 rank 对的多条 channel 和重叠轮次相加 |
| 5. 分箱与绘图 | [积分脚本](../repair/grid.py) 仅取这两条实测轨迹的较长跨度，等分为 240 个时间窗。每格为待发和在途字节的时间平均值，单位 MiB。只用两面板最大格值确定共同色标。两条竖虚线分别标记各自的实测结束时间。[绘图入口](../repair/nic_plot.py) 复核 10 份原生采集计划和报告，从事件重算整表并核对 SHA-256，通过后才写 PDF |

沿用先前热图实验中 `measured4.py` 与 `heat5.py` 的实测端点和积分方法。初始输入在零点就绪，中间数据在同一物理轮写入者完成时就绪。跨机观测中，若收发顺序反转超过两端时钟误差之和则停止。误差界内的微小反转按零传输时长处理，保留 `uncertain_inter`。等待部分仍按实际时间计入。插桩测得的是事件时间，窗内剩余量由时间和分块字节数推算。热度表示逻辑有向 GPU 对的未完成数据量，无法直接换算为物理队列深度或 NIC 利用率。

正常 CSV 为 [13 列](method.md#36-热图定义和图面)。`measured_initial_MiB`、`measured_final_MiB` 是两幅图的格值，`measured_initial_end_ms`、`measured_final_end_ms` 是结束时间。每台 56 条机内有向边，加上两张图中实际出现的机间边并集。每份表含 `1 + 240 × 有向边数` 行。每张图独立设色，跨图比较请读取数值。PDF 保留双面板、Rank、Intra/Inter 分隔和白到深红色标。

如需要旧版的 17 列顺序，将绘图命令改为 `nicrun plot --compat17`。它另写 `$D/热图-兼容17列/`，原来四个模型字段留空。若已获授权，将 Times New Roman 常规和粗体放在 `$BASE/fonts/labels.ttf`、`$BASE/fonts/labels-bold.ttf`，再加 `--fonts "$BASE/fonts"`。找不到字体且未指定目录时使用 STIXGeneral。

下列核对命令在 gpu3 执行。每个文件应有两侧各 5 个时长、入选重复编号（从 0 开始）、时钟不确定度及跨机短区间数。检查结束虚线、时间范围和最大格值。完整四组应有四份 PDF。

```bash
H="$D/热图"
"$PY" - "$H" <<'PY'
from pathlib import Path
import sys
from repair.plan import read, require, sha
from repair.grid import SOURCE
root = Path(sys.argv[1])
files = sorted(root.glob("[24]x8-A[GR].csv"))
require(len(files) == 4, "expected four measured heatmaps")
for path in files:
    audit = path.with_suffix(".audit.json")
    m = read(audit)
    p = read(path.with_suffix(".plot.json"))
    require(m["source"] == p["source"] == SOURCE and m["bins"] == 240, "source")
    require(m["csv_sha"] == p["csv_sha"] == sha(path) and p["audit_sha"] == sha(audit), "table")
    require(p["pdf_sha"] == sha(path.with_suffix(".pdf")), "figure")
    print(path.stem, m["links"], "links", m["end_us"], "peak/vmax MiB", m["peak_MiB"], m["vmax_MiB"])
    for side, samples in m["captures"].items():
        print(side, samples["times_us"], "chosen", samples["chosen"],
              "clock bound us", samples["uncertainty_us"], "uncertain", samples["uncertain_inter"])
PY
```

## 8　仅通过终端人工复制获准文本

```bash
file="$D/修复/修复前后algbw.csv"
"$PY" -m repair.plain "$file" --page 1
file="$D/热图/2x8-AG.csv"
"$PY" -m repair.plain "$file" --rows 100
"$PY" -m repair.plain "$file" --rows 100 --page 1
```

逐页调整页号，另外三个热图同样处理。人工只复制 CSV 正文，表头一次，保留行序，不复制提示符、进度或内部路径。核对总页数、行数和规范化摘要。不复制日志、原始轨迹或主机信息，不传出 PDF。可在获准接收文本的个人电脑上重建图，注明采用的选择规则。以下只在个人电脑执行，使用已有文本文件和本分支绘图代码。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install matplotlib==3.11.2
read -r -p '填入该 CSV 在现场显示的 SHA-256 摘要 ' HASH
.venv/bin/python -m repair.plain ./热图/2x8-AG.csv --check "$HASH"
.venv/bin/python -m repair.plot ./热图
```

逐个文件验证，摘要不一致时先按页定位遗漏。保留配对实验标签和验收情况。

## 9　严格约束无解、复测不达标和恢复

| 现象 | 操作 |
|---|---|
| `reference` | 没有 Final 落在参考范围。查看 `nearest`，查实际库、GID、XML 分派、运行负载和单位 |
| `ratio` | 有接近的 Final，但已测同 B 配对的提升倍数均在优先区间外。`first` 会自动尝试放宽，`strict` 仍保留原判断 |
| `skipped` | 前面的尺寸已证明整组无解，后续未启动的档位没有测量值 |
| `order`、`blocked` | 前者为当前配对接不上上一档的严格递增曲线，后者为之前某档已无可行前缀。检查两列和前一档，不能事后调换行序 |
| 正式 Final 偏离参考值超过 5% 或任一列不递增 | 查看 `assessment.json` 或 `export.json` 的 `failures`。保留全部结果和锁定的 XML。CV 高时排查噪声，若重新进行独立重复实验须一并报告 |
| `#wrong`、告警、丢 rank、分派错误、超时 | 检查该次命令、nccl-tests 输出、各节点 `$BASE/logs/<token>-<rank>.log` 或 `.log.gz`，对照实际库、XML、`NCCL_BUFFSIZE`、绑定和权限。不得将失败当 0 或跳过错误直接选优 |
| 轨迹不全、时钟越界、原生回执或网格不一致 | 停止该组出图。检查 `events/<组>-64/` 的原生 trace 报告、参与 rank、XML、缓冲区、时钟和物理轮次。已封存记录若不一致，保留原件核查。不得以模型、空白事件或带宽推算补齐 |
| 拓扑、UUID、清单或回执哈希变化 | 停止。核对分发版本和本次分配。新分配、新构建、不同缓冲策略使用新会话 |
| 空间不足 | 暂停启动，逐节点核对 `df -h`、`df -i` 和本次目录。每节点的 8 个 rank 日志审计成功后自动无损压缩并逐字节核验。原生轨迹在关闭后复用原归档策略。不要手动删审计文件、旧会话或他人文件 |

`strict` 和 `first` 的退出码 2 可表示没有可行曲线或复测未达标。`fastest` 完整采集时可正常退出，仍要读 `passed` 及 `failures`，请结合控制台与 JSON 判断。若是硬件检查或命令执行异常，先处理具体报错。监控只读查看 `cat /root/repair-a100/in-progress.json` 和 `df -h /root/repair-a100`。控制锁禁止两个任务同时启动。若 shell 中断，在所有参与容器里确认残余 MPI、nccl-tests 和 native 进程已退出、GPU 已释放、没有未完成的远端操作，复查本次回执和故障原因。**全部确认后**才在 gpu3 执行下列恢复操作。

```bash
source /root/repair-a100/Repair/env.sh
cat "$BASE/in-progress.json"
# 确认标记属于本次已彻底停止的任务后才移动
mv -n "$BASE/in-progress.json" "$BASE/interrupted-$(date +%s).json"
"$PY" -m repair.run preflight --nodes 2
```

四机任务把预检改为 `--nodes 4`。重新设置第 4.1 节的函数与会话参数，再执行被中断的相同命令。完整回执复核后复用，缺失回执的启动会获得新编号。若出现已封存证据不一致，保留现场并核查，不能手改哈希、删除不理想样本或直接覆盖。
