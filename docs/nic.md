# A100 上的 NICusage 备用实验

本分支从已归档的 72 份 VeriCCL 调度中筛选 Initial 和 Final。gpu3 负责分发、启动 MPI、汇总带宽和采集轨迹。**已有 Repair 部署先走第 2 节，新部署走第 3 节**，两条路径在第 4 节汇合。

| 要得到的结果 | 使用的证据 |
|---|---|
| 2×8、4×8 各 AG 和 AR，六档共 24 对 in-place algbw | 同缓冲对照，5 次筛选取中位数，锁定后另做 3 次独立计时 |
| 每个 Final 对应的 Initial 候选和调度相似度 | 同组枚举、完整路径比较、六档联合选择。保留未入选组合及无解原因 |
| 四组 64 MiB 拥塞热图 | 直接复用同一组正式计时的两份 XML、缓冲区和 GPU 顺序。每侧采 5 次，实测总时长居中的一次入图 |

### 使用范围

- 这是按实测性能和调度相似度配出的历史对照。Initial 是被选作对照的独立调度，Final 是接近参考值的调度。两者之间没有由本实验建立的修复演化关系。报告中使用“NICusage 历史调度配对”并披露筛选区间。比值可描述样本间的带宽差异，**不能作为 VeriCCL 修复带来该增益的因果证据**。要测量同一调度的真实修复效果，使用 [main 的完整流程](https://github.com/SlienceZDL/Repair/tree/main)。
- 当前分支自带 [原件及索引](../references/nicusage.zip)、[已改头的六档 XML](../references/nicusage-sizes.tar.xz)、[两个包的校验和](../references/NIC-SHA256SUMS) 和 [A100 参考表](../references/A100-Algbw.md)。只读这些输入，跳过重新合成、在线校准、拟合、修复和 128 KiB 下限。轨迹采集仍使用固定版本的 VeriCCL。其执行前检查需要标称代价模型。热图的事件、时间窗、色标和完成时间全部取自目标机实测，预测值不参与计算。
- 只在本人已登录、已授权的现有容器内运行。容器外限 `nvidia-smi` 等低权限只读检查。仅从许可源拉取代码及依赖。gpu3 可向已核实的参与容器单向 scp，内部 MPI、命令和结果回传沿原有授权通道。现场只允许在终端人工复制获准的表格文本。禁止上传文件、向外 scp、推送 Git、通过编码转移文件、修改宿主机或其他容器、停止他人任务。下文 `export` 仅在本容器内校验并写表。
- 本分支经过 CPU 回放和模拟数据测试。实机的 XML 分派、正确性、耗时、目标区间和是否存在完整解均由现场决定。没有满足条件的组合时保留诊断，禁止插值、平滑、替换实测值或反复根据正式结果改选。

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

## 2　已有 Repair 部署的升级

若 `/root/repair-a100/manifest.json` 存在，先确认没有活动任务、残留进程或未释放的 GPU。对旧 pilot 中断按[恢复说明](recovery.md)检查释放证据。若 VeriCCL 还在 `48a4168`，先按该说明完成原部署升级到 `9057c7a` 并核对旧工作端，停止在启动新求解之前。下列命令用于已安装这个固定版本的 gpu3。已装有新版且清单一致时直接到第 4 节。旧版 `a77c7b1` 已完成实测采集时，升级后可以直接按第 7.3 节重绘。

在 gpu3 的专用 Bash 中操作。先校验旧程序，保留旧清单和 stage 包，然后通过独立的 Git 分支提交更新工具。旧运行结果、已编译的 CUDA 库、Python 和用户的 main 分支均保留。退出时记录备份路径。

```bash
source /root/repair-a100/Repair/env.sh
(
    set -euo pipefail
    exec 9>>"$BASE/controller.lock"
    flock -n 9
    test ! -e "$BASE/in-progress.json"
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
    (cd references && sha256sum -c NIC-SHA256SUMS && sha256sum -c SHA256SUMS)
    "$PY" -m unittest discover -s tests
    "$PY" -m repair.nic plan --buffers full
    mv "$BASE/manifest.json" "$backup/"
    if [[ -f "$BASE/stage.tar" ]]; then mv "$BASE/stage.tar" "$backup/"; fi
    "$PY" -m repair.site manifest
)
```

脚本使用 detached HEAD 固定拉取到的提交。在新清单生效前若失败，先解决本次失败再切换。需要退回时在没有作业的独占窗口，用 `git switch --detach "$(cat "$backup/repair.before")"` 恢复旧工具代码，`backup` 需先赋值为上面打印的实际目录。将新清单和新 `stage.tar` 另存，按移动情况移回旧清单和旧包，复查 `"$PY" -m repair.site files gpu3`。已刷新过的工作端也要逐一核实、恢复匹配的版本，禁止混用两种清单。旧实验目录不做覆盖。

## 3　首次部署

按 [setup.md 的 1.1–1.4](setup.md) 依次操作。该文件已在本分支中指定 `nicusage-backup`。下面列出执行顺序。**与 setup.md 里的同一步只执行一次**。

1. 用户在已获授权的各容器中自行登录，按 1.2 为每台机器设置自己的 `ME` 并建立权限 700 的 `/root/repair-a100/identity`。已有目录先查清归属。工作端首次 stage 前该目录只能包含身份标记。
2. 在 gpu3 下载下列代码。完整的 VeriCCL 获取逻辑、已有本地克隆的复用、`hosts.json` 录入和 SSH 身份测试见 1.3。四台的 bond0 IPv4 都填入私有文件，不能使用旧主机名推断。

```bash
cd /root/repair-a100
git clone --depth 1 --branch nicusage-backup https://github.com/SlienceZDL/Repair.git Repair
git -C Repair remote set-url --push origin disabled://no-upload
git -C Repair rev-parse HEAD
(cd Repair/references && sha256sum -c NIC-SHA256SUMS && sha256sum -c SHA256SUMS)
```

3. 接着执行 1.3 中从 `PIN=9057...` 开始的部分。只通过已有、可信的 SSH 容器入口验证身份。gpu3 以外的节点无需访问 GitHub 或克隆 NICusage。
4. 在 gpu3 运行 1.4 的构建和链接检查。默认从 `/mnt/agtest/nccl-tests` 的 `b4300cc7` 源码构建 v2.14.1。若现场只有经核验的原版本兼容二进制，首次构建可以改用 `PERF_SOURCE=existing bash build.sh`。不要在两种方式之间切换后复用同一个会话。

```bash
cd /root/repair-a100/Repair
bash build.sh
source ./env.sh
for exe in "$BASE"/bin/*_perf "$BASE"/native/build/bin/vericcl-native; do
    ldd "$exe" | grep -E 'libnccl|libvericcl|libmpi|libcudart|not found'
done
```

检查每个可执行文件实际解析的库，不能出现 `not found` 或 CUDA 13。构建包含原工具的 CPU 兼容性测试和探针编译。NIC 实验本身不发送在线校准探针。

## 4　校验包、分发程序和预检

### 4.1 控制端检查

以下运行命令都在 gpu3 的授权容器内执行。每次重新打开 Bash 都重新设置这些变量。`D` 在命令里表示实验目录，正文中的消息大小记作 `size_bytes`。首次运行使用会话 `pair01` 和三档缓冲区。如果旧版已使用该会话，新实验请改用新名称，例如 `pair02`。不同版本的清单不可混用。选择单档时，把会话和 `B` 同时改为 `paircap01` 和 `cap`，不能混用。

```bash
source /root/repair-a100/Repair/env.sh
S=pair01
B=full
D="$BASE/runs/nic-$S"
nicrun() { "$PY" -m repair.nic "$@" --session "$S" --buffers "$B"; }
git rev-parse HEAD
(cd references && sha256sum -c NIC-SHA256SUMS && sha256sum -c SHA256SUMS)
"$PY" -m repair.targets check
"$PY" -m repair.nic_catalog
nicrun plan
nicrun prepare
find "$D/xml" -name '*.xml' -type f | wc -l
head -n 1 "$D/xml/ag-2x8-64/vericcl-ag-2x8-5.xml"
```

- `repair.targets check` 对照随仓库提供的 24 个参考值和固定摘要。若现场保留了旧的 `a100-reference.json`，它也要相同。`plan` 不访问 GPU，展示各档实际步长范围、最大轮数和任务数。`prepare` 校验清单并只向运行目录写入 XML 和配置，重复执行时逐字节核对。
- 应看到 432 份 XML，示例头为 `minBytes="67108864" maxBytes="67108865"`。带宽和热图都按 nccl-tests 的总 `size_bytes` 选用一份 XML。不要把整个目录作为 `MSCCL_XML_FILES`，同一算子和档位会有很多候选同时命中。
- 若仅为本地检查，可在本分支根目录用 Python 3.12 运行 `python3.12 -m repair.nic plan`。本地不需要目标机的访问权。`prepare` 及后续命令会检查站点身份。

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

先在双机运行。第一条复核工具链、程序清单、拓扑、可用空间、RDMA、GPU 空闲和 MPI rank 位置。后两条分别运行一次正确性检查、一次单独的试计时。试跑结果保存在 `pilot/`，不进入筛选或正式中位数。示例沿用已知历史编号，无任何保送规则。

```bash
"$PY" -m repair.run preflight --nodes 2
nicrun smoke --case ag-2x8-64 --number 5
nicrun smoke --case ar-2x8-64 --number 7
df -h "$BASE"
df -i "$BASE"
du -sh "$BASE/logs" "$BASE/xml" "$D"
```

在四台机器都已就绪时执行四机小试。AR 1 号在这里仅用于验证运行链路。

```bash
"$PY" -m repair.run preflight --nodes 4
nicrun smoke --case ag-4x8-64 --number 1
nicrun smoke --case ar-4x8-64 --number 1
```

可在 gpu3 核查真实命令和证据。以下输出含现场信息，只允许在容器内查看。检查 `cmd` 中的 rankfile、MPI 参数、进程数及 XML 哈希。另看每个 rank 的实际命中记录。

```bash
P="$D/pilot/ag-2x8-64/vericcl-ag-2x8-5/check"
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

[批量入口](../repair/nic.py) 串行调度每个 MPI 作业，复用 [mpirun 启动器](../repair/bench.py) 和 [逐 rank 环境与审计](../repair/rank.py)。每档消息独立启动。`B` 对应 `NCCL_BUFFSIZE`，传给 NCCL 时乘以 1048576。每对 Initial 和 Final 使用相同的缓冲区。2×8 与 4×8 在同一种算子下的配置数相同。

| 组 | 每档调度数 | full 的 B（MiB） | cap 的 B（MiB） | full 每档配置数 | full 六档筛选启动数 |
|---|---:|---|---:|---:|---:|
| AG 2×8 | 14 | 4、2、1 | 4 | 42 | 1512 |
| AR 2×8 | 22 | 16、8、4 | 16 | 66 | 2376 |
| AG 4×8 | 14 | 4、2、1 | 4 | 42 | 1512 |
| AR 4×8 | 22 | 16、8、4 | 16 | 66 | 2376 |

`full` 有 1296 种调度、尺寸和缓冲组合，共 7776 次筛选启动。`cap` 有 432 种，共 2592 次。四组都选出完整曲线时，另有 192 次正式阶段启动和 40 次轨迹采集，以上不含预检、小试和重试。`cap` 的搜索范围较小，可能失去可行组合。每次新计时前有 1.2 秒 GPU 状态等待，光是这项等待，full 筛选就约 2.59 小时，另计真实初始化、通信、审计和轨迹时间。可用一档实测墙钟时间估算窗口。不要并发跑多个会话。

### 5.2 推荐先完成一档

```bash
time nicrun screen --case ag-2x8-64
"$PY" - "$D/cases/ag-2x8-64/matches.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("target", d["target"], "nearest", d["nearest"], "eligible pairs", d["eligible_pairs"])
for f in d["finals"]:
    print("B_MiB", f["buf"], "final", f["final"], f["y"])
    for m in f["matches"]:
        print("  initial", m["initial"], m["x"], "ratio", f["y"]/m["x"], "score", m["score"])
PY
```

这一步列出所有接近参考值的 Final 及各自匹配的 Initial，包括没有可用 Initial 的 Final。只检查一档时不提前锁定，后面要考虑整条曲线。无匹配时先看第 9 节。一次完整筛选的结果会被后续同会话命令复用。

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
cat "$D/NIC配对/ag-2x8/export.json"
```

### 5.4 一键分组或全部运行

`all` 的顺序是六档筛选、整组联合选择、六档正式复测、64 MiB 采集，最后校验汇总。采集完成后用第 7 节的 `nicrun plot` 绘图，已采集过的组不会再占用 GPU。先完成双机再等四机窗口时，按下列顺序运行。若上节已经完成 AG 双机组，可跳过第一条。使用同一会话完成所有组。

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

仅在整组满足条件时锁定六对。一次全矩阵命令中，某组筛选无解仍会继续筛选其他组。发现设备、网络、正确性、证据或执行异常时停止，按第 9 节排查。每组单独运行只写分组明细。合并的五列带宽表需四组齐全后执行不带 `--group` 的 `export` 或 `assess`。

### 5.5 实际执行的参数

- `mpirun --prefix /usr/local/mpi --timeout 900 --bind-to none --rankfile … --mca pml ob1 --mca btl tcp,self,vader --mca osc ^ucx -np 16` 或 `-np 32`。使用工具自带的端口 17997 传输脚本，gpu3 直接启动，保持主机密钥校验。环境变量由 `env.sh` 和各 rank 的包装程序设置。
- `NCCL_NET=IB`、`NCCL_IB_DISABLE=0`、`NCCL_SOCKET_IFNAME=bond0`、`NCCL_IB_GID_INDEX=3`、`NCCL_IB_HCA=mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4`、`NCCL_PROTO=Simple`。这里把 bond0 留给管理和引导。`NCCL_ALGO=MSCCL,RING` 允许同进程的 out-of-place 分支使用 Ring。
- `MSCCL_XML_FILES` 只指定当前 XML，计时关闭逐步 trace。AG 用 `all_gather_perf`，AR 用 `all_reduce_perf -o sum`。共同参数为 `-b size_bytes -e size_bytes -d float -g 1`。同一配置先跑 `-w 2 -n 3 -c 1`，两个正确性列均要为 0。每个 rank 在正确性检查的 TRACE 日志里要找到 5 次匹配该尺寸的 `Algo 2 proto 2`。独立性能启动用 `-w 10 -n 20 -c 0`、INFO 日志，验证库、XML、缓冲和网络初始化。计时阶段的分派依据相同配置的正确性启动复核，INFO 本身没有逐调用分派证据。
- 只读 nccl-tests 的 in-place algbw，即空白分隔第 11 列（GB/s）。核对 `size_bytes / time_us / 1000`，拒绝错行、错尺寸、越界、缺 rank 或 NCCL 告警。AG 每卡输入 `size_bytes/P`，AR 为 `size_bytes`，P 为总 rank 数。
- 每一档先遍历全部候选检查，再按正、反、正、反、正顺序各测一轮。锁定后重新逐侧验证正确性，三轮正式计时的顺序依次是 Initial/Final、Final/Initial、Initial/Final。各侧分别取中位数，再计算两个中位数的比值。

## 6　筛选依据和相似度

### 6.1 参考值与硬约束

脚本从仓库 [A100-Algbw.md](../references/A100-Algbw.md) 逐行读取 `VeriCCL algbw`。下表方便人工检查，单位为 GB/s。

| 算子和规模 | 4 MiB | 16 MiB | 64 MiB | 256 MiB | 1 GiB | 2 GiB |
|---|---:|---:|---:|---:|---:|---:|
| AG 2×8 | 38.10 | 77.13 | 103.34 | 120.44 | 136.37 | 138.94 |
| AR 2×8 | 20.36 | 40.64 | 50.28 | 52.50 | 56.15 | 56.53 |
| AG 4×8 | 21.50 | 55.08 | 67.53 | 76.76 | 95.77 | 97.59 |
| AR 4×8 | 15.89 | 31.32 | 35.56 | 36.33 | 38.03 | 38.96 |

设同档 Initial、Final 筛选中位数为 x、y，参考值为 T。对所有合规启动执行以下筛选。

1. 保留 `0.95T ≤ y ≤ 1.05T` 的每个 Final。与同算子、同规模、同消息量、同缓冲的所有其他 XML 配对。两个 XML 的内容哈希必须不同。
2. AG 要求 `1.15x ≤ y ≤ 1.30x`，AR 要求 `1.20x ≤ y ≤ 1.40x`。包含两端。使用十进制乘法判断，不以表中保留两位的小数比值判定。例如双机 AG 64 MiB 若 y 恰为 103.34，允许的 x 从 `103.34/1.30` 到 `103.34/1.15`。这只是计算示例。
3. 同组六档 x 和 y 各自都需要严格递增。不同尺寸可以选用不同的 XML 和 B。脚本保留全部局部匹配、参考值最近项以及每层的可达配对数。
4. [联合选择](../repair/nic_select.py) 将每档每一对作为状态，连接前一档中 x 和 y 均更小的状态。未来可行性只依赖当前端点，因此每个端点保留目标最好的前缀。先最大化六档相似度之和，再最小化六档绝对相对误差之和，再最大化六档 y 之和。仍相同则按尺寸依次优先较大缓冲、Final 文件名、Initial 文件名。该范围内穷举每个端点的可行前驱，允许某档放弃局部最高分以保证整组可行。
5. 正式复测完全独立，再验相同的接近度、比值区间和两列递增性。`cv_gt_5pct` 标记任一侧三次结果的总体标准差除以均值大于 5%，用于波动诊断，不自动删样。筛选与正式结果都保留。

### 6.2 结构比较具体怎么算

[数据流回放](../repair/nicxml.py) 按 TB 内顺序、显式依赖和同一发送端/接收端/channel 的 FIFO 次序对齐 send 与 receive。按 in-place 地址别名重建每次写入，记录 AG 的数据源和 AR 各归约输入的贡献，检查同一输出片的来源是否完整且无重复。另检查两块容量的 FIFO 依赖图可拓扑排序。原始归档的验证记录、离线结构检查和现场实际正确性检查分别保留。

[配对索引](../repair/nic_catalog.py) 只比较相同组内的两个不同调度，各组有 91、231、91、231 对（按上表顺序），合计 644 对。每条流使用源 rank、目的 rank 和该源输入内的相对字节区间标识。AG 对每个源跟到相应输出分片，AR 对每个源的贡献逐个跟到每个不同目的 rank。将两份 XML 每卡分片数的最小公倍数作为公共网格，以等长字节区间对齐。比较所有有序异端 rank 对，不把同一分片的片号直接当作另一种切分的片号。

| 字段 | 权重 | 计算口径 |
|---|---:|---|
| `path` | 50% | 中转和最终接收 rank 序列逐跳完全相同的区间占比 |
| `routed_channel` | 20% | 上述序列和每一跳 channel 都完全相同的区间占比 |
| `instructions` | 10% | 含 rank、TB、收发邻居、channel、步序及所有 step 属性的多重集 Dice 系数，公共计数的两倍除以两侧总计数 |
| `chunks` | 10% | 两份 `nchunksperloop` 中较小值除以较大值 |
| `channels` | 10% | 两份 `nchannels` 中较小值除以较大值 |

权重为本备用方案预先固定的选择，路径和通道占 70%。综合分取加权和并保留 10 位小数用于排名。路径是 XML 的逻辑 rank 路径，物理交换机路由、LAG 成员选择、分时争用不在该分数内。若两条路径仅一跳不同，该区间不计为完全相同。channel 重编号会影响通道项。`flows` 是对齐后的贡献区间数，不等同于网络包数。

容器内可另存结构分项，输出路径要求尚未存在。

```bash
"$PY" -m repair.nic_catalog --output "$D/similarity.csv"
head -n 3 "$D/similarity.csv"
```

### 6.3 XML、真实轮次与缓冲

输入源为 [NICusage 的固定索引](https://github.com/SlienceZDL/NICusage/blob/e9b9785a09060e0abf8d19de02fb63d72bb70c7b/xml/index.json) 的正式 candidates。排除额外 F2、TE-CCL、SyCCL 和 2×4。每个档位直接写入 `minBytes=size_bytes` 和 `maxBytes=size_bytes+1`，其余字节与 2 GiB 归档一致。`manifest.csv` 位于尺寸包中，记录文件名、原件和副本的 SHA-256、尺寸范围、分块数与 channel 数。

本批次是 in-place、float32、Simple、`cnt=1`。设 `N=nchunksperloop`，`S=size_bytes/N`，缓冲区字节数为 `B_bytes`。本批实际步长为 `min(S,B_bytes/2)`，轮数为 `ceil(S/(B_bytes/2))`。本批次整除，无短尾。比如 2×8 AG 10 号在 64 MiB 时 N=16，B=1 MiB，块 4 MiB，单步 0.5 MiB，共八轮。4×8 AG 的 4 MiB 测试含 8 KiB 的块，仍纳入筛选。

## 7　查看带宽、轨迹和图

### 7.1 现场验收

```bash
nicrun export
cat "$D/NIC配对/export.json"
wc -l "$D/NIC配对/"*.csv "$D/热图/"*.csv
"$PY" - "$D/NIC配对/配对明细.csv" <<'PY'
import csv,sys
for r in csv.DictReader(open(sys.argv[1])):
    print(r["case"], r["initial"], r["final"], "B_MiB", r["buf_MiB"],
          "screen", r["screen_initial"], r["screen_final"],
          "held-out", r["initial_GBs"], r["final_GBs"], "ratio", r["ratio"],
          "similarity", r["score"], "issues", r["issues"])
PY
```

每组先看 `groups/<组>.json` 的 `report` 和 `selected`。全量成功时，`export.json` 中 `measured_cases=24`、`passed=true`、`heat_verified=true`，再核对 `unstable`。含失败时请连同失败原因一起报告。文件存在本身不表示通过。

| 相对于 `$D` 的位置 | 内容 |
|---|---|
| `config.json`、`site-2.json`、`site-4.json` | 会话配置、版本与设备身份，仅保存在容器 |
| `cases/<档>/screen.json`、`matches.json` | 全部筛选样本、中位数、回执哈希和匹配明细 |
| `cases/<档>/selected/` | `initial.xml`、`final.xml`、`selection.json`，含来源、B、SHA-256、几何信息和分项得分 |
| `cases/<档>/formal/<侧>/`、`result.json` | 正确性、3 次独立启动及每侧统计。汇总 `result.json` 在档位目录下 |
| `NIC配对/配对algbw.csv` | 兼容原五列 `group,size_bytes,initial(GB/s),final(GB/s),up(x)`，仅在 24 点都有正式数据时生成，含表头共 25 行 |
| `NIC配对/配对明细.csv` | 原 XML 名、缓冲、轮数、步长、参考偏差、带宽比、CV、相似度及哈希 |
| `events/<64 MiB 档>/` | `binding.json`、`audit.json`、XML 对应的 sidecar、每侧 5 次设备事件和原生采集回执 |
| `热图/` | `2x8-AG`、`2x8-AR`、`4x8-AG`、`4x8-AR` 的实测 CSV、PDF、重算记录 `*.audit.json` 和文件摘要 `*.plot.json` |

### 7.2 在 gpu3 采集设备轨迹并绘图

**每组只用正式带宽实验锁定的 64 MiB Initial 和 Final。** 请在 gpu3 已授权容器中恢复第 4.1 节的 `S`、`B`、`D` 和 `nicrun`。第 5 节已跑完 `all` 或 `heat` 的组可直接绘图。如果只做完 `bench`，先执行采集。四机采集需四台都在授权窗口内。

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

正常 CSV 为 [13 列](method.md#36-热图定义和图面)。`measured_initial_MiB`、`measured_final_MiB` 是两幅图的格值，`measured_initial_end_ms`、`measured_final_end_ms` 是结束时间。每台 56 条机内有向边，加上两张图中实际出现的机间边并集。每份表含 `1 + 240 × 有向边数` 行。每张图独立设色，跨图比较请读取数值。PDF 保留双面板、Rank、Intra/Inter 分隔和白到深红色标，标题加注 `NIC matched pair`。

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

### 7.3 旧版在目标机已完成采集时重绘

仅适用于 `a77c7b1` 旧会话。若该组已有筛选、正式带宽回执、封存的原 CSV 与审计、10 份设备事件、采集计划和原生报告，可在第 2 节升级后直接重绘。使用原来的会话名和缓冲策略。下面示例需把 `backup` 设为第 2 节打印的实际备份目录。可按需要添加 `--group ar-4x8` 等参数，只核验一个已完成组。

```bash
source /root/repair-a100/Repair/env.sh
S=pair01
B=full
D="$BASE/runs/nic-$S"
read -r -p '输入升级时打印的 kit-backup 绝对目录 ' backup
"$PY" -m repair.nic plot --session "$S" --buffers "$B" --previous-manifest "$backup/manifest.json"
H="$D/热图-实测"
ls -lh "$H"
```

`--previous-manifest` 只允许绘图。脚本核对旧清单哈希和会话身份，仅用旧 CSV 的摘要验证归档完整性，重新从原生事件计算网格、时间和色标。新 CSV、PDF 和审计写入 `热图-实测/`。原目录保持不变。四组齐全时沿用第 7.2 节核对命令中的 Python 块，保留这里的 `H`。仅有旧混合 CSV 无法恢复新网格，直接删去模型列会保留旧时间窗。缺失实测证据时应在授权窗口内按新版流程开新会话采集。


## 8　仅通过终端人工复制获准文本

```bash
file="$D/NIC配对/配对algbw.csv"
"$PY" -m repair.plain "$file" --page 1
file="$D/热图/2x8-AG.csv"
"$PY" -m repair.plain "$file" --rows 100
"$PY" -m repair.plain "$file" --rows 100 --page 1
```

旧会话重绘后将上面的 `热图/` 改成 `热图-实测/`。逐页调整页号，另外三个热图同样处理。人工只复制 CSV 正文，表头一次，保留行序，不复制提示符、进度或内部路径。核对总页数、行数和规范化摘要。不复制日志、原始轨迹或主机信息，不传出 PDF。可在获准接收文本的个人电脑上重建图，继续保留配对标注。以下只在个人电脑执行，使用已有文本文件和本分支绘图代码。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install matplotlib==3.11.2
read -r -p '填入该 CSV 在现场显示的 SHA-256 摘要 ' HASH
.venv/bin/python -m repair.plain ./热图/2x8-AG.csv --check "$HASH"
.venv/bin/python -m repair.plot ./热图 --matched
```

逐个文件验证，摘要不一致时先按页定位遗漏。保留配对实验标签和验收情况。

## 9　无解、复测不达标和恢复

| 现象 | 操作 |
|---|---|
| `reference` | 没有 Final 落在参考范围。查看 `nearest`，查实际库、GID、XML 分派、运行负载和单位 |
| `ratio` | 有接近的 Final，但没有同 B 的 Initial 落在指定比值内。若之前只跑 cap，可用新的 full 会话覆盖其余 B。完整搜索仍无解则记录缺口 |
| `order`、`blocked` | 前者为当前配对接不上上一档的严格递增曲线，后者为之前某档已无可行前缀。检查两列和前一档，不能事后调换行序 |
| 正式结果偏离区间或不递增 | 查看 `assessment.json` 或 `export.json` 的 `failures`。保留全部结果和锁定的 XML。CV 高时排查噪声，若重新进行独立重复实验须一并报告 |
| `#wrong`、告警、丢 rank、分派错误、超时 | 检查该次命令、nccl-tests 输出、各节点 `$BASE/logs/<token>-<rank>.log` 或 `.log.gz`，对照实际库、XML、`NCCL_BUFFSIZE`、绑定和权限。不得将失败当 0 或跳过错误直接选优 |
| 轨迹不全、时钟越界、原生回执或网格不一致 | 停止该组出图。检查 `events/<组>-64/` 的原生 trace 报告、参与 rank、XML、缓冲区、时钟和物理轮次。已封存记录若不一致，保留原件核查。不得以模型、空白事件或带宽推算补齐 |
| 拓扑、UUID、清单或回执哈希变化 | 停止。核对分发版本和本次分配。新分配、新构建、不同缓冲策略使用新会话 |
| 空间不足 | 暂停启动，逐节点核对 `df -h`、`df -i` 和本次目录。每节点的 8 个 rank 日志审计成功后自动无损压缩并逐字节核验。原生轨迹在关闭后复用原归档策略。不要手动删审计文件、旧会话或他人文件 |

退出码 2 可表示没有可行曲线或复测未达标，请结合控制台与 JSON 判断。若是硬件检查或命令执行异常，先处理具体报错。监控只读查看 `cat /root/repair-a100/in-progress.json` 和 `df -h /root/repair-a100`。控制锁禁止两个任务同时启动。若 shell 中断，在所有参与容器里确认残余 MPI、nccl-tests 和 native 进程已退出、GPU 已释放、没有未完成的远端操作，复查本次回执和故障原因。**全部确认后**才在 gpu3 执行下列恢复操作。

```bash
source /root/repair-a100/Repair/env.sh
cat "$BASE/in-progress.json"
# 确认标记属于本次已彻底停止的任务后才移动
mv -n "$BASE/in-progress.json" "$BASE/interrupted-$(date +%s).json"
"$PY" -m repair.run preflight --nodes 2
```

四机任务把预检改为 `--nodes 4`。重新设置第 4.1 节的函数与会话参数，再执行被中断的相同命令。完整回执复核后复用，缺失回执的启动会获得新编号。若出现已封存证据不一致，保留现场并核查，不能手改哈希、删除不理想样本或直接覆盖。
