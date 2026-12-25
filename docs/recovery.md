# 恢复已结束的 2×8 AG 试跑

适用于已部署旧版 VeriCCL `48a4168` 的容器。旧会话 `smoke` 失败后，依次执行下文步骤。**只升级已正常结束的部署**时，确认各机无活动任务、无遗留所有权、无 `in-progress.json` 后，执行第 2 节和第 3 节末尾的工作端更新，跳过针对失败任务的操作。随后使用[新会话](reuse.md)。第一次部署请看[部署页](setup.md)。任何一步失败都先停在该步。只在本人已获准且手动登录的容器内操作。实验文件、地址、凭据和归档留在现场，对外只允许手动复制获准的终端明文。

旧版第二次校准会再次收集回放中出现的并发组合。逐流拟合和重复确认使测量数继续增加，可能在获取首条必需的原生轨迹前耗尽整轮 28,800 秒在线预算。`required_trace_incomplete` 与 `online budget exhausted` 同时出现时，先查预算。`poor_fit` 和 `needs_confirmation` 是逐流诊断，不能用其条数直接推算失败链路数。`coverage=partial` 也不等于原生轨迹缺失。

新版限制并发补测，保留逐链路主测、原生轨迹、验证和修复。校准探针逐轮过滤离群值，CV 上限为 8%，拟合相对残差上限为 15%，有缺口的物理尺寸另做独立补测。[测量规则](method.md#33-在线校准与验证)说明过滤、补测及覆盖边界。

## 1　确认旧任务已结束

在 **gpu2 和 gpu3** 各做一次只读检查。核对身份、旧任务对应进程和 GPU 状态，确认没有其他控制器、远端探针或未完成的清理工作。若有存疑的作业、设备隔离记录或尚未结束的会话，停止恢复，不杀进程、不删除锁和所有权记录。

```bash
cd /root/repair-a100
cat identity
df -h .
ps -eo pid,ppid,etime,args | grep -E '[r]epair.run|[v]ericcl-(probe|native)|[m]pirun|[o]rted|[a]ll_(gather|reduce)_perf'
nvidia-smi
```

下文只在 **gpu3 的同一个专用 Bash** 中执行。先确认输出下只有本次失败的一个目录。多次运行时按日志明确选取对应目录，核对标记与该次运行是否一致，不按时间猜测。

```bash
source /root/repair-a100/Repair/env.sh
runs=( "$BASE"/runs/smoke/cases/ag-2x8-64/b4-k4/examples/solve/output/s* )
printf '%s\n' "${runs[@]}"
if (( ${#runs[@]} == 1 )) && [[ -d "${runs[0]}" ]]; then
    export RUN="${runs[0]}"
else
    unset RUN
    echo '请先按日志核实唯一的 RUN 目录' >&2
fi
head -c 1600 "${RUN:?}/run-summary.json"
cat "$RUN/reports/calibration-resource-state.json"
tail -n 1 "$RUN/events.jsonl" | cut -c1-500
if [[ -f "$BASE/in-progress.json" ]]; then cat "$BASE/in-progress.json"; fi
du -sh "$RUN"/models/{probes,probe-sessions} "$RUN/jobs"
du -sh "$RUN"
```

确认 `run_finalized`、`active_jobs=[]`，且 `cleanup_confirmed`、`gpu_released`、`safe_to_continue` 均为 true。**保留旧会话**。下面不使用旧模型、不覆盖旧输入，也不在旧会话续跑。

## 2　更新控制端，保留旧清单

两份代码一起升级。要求旧版构建曾通过校验，且当前运行库、Python、VeriCCL 与二进制均未变更。以下命令只拉取代码，核对目标提交继承自 `48a4168`。若两份代码和清单均已更新，可从第 3 步继续。记录打印的备份目录和提交号。私有库需要已有的只读权限。

```bash
source /root/repair-a100/Repair/env.sh
(
    set -eu
    cd "$BASE/Repair"
    exec 9>>"$BASE/controller.lock"
    flock -n 9
    test "$(git remote get-url origin)" = https://github.com/SlienceZDL/Repair.git
    git diff --exit-code HEAD --
    SRC="$BASE/VeriCCL"
    PIN=9057c7a4f52636447b4157a0c28da159269f7ba3
    test "$(git -C "$SRC" rev-parse HEAD)" = 48a4168b25de1711ea60f63df57c7bccf9d23305
    git -C "$SRC" diff --exit-code HEAD --
    "$PY" -m repair.site files gpu3
    if ! git -C "$SRC" cat-file -e "$PIN^{commit}" 2>/dev/null; then
        git -C "$SRC" fetch --no-tags https://github.com/SlienceZDL/VeriCCL.git \
            refs/heads/feature/v5-subtopology-calibration
    fi
    git -C "$SRC" merge-base --is-ancestor HEAD "$PIN"
    backup=$(mktemp -d "$BASE/kit-backup.XXXXXXXX")
    echo "$backup"
    git rev-parse HEAD | tee "$backup/repair.before"
    git -C "$SRC" rev-parse HEAD | tee "$backup/vericcl.before"
    git pull --ff-only origin main
    git rev-parse HEAD
    test "$("$PY" -c 'from repair.plan import PIN; print(PIN)')" = "$PIN"
    git -C "$SRC" switch --detach "$PIN"
    git -C "$SRC" diff --exit-code HEAD --
    source ./env.sh
    "$PY" -m unittest discover -s tests
    "$PY" -m repair.check
    mv "$BASE/manifest.json" "$backup/"
    if [[ -f "$BASE/stage.tar" ]]; then mv "$BASE/stage.tar" "$backup/"; fi
    "$PY" -m repair.site manifest
)
```

若使用批准的只读镜像或已有浅克隆，先在容器内核实来源，按该来源执行相同的快进更新。旧版 `stage.tar` 不可复用。`manifest` 会检查 Python、两个传输脚本、动态库与目标二进制。若磁盘少于 32 GiB，先在本私有目录内安排足够空间，不清理他人目录。本次升级不需要重新编译 CUDA。若旧清单、原生栈或 Git 状态检查失败，先核对版本，不覆盖原部署。

## 3　核对关闭状态并原地更新 gpu2

以下命令仅在人工确认第 1 步后执行。程序先在独占锁内核对失败任务、最终事件、校准和各次启动的释放回执，再将匹配的残留标记改名留证。若原标记已经移走，则保持原状。

```bash
source /root/repair-a100/Repair/env.sh
"$PY" - <<'PY'
import fcntl, os, uuid
from pathlib import Path
from repair.plan import BASE, read, require
from repair import site, space
site.controller(maintenance=True)
with (BASE / "controller.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    root, case = space.locate(str(Path(os.environ["RUN"]).relative_to(BASE)))
    expected = BASE / "runs/smoke/cases/ag-2x8-64/b4-k4/examples/solve/output"
    require(root.parent == expected, "unexpected run")
    require(read(root/"run-summary.json")["stop_reason"] == "no_qualified_baseline", "different failure")
    space.check_launches(root, space.closed(root))
    marker = BASE / "in-progress.json"
    if marker.exists():
        require(not marker.is_symlink() and read(marker) == dict(
            session="smoke", phase="solve", case=case.name, profile="pilot"), "different task")
        print(marker.rename(BASE / ("interrupted-" + uuid.uuid4().hex + ".json")))
    print("Closed", root)
PY
```

仅对曾经成功部署且已核对身份的 gpu2 执行增量更新。它先校验旧清单与旧程序，随后从 gpu3 单向复制新版脚本和清单。本次允许升级的 VeriCCL 文件限于 [site.py](../repair/site.py) 中 `CORE_UPGRADE` 列出的 8 个 Python 模块。原文件保存在工作端 `kit-backup.*/old/` 和 `kit-backup.*/old-core/` 下。旧 `runs`、所有权记录、动态库和 CUDA 构建保持原位。遇到校验不符请保留备份，核对两个节点的版本和原生文件，停止启动任务。新工作端使用 [stage](setup.md)，不要对已有目录再次执行 `stage`。若四机实验还要使用已部署同一原生栈的 gpu0 或 gpu1，确认空闲后逐台运行相同的 `refresh` 命令，改为该工作端的名称。

```bash
"$PY" -m repair.site refresh gpu2
```

## 4　检查拟合分布并压缩旧证据

```bash
"$PY" -m repair.space fits "$RUN"
"$PY" -m repair.space inspect "$RUN" --workers
df -h "$BASE"
```

`fits` 在控制端流式读取组件记录。关注 `poor_max_error` 的互斥误差区间、`by_mode_width` 的单流和并发差异、`poor_scope` 的机内和跨机分布、`pending_confirmation_segments` 的确认残差。`worst_fits` 列出最多 10 项最大残差和对应的流。节点编号按 rank 排序，双机时 0 对应 gpu2，1 对应 gpu3。旧报告缺少某项时不能补作合格。新运行还会打印 `launch_vectors` 和 `refit-*.json` 摘要。

`inspect` 中 `raw_bytes` 是仍在原位、符合压缩条件的大文件总量。确认目录正确后执行下列命令。压缩和校验耗时取决于存储吞吐，建议使用稳定的终端会话。若只处理 gpu3，可省去 `--workers`。工作端压缩在各自容器内执行，只返回统计。

```bash
"$PY" -m repair.space pack "$RUN" --workers &&
"$PY" -m repair.space verify "$RUN" --workers &&
"$PY" -m repair.space inspect "$RUN" --workers
du -sh "$RUN"
df -h "$BASE"
```

- 只处理已结束且已确认释放的指定 run。逐批压缩样本、探针结果、原生计时、采集辅助进程标准输出和部分轨迹。每批最多 2,048 个文件、通常不超过 256 MiB，单个超大文件独立成批。临时空间至少需本批原始体积加 512 MiB。小于 4 KiB 的文件保留原位。
- 每批先写入 `raw-archives/`，逐文件解压重算 SHA-256，校验成功且归档小于原始文件后才发布。仅移除与记录一致、已有可验证副本的原文件。模型、XML、配置、诊断、清理回执和验收记录仍在原位。`packed` 和 `saved_bytes` 为本次处理的文件数和净节省的文件字节数，实际可用空间以 `df` 为准。
- 中断后先 `verify`，再对同一目录重跑 `pack`。损坏、所有权冲突、未知清理状态和符号链接风险都会阻止相应操作。不要手工删除归档。若要在原路径读取旧样本，先按原始体积预留空间，再执行 `"$PY" -m repair.space restore "$RUN" --workers`。恢复保留归档，遇到不同内容的同名文件会停止。
- 后续结束的求解和热图采样自动执行归档。此举降低累计占用。运行期间仍需容纳本次求解的未归档文件，单次写入或磁盘配额变化可能越过余量。脚本在原生批次和调度启动前检查各节点，gpu3 低于 32 GiB 或其他参与节点低于 12 GiB 时停止启动。按试跑峰值和归档后的增量分批安排，不直接据一个压缩比估计整套实验。

## 5　用新会话重试

确认 gpu2、gpu3 均可独占 8 卡。下面的 `smoke2` 必须是新会话。已有同名目录时同时更改所有会话名，不复用旧的 `run_smoke.sh`。

```bash
source /root/repair-a100/Repair/env.sh
test ! -e "$BASE/runs/smoke2" &&
"$PY" -m repair.run preflight --nodes 2 &&
"$PY" -m repair.run all --profile pilot --session smoke2 --case ag-2x8-64 &&
"$PY" -m repair.plot "$BASE/runs/smoke2/热图"
```

```bash
"$PY" -m repair.run status --session smoke2 --case ag-2x8-64
case_dir="$BASE/runs/smoke2/cases/ag-2x8-64/b4-k4"
"$PY" -m repair.space fits "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["run"])' "$case_dir/pair.json")"
du -sh "$BASE/runs/smoke2"
df -h "$BASE"
```

成功应有 1 对封存的 XML、`selected`、`timed` 和 `heat`。用 `pair.json` 中的 `calibration`、`refits`、`sides` 和 `failures` 区分补测前的诊断与最终覆盖。检查 `rounds`、`changed`、两侧轨迹、XML 哈希、实机正确性和独立带宽。修复可能保留基线。若再失败，按第 1 步选中新的 run，并对已关闭的任务执行 `fits`。持续漂移先检查现场干扰和链路状态，必要时用独立会话重测。请保留原记录。

试跑仅验证一组流程，正式的多尺寸选择和独立验收继续按[运行页](run.md)与[选优页](selection.md)执行。
