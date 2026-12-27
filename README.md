# A100 上的 VeriCCL 实验

| 实验目标 | 入口 | 运行范围 |
|---|---|---|
| 优先复测 4 MiB，比较四种新调度与原始对照 | [小消息调度与实测](docs/latency.md) · [80 份 XML](xml/vericcl-latency.zip) · [求解与修复索引](xml/latency-jobs.csv) | 2×8、4×8 的 AG/AR，单尺寸或全尺寸，分别保存同轮两列带宽 |
| 逐份测量 SyCCL 与 VeriCCL，比较六组双机和四机高分 | [逐份复测与终端回传](docs/survey.md) · [XML 索引](xml/survey-catalog.csv) · [SyCCL 包](xml/syccl-survey.zip) | 43 份 SyCCL、194 份 VeriCCL，219 份可试跑。峰值与可重复性分别报告 |
| 检验 Initial 或 Final 的 in-place algbw 能否达到同尺寸 SyCCL | [单份调度指南](docs/rail.md) · [XML 包](xml/vericcl-rail.zip) · [求解记录](xml/rail-jobs.csv) | 新批次 64 份 XML，24 个测试点，独立复测 |
| 对比修复前后带宽与实测拥塞热图 | [配对实验指南](docs/nic.md) · [原包](xml/vericcl-pairs.zip) · [原配对](xml/pairs.csv) | 合并两批后的 178 份 XML，284 个有向对。热图复用各组 64 MiB 的正式 XML |

默认 `--buffers cap` 固定 AG 4 MiB、AR 16 MiB。全场统一用 4 MiB 或 16 MiB 时指定 `--buffers 4` 或 `--buffers 16`，每种配置独立建会话。三条路径均按单卡最多 108 个 TB 执行，自动跳过旧包中的 6 份超限文件。现有部署先按[升级及工作端同步](docs/nic.md)操作。

在仓库根目录用 Python 3.12 查看计划，无需 GPU。

```bash
python3.12 -m repair.survey plan --buffers cap
python3.12 -m repair.rail plan --case ag-2x8-4 --buffers cap --early-stop
python3.12 -m repair.nic_catalog
python3.12 -m repair.nic plan --buffers cap --early-stop
```

[运行时与符号复核](xml/rail-checks.csv) · [发送队列比较](references/rail-structure.csv) · [历史实测参考](references/README.md) · [原合成方法](synthesis/README.md)

本分支 `nicusage-backup` 提供已合成候选和现场实验工具。当前证据覆盖开发机上的生成及验证，A100 上的达标情况由现场结果给出。[main](https://github.com/SlienceZDL/Repair/tree/main) 提供在目标机另行校准与合成的流程。
