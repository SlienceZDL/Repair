# A100 上的 VeriCCL 修复与带宽实验

**[部署、批量跑分、筛选与绘图](docs/nic.md)**　·　[下载 XML 包](xml/vericcl-pairs.zip)　·　[配对与参数](xml/pairs.csv)　·　[合成和验证方法](synthesis/README.md)　·　[历史参考](references/README.md)

本次从 node3、node4、node131 和 node132 的 **1020 条有效修复记录**中，按内容去重得到 **136 份 VeriCCL XML**，其中 **95 份至少一次被采纳为 Final**。保留 **302 对有方向的 Initial → Final**。一份 XML 可以参与多次独立求解，也可以在不同求解里担任不同角色。配对必须出自同一次求解。

| 算子与规模 | 4 MiB | 16 MiB | 64 MiB | 256 MiB | 1 GiB | 2 GiB | 合并去重对数 | 不同 Final | 不同 XML |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AG 2×8 | 35 | 36 | 25 | 17 | 34 | 44 | 77 | 20 | 22 |
| AG 4×8 | 35 | 35 | 39 | 29 | 44 | 44 | 80 | 20 | 22 |
| AR 2×8 | 52 | 47 | 39 | 40 | 41 | 42 | 80 | 28 | 48 |
| AR 4×8 | 50 | 44 | 47 | 47 | 44 | 36 | 65 | 27 | 44 |

六个尺寸列按**合成时的尺寸**统计各自不同的有向对。同一对可在多档出现。合成尺寸与测试尺寸可以不同。默认对每组全部 XML 跑六档，开启提前停止后按需测试。

以目标机 nccl-tests 的 in-place algbw 为准。默认 `fastest` 逐点选筛选中位数最高的 Final，`strict` 同时要求参考带宽偏差、提升比和双列严格递增。共用筛选数据，各自锁定同次求解中的前后调度，独立复测。热图使用入选的 64 MiB 原件及相同缓冲区，取自现场 MSCCL 设备轨迹。

**节省筛选时间**　按[现场指南第 4.1 节](docs/nic.md#early-stop)开新会话，设 `POLICY=first`（等价于 `--early-stop`）。优先寻找满足全部条件的六档曲线。若该组无解，自动复用已测数据，仅取消提升倍数区间，仍要求 Final 在参考值 ±5% 内且修复前后两列各自严格递增。找到第一套合格配对即停，`nicrun all` 继续独立复测和采集热图。正式复测时倍数越界只记录提示。提前停止可能错过更快的候选。

在仓库根目录可用 Python 3.12 检查交付物与启动数，无需 GPU。实机命令只在已获授权的容器内执行，禁止将目标机文件外传。

```bash
python3.12 -m repair.nic_catalog
python3.12 -m repair.nic plan --buffers full
python3.12 -m repair.nic plan --buffers full --early-stop
```

分支名仍为 `nicusage-backup`。本版使用针对 24 个工作负载重新合成的调度，旧编号和旧会话不能直接沿用。[旧版本](https://github.com/SlienceZDL/Repair/tree/adae3be77842cf568fc8c5671ac2a8763759974f) 留在 Git 历史中。[main](https://github.com/SlienceZDL/Repair/tree/main) 提供在目标机上另行校准与合成的独立流程。
