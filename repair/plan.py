"""Pure input generation. D always denotes the size printed by nccl-tests."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

PIN = "9057c7a4f52636447b4157a0c28da159269f7ba3"
BASE = Path("/root/repair-a100")
SRC = BASE / "VeriCCL"
MPI = Path("/usr/local/mpi")
CUDA = Path("/usr/local/cuda-12.4")
LIB = BASE / "rt/build/lib"
PY = BASE / "env/bin/python"
BIN = BASE / "bin"
M = 1 << 20
STEP_FLOOR = 128 << 10
SIZES = (4, 16, 64, 256, 1024, 2048)
HOSTS = {2: ("gpu2", "gpu3"), 4: ("gpu0", "gpu1", "gpu2", "gpu3")}
OPS = {"ag": "allgather", "ar": "allreduce"}
NETWORK = ",".join("mlx5_bond_" + str(i) for i in range(1, 5))
FILES = ("topology", "atom", "sketch", "runtime")
PROFILES = ("standard", "wide", "extended", "pilot")


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


@dataclass(frozen=True)
class Trial:
    buf: int
    tiles: int
    strategy: str = "portfolio"
    width: int = 0

    @property
    def name(self):
        suffix = f"-{self.strategy}-c{self.width}" if self.width else ""
        return f"b{self.buf}-k{self.tiles}{suffix}"

    def args(self, profile):
        return self.buf, self.tiles, profile == "pilot", self.strategy, self.width


@dataclass(frozen=True)
class Case:
    op: str
    nodes: int
    mib: int

    def __post_init__(self):
        require(self.op in OPS and self.nodes in HOSTS and self.mib in SIZES, "invalid workload")

    @property
    def group(self):
        return f"{self.op}-{self.nodes}x8"

    @property
    def name(self):
        return f"{self.group}-{self.mib}"

    @property
    def ranks(self):
        return self.nodes * 8

    @property
    def total(self):
        return self.mib * M // (self.ranks if self.op == "ag" else 1)

    @property
    def cap(self):
        return 4 if self.op == "ag" else 16

    @property
    def tile_counts(self):
        shard = self.total // (8 if self.op == "ar" else 1)
        order = (1, 2, 4, 8, 16) if self.mib <= 16 else (8, 4, 16)
        return tuple(k for k in order if shard // k >= STEP_FLOOR)

    def trials(self, profile):
        require(profile in PROFILES, "unknown profile")
        # Each independent solve keeps the same buffer for both sides.
        if profile == "pilot":
            return [Trial(self.cap, 1 if self.mib == 4 else 4)]
        buffers = (
            (self.cap,) if profile == "standard" else ((4, 2, 1) if self.op == "ag" else (16, 8, 4))
        )
        plan = [Trial(b, k) for b in buffers for k in self.tile_counts]
        if profile == "standard":
            return plan
        # Keep separate workflows for the historical shapes. The portfolio
        # alone may drop them before the external nccl-tests comparison.
        strategy = "rail" if self.op == "ag" else "tree"
        tiles = 8 if self.group == "ag-2x8" else 16
        if tiles in self.tile_counts:
            for width in (8, 4):
                plan.append(Trial(self.cap, tiles, strategy, width))
        if profile == "extended":
            families = ("rail",) if self.op == "ag" else ("tree", "rail")
            for b in buffers[:2]:
                for family in families:
                    for k, width in ((1, 1), (2, 2), (4, 4), (8, 4), (8, 8), (16, 4), (16, 8)):
                        if k not in self.tile_counts:
                            continue
                        variant = Trial(b, k, family, width)
                        if variant not in plan:
                            plan.append(variant)
        return plan


CASES = {c.name: c for op in OPS for n in HOSTS for s in SIZES for c in [Case(op, n, s)]}


def topology(nodes):
    ports, links, groups, local = [], [], [], []
    for h in range(nodes):
        ranks = list(range(h * 8, h * 8 + 8))
        groups.append(dict(id=h, ranks=ranks, gateways=ranks))
        for direction in ("tx", "rx"):
            for i in range(1, 5):
                ports.append(dict(id=f"h{h}b{i}-{direction}", kind="nic", capacity_bytes_per_us=25000))
            for i in ranks:
                ports.append(
                    dict(id=f"nv{i}-{direction}", kind="switch_port", capacity_bytes_per_us=300000)
                )
    for i in range(nodes * 8):
        local.append(
            dict(
                rank=i,
                copy=dict(alpha_us=0.3, beta_us_per_byte=1 / 700000),
                reduce=dict(alpha_us=0.5, beta_us_per_byte=1 / 500000),
            )
        )
        for j in range(nodes * 8):
            same = i // 8 == j // 8
            if i == j or (not same and i % 8 != j % 8):
                continue
            rail = i % 8 // 2 + 1
            resources = (
                [f"nv{i}-tx", f"nv{j}-rx"] if same else [f"h{i // 8}b{rail}-tx", f"h{j // 8}b{rail}-rx"]
            )
            links.append(
                dict(
                    src=i,
                    dst=j,
                    resources=resources,
                    max_channels=8,
                    alpha_us=2.0 if same else 6.0,
                    beta_us_per_byte=1 / (300000 if same else 25000),
                    physical_path=["gpu", "nvswitch", "gpu"]
                    if same
                    else ["gpu", "pcie", "roce", "pcie", "gpu"],
                )
            )
    return dict(
        name=f"A100 {nodes}x8 NVSwitch RoCE",
        ranks=nodes * 8,
        nodes=groups,
        directed_links=links,
        shared_resources=ports,
        local_costs=local,
    )


def environment(buf):
    return dict(
        LD_LIBRARY_PATH=f"{LIB}:{BASE}/native/build/lib:{MPI}/lib:{CUDA}/lib64:/usr/local/nvidia/lib64",
        NCCL_IB_HCA=NETWORK,
        NCCL_IB_GID_INDEX="3",
        NCCL_IB_DISABLE="0",
        NCCL_SOCKET_IFNAME="bond0",
        NCCL_BUFFSIZE=str(buf * M),
        NCCL_PROTO="Simple",
        NCCL_ALGO="MSCCL,RING",
        OMPI_MCA_pml="ob1",
        OMPI_MCA_btl="tcp,self,vader",
        OMPI_MCA_oob_tcp_if_include="bond0",
        OMPI_MCA_btl_tcp_if_include="bond0",
    )


def step_grid(op, buf):
    """A physical step ladder shared across all message sizes and both operators."""
    require(op in OPS, "unknown operator")
    cap = buf * M // 2
    return [1 << i for i in range(STEP_FLOOR.bit_length() - 1, cap.bit_length())]


def documents(c, buf, tiles, pilot=False, strategy="portfolio", width=0):
    require(buf in (1, 2, 4, 8, 16) and buf <= c.cap and tiles in c.tile_counts, "trial")
    parts = tiles * (8 if c.op == "ar" else 1)
    piece = c.total // parts
    size = c.mib * M
    step = buf * M // 2
    passes = math.ceil(piece / step)
    channels = [tiles] if tiles < 4 else [w for w in (2, 4, 8) if w <= tiles]
    if width:
        require(
            width in channels and strategy in (("rail",) if c.op == "ag" else ("rail", "tree")),
            "fixed plan",
        )
        channels = [width]
    else:
        require(strategy == "portfolio", "missing width")
    coll = dict(operator=OPS[c.op], datatype="float32", inplace=True)
    if c.op == "ar":
        coll["reduction_op"] = "sum"
    cal = dict(
        enabled=True,
        granularity="per_link",
        payload_sizes=step_grid(c.op, buf),
        mode_policy="observed",
        mode_passes=2,
        mode_limit=16 * c.nodes,
        launches=10,
        warmup_iterations=10,
        timed_iterations=64,
        max_cv=0.08,
        max_rounds=3,
        max_relative_fit_error=0.15,
        job_timeout_s=3600,
        chain_max_bytes=16 * M,
        chain_steps=8,
    )
    low, high = size, size + 1
    if passes >= 2 and piece % step == 0:
        cal.update(
            round_calibration="grouped", round_reference="bracketed" if passes == 2 else "repeated"
        )
        low, high = size // passes, max(size, 3 * size // passes) + 1
    sketch = dict(
        collective=coll,
        hyperparameters=dict(total_size_bytes=c.total, slice_size_bytes=piece),
        solver=dict(
            backend="scip",
            cpu_budget=8,
            max_channels=max(channels),
            channel_candidates=channels,
            max_threads_per_model=4,
            max_parallel_models=2,
            per_model_timeout_s=180,
            solver_seed=0,
            bdd_backend="cudd",
        ),
        budgets=dict(
            cleanup_reserve_s=15,
            max_initial_synthesis_s=7200,
            max_run_wall_s=86400,
            max_tuning_rounds=1 if pilot else 12,
            max_repair_per_round_s=900,
            max_repair_total_s=9600,
            max_offline_validation_per_round_s=3600,
            max_offline_validation_total_s=21600,
            max_online_validation_per_round_s=28800,
            max_online_validation_total_s=57600,
        ),
        tolerances=dict(absolute=1e-5, relative=1e-5),
        calibration=cal,
        trace_and_measure=dict(
            enabled=True,
            pairs=20,
            max_rounds=3,
            max_cv=0.05,
            min_relative_gain=0.0,
            warmup_iterations=5,
            timed_iterations=20,
            trace_capacity_bytes=8 * M + 40,
            job_timeout_s=1800,
            initial_shortlist=12,
        ),
        runtime_compatibility=dict(enabled=True),
        symbolic=dict(enabled=True, loop_iterations=max(3, passes), max_hotspot_candidates=8),
        repair=dict(
            replay_selection=True,
            refinement_factors=[f for f in (2, 4) if piece // f >= STEP_FLOOR],
            candidate_batch_size=4,
            analysis_batch_size=8,
            hotspot=dict(max_hotspots=8, bucket_count=64),
        ),
        history=dict(schedule_reuse=False, calibration_reuse=False),
    )
    runtime = dict(
        protocol="Simple",
        tb_layout="separate",
        output_homes="causal",
        device_memory_budget_bytes=64 * (1 << 30),
        scratch_bytes_per_rank=4 * (1 << 30),
        rank_map=mapping(c),
        paths=dict(
            cuda_home=str(CUDA),
            mpi_bin=str(MPI / "bin"),
            vericcl_driver=str(BASE / "probe/build/bin/vericcl-probe"),
            vericcl_native=str(BASE / "native/build/bin/vericcl-native"),
        ),
        environment=environment(buf),
        control=dict(port=39517),
        xml_size_range=dict(min_bytes=low, max_bytes=high),
    )
    atom = dict(
        synthesis_method="hierarchy",
        strategies=dict(symmetric_sketch=strategy, shortest_paths=True),
        replication=dict(enabled=False),
    )
    return dict(topology=topology(c.nodes), sketch=sketch, runtime=runtime, atom=atom)


def make_inputs(folder, c, buf, tiles, pilot=False, strategy="portfolio", width=0):
    result = {}
    for key, obj in documents(c, buf, tiles, pilot, strategy, width).items():
        path = folder / (key + ".json")
        if path.exists():
            require(read(path) == obj, f"input changed: {path}")
        else:
            write(path, obj)
        result[key] = path
    return result


def addresses():
    # Only the controller knows the mapping. Offline configuration tests use aliases.
    import ipaddress
    import os

    names = HOSTS[4]
    if os.getenv("REPAIR_ON_SITE") != "1":
        return {name: name for name in names}
    data = read(BASE / "hosts.json")
    require(
        sorted(data) == list(names) and len(set(data.values())) == 4,
        "need four distinct bond0 addresses",
    )
    for value in data.values():
        ip = ipaddress.IPv4Address(value)
        require(
            str(ip) == value and not (ip.is_loopback or ip.is_multicast or ip.is_unspecified),
            "expected container bond0 IPv4",
        )
    return data


def placement(nodes, hosts=None):
    hosts = tuple(hosts) if hosts is not None else HOSTS[nodes]
    require(len(hosts) == len(set(hosts)) == nodes and set(hosts) <= set(HOSTS[4]), "rank hosts")
    return hosts


def mapping(case, hosts=None):
    hosts = placement(case.nodes, hosts)
    ips = addresses()
    return [dict(rank=i, host=ips[hosts[i // 8]], device=i % 8) for i in range(case.ranks)]
