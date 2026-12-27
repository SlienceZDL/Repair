"""Decode the pinned VeriCCL in-place Simple XML subset, without synthesizing a schedule."""

from collections import Counter, defaultdict
from graphlib import TopologicalSorter
from xml.etree import ElementTree as ET

from .plan import OPS, M, require


MAX_TBS = 108


def thread_blocks(raw, case):
    """Count GPU-local TB objects, including send, receive and local work."""
    root = ET.fromstring(raw)
    require(len(root) == case.ranks and int(root.get("ngpus")) == case.ranks, "rank count")
    counts = []
    for rank, gpu in enumerate(root):
        require(gpu.tag == "gpu" and int(gpu.get("id")) == rank, "GPU order")
        require(len(gpu) and all(tb.tag == "tb" and int(tb.get("id")) == i
                                 for i, tb in enumerate(gpu)), "invalid TB ids")
        counts.append(len(gpu))
    return counts


def check_launch(raw, case):
    counts = thread_blocks(raw, case)
    peak = max(counts)
    require(peak <= MAX_TBS, f"{case.name} rank {counts.index(peak)} has {peak} TBs, limit {MAX_TBS}")
    return peak


def geometry(raw, case, buf):
    head = ET.fromstring(raw.split(b"\n", 1)[0] + b"</algo>")
    n, width = int(head.get("nchunksperloop")), int(head.get("nchannels"))
    d = case.mib * M
    require(
        head.tag == "algo"
        and head.get("coll") == OPS[case.op]
        and head.get("proto") == "Simple"
        and head.get("inplace") == "1"
        and head.get("ngpus") == str(case.ranks)
        and width in (1, 2, 4, 8)
        and (int(head.get("minBytes")), int(head.get("maxBytes"))) == (4 * M, 2048 * M + 1)
        and n > 0
        and d % (4 * n) == 0
        and (case.op != "ag" or n % case.ranks == 0)
        and buf in (4, 16, case.cap // 2, case.cap // 4),
        "wrong VeriCCL XML header or transfer configuration",
    )
    piece = d // n
    step = min(piece, buf * M // 2)
    require(piece % step == 0, "unexpected partial last round")
    return dict(
        chunks=n,
        channels=width,
        chunk_bytes=piece,
        step_bytes=step,
        passes=piece // step,
    )


class Replay:
    """Pair FIFO endpoints, then reconstruct each data version in happens-before order."""

    def __init__(self, raw, case):
        self.root = ET.fromstring(raw)
        self.case = case
        self.ranks = case.ranks
        self.width = int(self.root.get("nchannels"))
        self.chunks = int(self.root.get("nchunksperloop"))
        self.count = self.chunks // (self.ranks if case.op == "ag" else 1)
        self.steps, self.channel, self.incoming, self.paired = {}, {}, {}, {}
        self.tokens = Counter()
        require(
            len(self.root) == self.ranks and self.root.get("coll") == OPS[case.op],
            "wrong XML",
        )
        deps = {}
        sends, recvs = defaultdict(list), defaultdict(list)
        for r, gpu in enumerate(self.root):
            require(
                int(gpu.get("id")) == r
                and int(gpu.get("i_chunks")) == self.count
                and int(gpu.get("o_chunks")) == self.chunks,
                "rank or storage mismatch",
            )
            for b, tb in enumerate(gpu):
                src, dst, chan = (int(tb.get(k)) for k in ("recv", "send", "chan"))
                require(int(tb.get("id")) == b and 0 <= chan < self.width, "invalid TB")
                for j, step in enumerate(tb):
                    u = r, b, j
                    kind = step.get("type")
                    require(
                        kind in ("s", "r", "rrc", "cpy", "nop")
                        and step.get("cnt") == "1"
                        and int(step.get("s")) == j,
                        "unsupported instruction",
                    )
                    self.steps[u], self.channel[u] = step, chan
                    self.tokens[r, b, src, dst, chan, j, tuple(sorted(step.items()))] += 1
                    deps[u] = {(r, b, j - 1)} if j else set()
                    if step.get("depid") != "-1":
                        deps[u].add((r, int(step.get("depid")), int(step.get("deps"))))
                    if kind == "s":
                        sends[r, dst, chan].append(u)
                    elif kind in ("r", "rrc"):
                        recvs[src, r, chan].append(u)
        require(sends and sends.keys() == recvs.keys(), "unmatched FIFO")
        for link, outgoing in sends.items():
            incoming = recvs[link]
            require(
                all(len({u[1] for u in seq}) == 1 for seq in (incoming, outgoing)),
                "FIFO owners",
            )
            for s, t in zip(outgoing, incoming, strict=True):
                self.incoming[t], self.paired[s] = s, t
                deps[t].add(s)
        order = tuple(TopologicalSorter(deps).static_order())
        require(len(order) == len(self.steps), "missing dependency")
        self.replay(order)
        # A Simple FIFO with two outstanding chunks may stall the third send.
        for key, outgoing in sends.items():
            for t, s in zip(recvs[key], outgoing[2:], strict=False):
                deps[s].add(t)
        tuple(TopologicalSorter(deps).static_order())

    def slot(self, rank, buf, offset):
        if self.case.op == "ag" and buf == "i":
            offset += rank * self.count
        return rank, buf == "s", offset

    def replay(self, order):
        # addresses are kept as written. The memory key accounts for in-place aliasing.
        self.addresses, self.sources, self.producer = {}, {}, {}
        self.ops, self.ident, self.outputs = [], {}, {}
        memory, sent = {}, {}
        for rank in range(self.ranks):
            for pos in range(self.count):
                key = f"input-{rank}-{pos}"
                address = rank, "i", pos
                self.addresses[key] = address
                memory[self.slot(*address)] = key
                self.sources[key] = frozenset({rank * self.count + pos})
        self.initial = tuple(self.sources)
        for u in order:
            r, b, j = u
            step = self.steps[u]
            kind = step.get("type")
            if kind == "nop":
                continue
            if kind in ("s", "rrc", "cpy"):
                address = r, step.get("srcbuf"), int(step.get("srcoff"))
                local = memory[self.slot(*address)]
                require(self.addresses[local] == address, "ambiguous source alias")
            if kind == "s":
                sent[u] = local
                continue
            if kind == "cpy":
                reads = (local,)
            else:
                source = sent[self.incoming[u]]
                reads = (source, local) if kind == "rrc" else (source,)
            contributors = frozenset.union(*(self.sources[v] for v in reads))
            require(
                sum(len(self.sources[v]) for v in reads) == len(contributors)
                and len({z % self.count for z in contributors}) == 1,
                "duplicate or misaligned contribution",
            )
            name = f"r{r}-t{b}-s{j}"
            dst = r, step.get("dstbuf"), int(step.get("dstoff"))
            key = "v-" + name
            memory[self.slot(*dst)] = key
            self.addresses[key], self.sources[key], self.producer[key] = (
                dst,
                contributors,
                name,
            )
            self.ident[u] = name
            if kind != "cpy":
                self.ident[self.incoming[u]] = name
            self.ops.append((u, name, reads, key))
        for r in range(self.ranks):
            for p in range(self.chunks):
                key = memory[r, False, p]
                want = (
                    {p} if self.case.op == "ag" else {x * self.count + p for x in range(self.ranks)}
                )
                require(want == self.sources[key], "incorrect collective output")
                self.outputs[r, p] = key

    def paths(self):
        """Return each individual contribution's ordered (receiver, channel) hops."""
        routes = {k: {self.addresses[k][0]: ()} for k in self.initial}
        for u, _, reads, key in self.ops:
            r = u[0]
            hop = ((r, self.channel[u]),) if u in self.incoming else ()
            value = {s: path + hop for s, path in routes[reads[0]].items()}
            if len(reads) == 2:
                value.update(routes[reads[1]])
            routes[key] = value
        for pos in range(self.count):
            for src in range(self.ranks):
                off = pos + (src * self.count if self.case.op == "ag" else 0)
                for dst in range(self.ranks):
                    if src != dst:
                        yield routes[self.outputs[dst, off]][src]

    def native(self):
        """Create v5 state bindings for the existing instructions, preserving TB/step indices."""
        from vericcl.semantics.collective import OutputSlot
        from vericcl.xml.v5_model import (
            Address,
            Instruction,
            NativeBlock,
            NativeProgram,
            NativeStep,
            StoragePlan,
            Value,
        )
        from vericcl.xml.v5_program import _endpoints

        addresses = {k: Address(*a) for k, a in self.addresses.items()}
        values = {
            key: Value(
                key,
                addresses[key].rank,
                min(src) % self.count,
                src,
                self.producer.get(key),
            )
            for key, src in self.sources.items()
        }
        instructions = []
        for i, (u, name, reads, key) in enumerate(self.ops):
            copy = u not in self.incoming
            kind = "copy" if copy else "rrc" if len(reads) == 2 else "send"
            instructions.append(
                Instruction(
                    name,
                    kind,
                    reads,
                    key,
                    u[0],
                    -1 if copy else self.incoming[u][0],
                    -1 if copy else self.channel[u],
                    0,
                    tuple(range(self.ranks)),
                    frozenset(self.producer[v] for v in reads if v in self.producer),
                    float(i),
                )
            )
        slots = [
            {r: int(g.get(attr)) for r, g in enumerate(self.root)}
            for attr in ("i_chunks", "o_chunks", "s_chunks")
        ]
        plan = StoragePlan(
            values,
            self.initial,
            tuple(instructions),
            addresses,
            {OutputSlot(*s): v for s, v in self.outputs.items()},
            *slots,
            (),
            1,
        )
        refs = {
            (op.operation_id, r): (src, dst)
            for op in instructions
            for r, _, _, _, _, src, dst in _endpoints(op, plan)
        }
        blocks = []
        for r, g in enumerate(self.root):
            for b, t in enumerate(g):
                steps = []
                for j, s in enumerate(t):
                    op = self.ident.get((r, b, j), "")
                    src, dst = refs[op, r] if op else (None, None)
                    steps.append(
                        NativeStep(
                            f"e{r}-{b}-{j}",
                            op,
                            s.get("type"),
                            src,
                            dst,
                            int(s.get("depid")),
                            int(s.get("deps")),
                            s.get("hasdep") == "1",
                        )
                    )
                blocks.append(
                    NativeBlock(
                        r,
                        b,
                        int(t.get("chan")),
                        int(t.get("send")),
                        int(t.get("recv")),
                        tuple(steps),
                    )
                )
        return plan, NativeProgram(self.ranks, self.width, self.chunks, tuple(blocks), *slots)
