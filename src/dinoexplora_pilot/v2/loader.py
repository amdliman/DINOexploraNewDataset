"""V2 Stage 4 loader instrumentation: per-worker stack-cache counters, per-miss read times, memory and benchmarks.

V1's whole-stack loader is unchanged: :class:`TimedStackCache` is V1's :class:`~dinoexplora_pilot.views.StackCache`
(same keys, LRU order and byte cap) that also times every miss, and :class:`InstrumentedSteps` returns V1's batch of an
update together with the worker's cache counters and memory. Batch contents and digests are therefore unchanged. Each
DataLoader worker holds its own cache, as in V1.

- :func:`memory_limits` records the job's memory limit (cgroup v2/v1 and the Slurm variables).
- :func:`loader_benchmark` runs the loader alone (no GPU work) at a given cache cap.
- :func:`page_cache_check` tests whether ``posix_fadvise(POSIX_FADV_DONTNEED)`` evicts a stack from the page cache,
  by timing, and splits a miss into its read, SHA-256 check and decode.

.. code-block:: python

    cache = TimedStackCache(int(2.5e9))
    sampler = QuartetSampler(manifest, "physical_fixed", 0, 32, (3e6, 3e7), cache)
    rows, reads = loader_benchmark(sampler, updates=150, workers=8, label="a")
"""

import hashlib
import os
import resource
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from dinoexplora_pilot.views import QuartetBatch, QuartetSampler, Stack, StackCache, load_stack

SLURM_MEMORY = ("SLURM_JOB_ID", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_MEM_PER_GPU", "SLURM_CPUS_PER_TASK",
                "SLURM_CPUS_ON_NODE", "SLURMD_NODENAME")
SMAPS_FIELDS = {"Rss": "rss_bytes", "Pss": "pss_bytes", "Private_Clean": "private_clean_bytes",
                "Private_Dirty": "private_dirty_bytes"}


def drop_pages(path: Path | str) -> None:
    """Ask the kernel to drop a file's clean pages from the page cache (``POSIX_FADV_DONTNEED``).

    .. code-block:: python

        drop_pages(view["path"])
    """
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


class TimedStackCache(StackCache):
    """V1's byte-limited LRU stack cache that times every miss (and can evict the file's pages before reading it).

    Parameters
    ----------
    max_bytes : int
        Cache cap per process (V1: ``views.cache_bytes``).
    evict_pages : bool
        Drop the file's pages before every miss, so each read comes from Lustre (benchmark only).

    .. code-block:: python

        cache = TimedStackCache(int(0.83e9))
        stack = cache.stack(view)
        cache.take_reads()   # [{'t_wall': ..., 'path': ..., 'seconds': ..., 'bytes': ...}]
    """

    def __init__(self, max_bytes: int, evict_pages: bool = False) -> None:
        super().__init__(max_bytes)
        self.evict_pages = bool(evict_pages)
        self.read_seconds = 0.0
        self.reads: list[dict[str, Any]] = []

    def stack(self, view: Mapping[str, Any]) -> Stack:
        """The view's verified stack: V1's hit or miss path; a miss is timed and recorded.

        .. code-block:: python

            stack = cache.stack(view)
        """
        if (str(view["path"]), str(view["file_sha256"])) in self._stacks:
            return super().stack(view)
        if self.evict_pages:
            drop_pages(view["path"])
        wall, started = time.time(), time.perf_counter()
        stack = super().stack(view)
        seconds = time.perf_counter() - started
        self.read_seconds += seconds
        self.reads.append({"t_wall": wall, "pid": os.getpid(), "path": str(view["path"]), "seconds": seconds,
                           "bytes": int(stack.meas.nbytes), "evicted_first": self.evict_pages})
        return stack

    def info(self) -> dict[str, Any]:
        """V1's counters plus the summed miss time.

        .. code-block:: python

            cache.info()["read_seconds"]
        """
        return super().info() | {"read_seconds": self.read_seconds}

    def take_reads(self) -> list[dict[str, Any]]:
        """The miss records since the last call (and forget them).

        .. code-block:: python

            reads = cache.take_reads()
        """
        reads, self.reads = self.reads, []
        return reads


def process_memory() -> dict[str, int]:
    """This process's peak RSS and current RSS, PSS and private bytes (``/proc/self/smaps_rollup``).

    RSS counts pages shared with the parent after ``fork``; the private bytes are the worker's own (its cache).

    .. code-block:: python

        process_memory()["private_bytes"]
    """
    out = {"max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}
    try:
        text = Path("/proc/self/smaps_rollup").read_text()
    except OSError:
        return out
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        if name in SMAPS_FIELDS:
            out[SMAPS_FIELDS[name]] = int(rest.split()[0]) * 1024
    out["private_bytes"] = out.get("private_clean_bytes", 0) + out.get("private_dirty_bytes", 0)
    return out


def _read_int(path: Path) -> int | str | None:
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else text


def memory_limits() -> dict[str, Any]:
    """The job's memory limit: Slurm variables, ``MemTotal``, and every cgroup level's limit, peak and current use.

    Returns
    -------
    dict[str, Any]
        ``slurm`` (environment), ``mem_total_bytes``, ``cgroup`` (one record per level, innermost first) and
        ``limit_bytes`` (the smallest numeric limit found, else None).

    .. code-block:: python

        memory_limits()["limit_bytes"]
    """
    out: dict[str, Any] = {"slurm": {k: os.environ.get(k) for k in SLURM_MEMORY}}
    try:
        meminfo = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        out["mem_total_bytes"] = int(meminfo["MemTotal"].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        out["mem_total_bytes"] = None
    levels = []
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        lines = []
    for line in lines:
        hierarchy, controllers, rel = line.split(":", 2)
        if hierarchy == "0":   # cgroup v2: walk from the process's group up to the root
            base, files = Path("/sys/fs/cgroup"), ("memory.max", "memory.high", "memory.peak", "memory.current")
        elif "memory" in controllers.split(","):
            base, files = Path("/sys/fs/cgroup/memory"), ("memory.limit_in_bytes", "memory.max_usage_in_bytes",
                                                         "memory.usage_in_bytes")
        else:
            continue
        here = base / rel.lstrip("/")
        while True:
            record = {"path": str(here), **{name: _read_int(here / name) for name in files}}
            if any(record[name] is not None for name in files):
                levels.append(record)
            if here == base:
                break
            here = here.parent
    out["cgroup"] = levels
    limits = [v for level in levels for k, v in level.items() if k in ("memory.max", "memory.limit_in_bytes")
              and isinstance(v, int) and v < 2 ** 60]
    out["limit_bytes"] = min(limits) if limits else None
    return out


def passthrough(sample: Any) -> Any:
    """The DataLoader collate function that leaves a sample unchanged (picklable for worker processes).

    .. code-block:: python

        DataLoader(dataset, batch_size=None, collate_fn=passthrough)
    """
    return sample


class InstrumentedSteps(torch.utils.data.Dataset):
    """V1's ``StepDataset`` (``dataset[t]`` = the sampler's batch of update ``t``) plus the worker's counters.

    ``dataset[t]`` is ``(batch, stats, reads)``: the unchanged V1 batch; this batch's cache hits, misses, evictions and
    build time with the worker's cumulative counters and memory; and the worker's miss records since its last batch.

    .. code-block:: python

        loader = DataLoader(InstrumentedSteps(sampler, 500), batch_size=None, sampler=range(0, 250),
                            num_workers=8, collate_fn=passthrough)
    """

    def __init__(self, sampler: QuartetSampler, n_steps: int) -> None:
        if not isinstance(sampler.cache, TimedStackCache):
            raise TypeError("InstrumentedSteps needs a sampler whose cache is a TimedStackCache")
        self.sampler, self.n_steps = sampler, int(n_steps)

    def __len__(self) -> int:
        return self.n_steps

    def __getitem__(self, step: int) -> tuple[QuartetBatch, dict[str, Any], list[dict[str, Any]]]:
        cache = self.sampler.cache
        before = cache.info()
        wall, started = time.time(), time.perf_counter()
        batch = self.sampler.batch(int(step))
        build = time.perf_counter() - started
        after = cache.info()
        info = torch.utils.data.get_worker_info()
        worker = info.id if info is not None else -1
        stats = {"step": int(step), "worker": worker, "pid": os.getpid(), "t_start": wall, "build_seconds": build,
                 **{f"batch_{k}": after[k] - before[k] for k in ("hits", "misses", "evictions", "read_seconds")},
                 **{f"cum_{k}": after[k] for k in ("hits", "misses", "evictions", "stacks", "bytes", "max_bytes")},
                 **process_memory()}
        reads = [r | {"step": int(step), "worker": worker} for r in cache.take_reads()]
        return batch, stats, reads


def loader_benchmark(sampler: QuartetSampler, updates: int, workers: int, label: str
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Iterate the loader alone over updates ``0 .. updates - 1`` and record when each batch arrives.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        One row per batch (the worker's stats and ``arrival_seconds`` in the main process) and one row per miss.

    .. code-block:: python

        rows, reads = loader_benchmark(sampler, 150, 8, "a: 2.5e9 B")
    """
    loader = torch.utils.data.DataLoader(InstrumentedSteps(sampler, updates), batch_size=None,
                                         sampler=range(updates), num_workers=workers, collate_fn=passthrough)
    rows, reads = [], []
    started = time.perf_counter()
    for step, (batch, stats, batch_reads) in zip(range(updates), loader, strict=True):
        rows.append(stats | {"source": label, "arrival_seconds": time.perf_counter() - started,
                             "examples": int(batch.x.shape[1])})
        reads += [r | {"source": label} for r in batch_reads]
        del batch
    return pd.DataFrame(rows), pd.DataFrame(reads)


def throughput(rows: pd.DataFrame, warm_from: int, step_seconds: Mapping[str, float], workers: int) -> dict[str, Any]:
    """Steady-state delivery of a loader-only run: rate, hit rate, worker cost and the wait implied at each step time.

    The rate counts the batches after ``warm_from`` over the time since the batch before it arrived. The implied wait
    per update at step time ``s`` is ``max(0, 1 / rate - s)``.

    .. code-block:: python

        throughput(rows, 50, {"global": 0.36, "global_patch": 0.45}, 8)
    """
    rows = rows.sort_values("step")
    window = rows[rows["step"] >= warm_from]
    before = rows[rows["step"] == warm_from - 1]
    origin = float(before["arrival_seconds"].iloc[0]) if len(before) else 0.0
    span = float(window["arrival_seconds"].max()) - origin
    rate = len(window) / span if span > 0 else float("nan")
    accesses = float(window["batch_hits"].sum() + window["batch_misses"].sum())
    out = {"updates": len(window), "warm_from": int(warm_from), "seconds": span, "batches_per_s": rate,
           "hit_rate": float(window["batch_hits"].sum()) / accesses if accesses else float("nan"),
           "misses_per_batch": float(window["batch_misses"].mean()),
           "miss_seconds_per_batch": float(window["batch_read_seconds"].mean()),
           "build_seconds_mean": float(window["build_seconds"].mean()),
           "worker_bound_batches_per_s": workers / float(window["build_seconds"].mean()),
           "evictions_per_batch": float(window["batch_evictions"].mean()),
           "worker_max_rss_gb": float(rows["max_rss_bytes"].max()) / 1e9,
           "worker_private_gb_max": float(rows.get("private_bytes", pd.Series([np.nan])).max()) / 1e9,
           "worker_cache_gb_max": float(rows["cum_bytes"].max()) / 1e9}
    for arm, s in step_seconds.items():
        out[f"required_batches_per_s_{arm}"] = 1.0 / s
        out[f"implied_wait_s_{arm}"] = max(0.0, 1.0 / rate - s) if np.isfinite(rate) else float("nan")
    return out


def classify_reads(reads: pd.DataFrame) -> pd.DataFrame:
    """Mark each miss as the job's first read of its file (Lustre) or a re-read (page cache or eviction), by time.

    .. code-block:: python

        reads = classify_reads(pd.concat(all_reads))
    """
    if reads.empty:
        return reads.assign(first_read=pd.Series(dtype=bool))
    reads = reads.sort_values("t_wall", kind="stable").reset_index(drop=True)
    return reads.assign(first_read=~reads["path"].duplicated())


def page_cache_check(paths: Sequence[str], expected_sha256: Sequence[str]) -> pd.DataFrame:
    """Per file: a read, a re-read (page cache), and a read after ``POSIX_FADV_DONTNEED``; and one miss's parts.

    The miss parts are the read of the file's bytes, their SHA-256 check and the rest of V1's ``load_stack`` (HDF5
    decode, validation and the depth-first copy), timed on a page-cache read.

    .. code-block:: python

        table = page_cache_check(paths[:20], shas[:20])
        table[["first_s", "reread_s", "evicted_s"]].median()
    """
    rows = []
    for path, sha in zip(paths, expected_sha256, strict=True):
        timings = {}
        for name in ("first_s", "reread_s"):
            started = time.perf_counter()
            data = Path(path).read_bytes()
            timings[name] = time.perf_counter() - started
        started = time.perf_counter()
        digest = hashlib.sha256(data).hexdigest()
        timings["sha256_s"] = time.perf_counter() - started
        drop_pages(path)
        started = time.perf_counter()
        Path(path).read_bytes()
        timings["evicted_s"] = time.perf_counter() - started
        rows.append({"path": path, "bytes": len(data), "sha_ok": digest == sha, **timings})
    return pd.DataFrame(rows)


def miss_parts(views: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Time V1's whole ``load_stack`` per view on page-cache-resident files (the miss cost without Lustre).

    .. code-block:: python

        miss_parts(manifest.drop_duplicates("path").head(10).to_dict("records"))
    """
    rows = []
    for view in views:
        Path(view["path"]).read_bytes()   # make the file page-cache resident
        started = time.perf_counter()
        load_stack(view)
        rows.append({"path": view["path"], "load_stack_s": time.perf_counter() - started})
    return pd.DataFrame(rows)
