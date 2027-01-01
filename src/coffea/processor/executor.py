import concurrent.futures
import hashlib
import json
import math
import pickle
import threading
import time
import traceback
import uuid
import warnings
from collections import defaultdict
from collections.abc import (
    Awaitable,
    Callable,
    Generator,
    Iterable,
    Mapping,
    MutableMapping,
)
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial
from io import BytesIO
from itertools import repeat
from typing import (
    Any,
    Generic,
    Literal,
    Optional,
    TypeVar,
)

import awkward
import cloudpickle
import loky
import lz4.frame as lz4f
import uproot
from cachetools import LRUCache

from ..nanoevents import NanoEventsFactory, schemas
from ..nanoevents.util import key_to_tuple
from ..util import _exception_chain, _hash, _import_dask, _import_distributed, rich_bar
from .accumulator import Accumulatable, accumulate, set_accumulator
from .checkpointer import CheckpointerABC
from .processor import ProcessorABC

_PICKLE_PROTOCOL = pickle.HIGHEST_PROTOCOL
DEFAULT_METADATA_CACHE: MutableMapping = LRUCache(100000)

_PROTECTED_NAMES = {
    "dataset",
    "filename",
    "treename",
    "metadata",
    "entrystart",
    "entrystop",
    "fileuuid",
    "numentries",
    "uuid",
    "clusters",
    "row_groups",
    "preload",
}


class UprootMissTreeError(uproot.exceptions.KeyInFileError):
    pass


class FileMeta:
    __slots__ = ["dataset", "filename", "treename", "metadata", "preload"]

    def __init__(self, dataset, filename, treename, metadata=None, preload=None):
        self.dataset = dataset
        self.filename = filename
        self.treename = treename
        self.metadata = metadata
        self.preload = preload

    def __str__(self):
        return f"FileMeta({self.dataset}:{self.filename}:{self.treename})"

    def __hash__(self):
        return _hash((self.dataset, self.filename, self.treename))

    def __eq__(self, other):
        # In case of hash collisions
        return (
            self.dataset == other.dataset
            and self.filename == other.filename
            and self.treename == other.treename
        )

    def maybe_populate(self, cache):
        if cache and self in cache:
            fetched = {k: v for k, v in cache[self].items() if k in _PROTECTED_NAMES}
            self.metadata = {**(self.metadata or {}), **fetched}

    def populated(self, clusters=False, row_groups=False):
        """Return true if metadata is populated

        By default, only require bare minimum metadata (numentries, uuid)
        If clusters is True, require cluster metadata to be populated
        If row_groups is True, require parquet row-group metadata to be populated
        """
        if self.metadata is None:
            return False
        elif "numentries" not in self.metadata or "uuid" not in self.metadata:
            return False
        elif clusters and "clusters" not in self.metadata:
            return False
        elif row_groups and "row_groups" not in self.metadata:
            return False
        return True

    def chunks(self, target_chunksize, align_clusters=False, align_row_groups=False):
        if align_clusters and align_row_groups:
            raise ValueError("Cannot enable both align_clusters and align_row_groups")
        if not self.populated(clusters=align_clusters, row_groups=align_row_groups):
            raise RuntimeError
        user_keys = set(self.metadata.keys()) - _PROTECTED_NAMES
        user_meta = {k: self.metadata[k] for k in user_keys}
        boundary_key = (
            "clusters"
            if align_clusters
            else ("row_groups" if align_row_groups else None)
        )
        if boundary_key is not None:
            boundaries = self.metadata[boundary_key]
            chunks = [0]
            for c in boundaries:
                if c >= chunks[-1] + target_chunksize:
                    chunks.append(c)
            if boundaries[-1] != chunks[-1]:
                chunks.append(boundaries[-1])
            if chunks == [0]:
                yield WorkItem(
                    self.dataset,
                    self.filename,
                    self.treename,
                    0,
                    0,
                    self.metadata["uuid"],
                    user_meta,
                    self.preload,
                )
            for start, stop in zip(chunks[:-1], chunks[1:]):
                yield WorkItem(
                    self.dataset,
                    self.filename,
                    self.treename,
                    start,
                    stop,
                    self.metadata["uuid"],
                    user_meta,
                    self.preload,
                )
            return target_chunksize
        else:
            numentries = self.metadata["numentries"]
            update = True
            start = 0
            if numentries == 0:
                yield WorkItem(
                    self.dataset,
                    self.filename,
                    self.treename,
                    0,
                    0,
                    self.metadata["uuid"],
                    user_meta,
                    self.preload,
                )
            while start < numentries:
                if update:
                    n = max(round((numentries - start) / target_chunksize), 1)
                    actual_chunksize = math.ceil((numentries - start) / n)
                stop = min(numentries, start + actual_chunksize)
                next_chunksize = yield WorkItem(
                    self.dataset,
                    self.filename,
                    self.treename,
                    start,
                    stop,
                    self.metadata["uuid"],
                    user_meta,
                    self.preload,
                )
                start = stop
                if next_chunksize and next_chunksize != target_chunksize:
                    target_chunksize = next_chunksize
                    update = True
                else:
                    update = False
            return target_chunksize


@dataclass(unsafe_hash=True, frozen=True)
class WorkItem:
    dataset: str
    filename: str
    treename: str
    entrystart: int
    entrystop: int
    fileuuid: bytes
    usermeta: dict | None = field(default=None, compare=False)
    preload: frozenset[str] | None = field(default=None, compare=False)

    def __len__(self) -> int:
        return self.entrystop - self.entrystart

    def to_dict(self) -> dict:
        """Return this work item as a dict that can be written as JSON

        ``fileuuid`` becomes a hex string and ``preload`` a sorted list;
        ``usermeta`` is kept as is. :meth:`from_dict` reverses this.
        """
        return {
            "dataset": self.dataset,
            "filename": self.filename,
            "treename": self.treename,
            "entrystart": self.entrystart,
            "entrystop": self.entrystop,
            "fileuuid": self.fileuuid.hex(),
            "usermeta": self.usermeta,
            "preload": None if self.preload is None else sorted(self.preload),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "WorkItem":
        """Build a work item from the output of :meth:`to_dict`"""
        preload = data.get("preload")
        return cls(
            dataset=data["dataset"],
            filename=data["filename"],
            treename=data["treename"],
            entrystart=data["entrystart"],
            entrystop=data["entrystop"],
            fileuuid=bytes.fromhex(data["fileuuid"]),
            usermeta=data.get("usermeta"),
            preload=None if preload is None else frozenset(preload),
        )


T = TypeVar("T")


class Result(Generic[T]):
    """A Rust-style result type wrapping either a success value or an exception.

    Use ``is_ok()`` to check the variant, ``unwrap()`` to retrieve the value,
    and ``exception`` (on ``Err``) to inspect the error.

    See Also
    --------
    Ok: Successful result.
    Err: Failed result.
    """

    def is_ok(self) -> bool:
        raise NotImplementedError

    def is_err(self) -> bool:
        return not self.is_ok()

    def unwrap(self) -> T:
        """Return the contained value on ``Ok``; on ``Err`` re-raise the captured exception."""
        raise NotImplementedError


class Ok(Result[T]):
    """A successful result containing a value."""

    def __init__(self, value: T) -> None:
        self._value = value

    @property
    def value(self) -> T:
        return self._value

    def is_ok(self) -> bool:
        return True

    def unwrap(self) -> T:
        return self._value

    def __repr__(self) -> str:
        return f"Ok({self._value!r})"


class Err(Result):
    """A failed result containing an exception, optionally with a partial value.

    When the executor was run with ``recoverable=True`` and produced a
    partial accumulator before the failure, the partial output is preserved
    on ``value`` so callers can still salvage progress.
    """

    def __init__(self, exception, value=None):
        self._exception = exception
        self._value = value

    @property
    def exception(self) -> BaseException:
        return self._exception

    @property
    def value(self):
        """Partial output captured before the failure, if any."""
        return self._value

    def is_ok(self) -> bool:
        return False

    def unwrap(self):
        raise self._exception

    def __repr__(self) -> str:
        return f"Err({self._exception!r})"


def _compress(item, compression):
    if item is None or compression is None:
        return item
    else:
        with BytesIO() as bf:
            with lz4f.open(bf, mode="wb", compression_level=compression) as f:
                pickle.dump(item, f, protocol=_PICKLE_PROTOCOL)
            result = bf.getvalue()
        return result


def _decompress(item):
    if isinstance(item, bytes):
        # warning: if item is not exactly of type bytes, BytesIO(item) will
        # make a copy of it, increasing the memory usage.
        with BytesIO(item) as bf:
            with lz4f.open(bf, mode="rb") as f:
                return pickle.load(f)
    else:
        return item


class _compression_wrapper:
    def __init__(self, level, function, name=None):
        self.level = level
        self.function = function
        self.name = name

    def __str__(self):
        if self.name is not None:
            return self.name
        try:
            name = self.function.__name__
            if name == "<lambda>":
                return "lambda"
            return name
        except AttributeError:
            return str(self.function)

    # no @wraps due to pickle
    def __call__(self, *args, **kwargs):
        out = self.function(*args, **kwargs)
        return _compress(out, self.level)


class _reduce:
    def __init__(self, compression):
        self.compression = compression

    def __str__(self):
        return "reduce"

    def __call__(self, items):
        items = list(it for it in items if it is not None)
        if len(items) == 0:
            raise ValueError("Empty list provided to reduction")
        if self.compression is not None:
            out = _decompress(items.pop())
            out = accumulate(map(_decompress, items), out)
            return _compress(out, self.compression)
        return accumulate(items)


class _FuturesHolder:
    def __init__(self, futures: set[Awaitable], refresh=2):
        self.futures = set(futures)
        self.merges = set()
        self.completed = set()
        self.done = {"futures": 0, "merges": 0}
        self.running = len(self.futures)
        self.refresh = refresh
        self.merged = None

    def update(self, refresh: int = None):
        if refresh is None:
            refresh = self.refresh
        if self.futures:
            completed, self.futures = concurrent.futures.wait(
                self.futures,
                timeout=refresh,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            self.completed.update(completed)
            self.done["futures"] += len(completed)

        if self.merges:
            completed, self.merges = concurrent.futures.wait(
                self.merges,
                timeout=refresh,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            self.completed.update(completed)
            self.done["merges"] += len(completed)
        self.running = len(self.futures) + len(self.merges)

    def add_merge(self, merges: Awaitable[Accumulatable]):
        self.merges.add(merges)
        self.running = len(self.futures) + len(self.merges)

    def fetch(self, N: int) -> list[Accumulatable]:
        _completed = [self.completed.pop() for _ in range(min(N, len(self.completed)))]
        if all(_good_future(future) for future in _completed):
            return [future.result() for future in _completed if _good_future(future)]
        else:  # Make recoverable
            good_futures = [future for future in _completed if _good_future(future)]
            bad_futures = [future for future in _completed if not _good_future(future)]
            self.completed.update(good_futures)
            raise bad_futures[0].exception()


def _good_future(future: Awaitable) -> bool:
    return future.done() and not future.cancelled() and future.exception() is None


def _call_result(function: Callable, item) -> Result:
    try:
        return Ok(function(item))
    except Exception as e:
        return Err(e)


def _future_result(future: Awaitable, compressed: bool) -> Result:
    if future.exception() is not None:
        return Err(future.exception())
    return Ok(_decompress(future.result()) if compressed else future.result())


def _wait_for_map(futures: list, executor: "ExecutorBase") -> list[Result]:
    with rich_bar() as progress:
        p_id = progress.add_task(
            executor.desc,
            total=len(futures),
            unit=executor.unit,
            disable=not executor.status,
        )
        for _ in concurrent.futures.as_completed(futures):
            progress.update(p_id, advance=1, refresh=True)
    compressed = executor.compression is not None
    return [_future_result(future, compressed) for future in futures]


@dataclass
class ExecutorBase:
    # shared by all executors
    status: bool = True
    unit: str = "items"
    desc: str = "Processing"
    compression: int | None = 1
    function_name: str | None = None
    # with reduce=False, __call__ only maps: it returns one Ok(output) or
    # Err(exception) per item, in order, instead of an accumulator
    reduce: bool = field(default=True, kw_only=True)

    def __call__(
        self,
        items: Iterable,
        function: Callable,
        accumulator: Accumulatable,
    ):
        raise NotImplementedError(
            "This class serves as a base class for executors, do not instantiate it!"
        )

    def copy(self, **kwargs):
        tmp = self.__dict__.copy()
        tmp.update(kwargs)
        with warnings.catch_warnings():
            # cloning an executor the user already built is not a second
            # occasion to deprecate its arguments
            warnings.simplefilter("ignore", DeprecationWarning)
            return type(self)(**tmp)


def _watcher(
    FH: _FuturesHolder,
    executor: ExecutorBase,
    merge_fcn: Callable,
    pool: Callable | None = None,
) -> Accumulatable:
    with rich_bar() as progress:
        p_id = progress.add_task(executor.desc, total=FH.running, unit=executor.unit)
        desc_m = "Merging" if executor.merging else "Merging (local)"
        p_idm = progress.add_task(desc_m, total=0, unit="merges")

        merged = None
        while FH.running > 0:
            FH.update()
            progress.update(p_id, completed=FH.done["futures"], refresh=True)

            if executor.merging:  # Merge jobs
                merge_size = executor._merge_size(len(FH.completed))
                progress.update(p_idm, completed=FH.done["merges"])
                while len(FH.completed) > 1:
                    if FH.running > 0 and len(FH.completed) < executor.merging[1]:
                        break
                    batch = FH.fetch(merge_size)
                    # Add debug for batch mem size? TODO with logging?
                    if isinstance(executor, FuturesExecutor) and pool is not None:
                        FH.add_merge(pool.submit(merge_fcn, batch))
                    elif isinstance(executor, ParslExecutor):
                        FH.add_merge(merge_fcn(batch))
                    else:
                        raise RuntimeError("Invalid executor")
                    progress.update(
                        p_idm,
                        total=progress._tasks[p_idm].total + 1,
                        refresh=True,
                    )
            else:  # Merge within process
                batch = FH.fetch(len(FH.completed))
                if batch:
                    merged = _compress(
                        accumulate(
                            progress.track(
                                map(_decompress, (c for c in batch)),
                                task_id=p_idm,
                                total=progress._tasks[p_idm].total + len(batch),
                            ),
                            _decompress(merged),
                        ),
                        executor.compression,
                    )
                    FH.merged = merged
        # Add checkpointing

        if executor.merging:
            progress.refresh()
            merged = FH.completed.pop().result()
        if len(FH.completed) > 0 or len(FH.futures) > 0 or len(FH.merges) > 0:
            raise RuntimeError("Not all futures are added.")
        return merged


def _wait_for_merges(FH: _FuturesHolder, executor: ExecutorBase) -> Accumulatable:
    with rich_bar() as progress:
        if executor.merging:
            to_finish = len(FH.merges)
            p_id_w = progress.add_task(
                "Waiting for merge jobs",
                total=to_finish,
                unit=executor.unit,
            )
            while len(FH.merges) > 0:
                FH.update()
                progress.update(
                    p_id_w,
                    completed=(to_finish - len(FH.merges)),
                    refresh=True,
                )

        FH.update()
        recovered = [future.result() for future in FH.completed if _good_future(future)]
        if FH.merged is not None:
            recovered.append(FH.merged)
        p_id_m = progress.add_task("Merging finished jobs", unit="merges")
        return _compress(
            accumulate(
                progress.track(
                    map(_decompress, (c for c in recovered)),
                    task_id=p_id_m,
                    total=len(recovered),
                )
            ),
            executor.compression,
        )


@dataclass
class IterativeExecutor(ExecutorBase):
    """Execute in one thread iteratively

    Parameters
    ----------
        items : list
            List of input arguments
        function : callable
            A function to be called on each input, which returns an accumulator instance
        accumulator : Accumulatable
            An accumulator to collect the output of the function
        status : bool
            If true (default), enable progress bar
        unit : str
            Label of progress bar unit
        desc : str
            Label of progress bar description
        compression : int, optional
            Ignored for iterative executor
        retries : int, optional
            Number of retries for failed tasks (default: 3)
        reduce : bool, optional
            If False, only map: return the output of each item instead of
            accumulating them, and keep going when an item fails (default: True)

    Returns
    -------
        out : tuple(Accumulatable, int | BaseException)
            ``(accumulator, 0)`` after all items have been merged. With
            ``reduce=False``, ``(results, 0)``, where ``results`` has one
            ``Ok(output)`` or ``Err(exception)`` per item, in order.
    """

    workers: int = 1
    retries: int = 3

    def __call__(
        self,
        items: Iterable,
        function: Callable,
        accumulator: Accumulatable,
    ):
        if len(items) == 0:
            return accumulator if self.reduce else ([], 0)
        with rich_bar() as progress:
            p_id = progress.add_task(
                self.desc, total=len(items), unit=self.unit, disable=not self.status
            )
            if not self.reduce:
                tracked = progress.track(items, total=len(items), task_id=p_id)
                return [_call_result(function, item) for item in tracked], 0
            return (
                accumulate(
                    progress.track(
                        map(function, (c for c in items)),
                        total=len(items),
                        task_id=p_id,
                    ),
                    accumulator,
                ),
                0,
            )


@dataclass
class FuturesExecutor(ExecutorBase):
    """Execute using multiple local cores using python futures

    Parameters
    ----------
        items : list
            List of input arguments
        function : callable
            A function to be called on each input, which returns an accumulator instance
        accumulator : Accumulatable
            An accumulator to collect the output of the function
        pool : concurrent.futures.Executor class or instance, optional
            The type of futures executor to use, defaults to loky.ProcessPoolExecutor.
            You can pass an instance instead of a class to reuse an executor
        workers : int, optional
            Number of parallel processes for futures (default 1)
        status : bool, optional
            If true (default), enable progress bar
        desc : str, optional
            Label of progress description (default: 'Processing')
        unit : str, optional
            Label of progress bar bar unit (default: 'items')
        compression : int, optional
            Compress accumulator outputs in flight with LZ4, at level specified (default 1)
            Set to ``None`` for no compression.
        recoverable : bool, optional
            Instead of raising Exception right away, the exception is captured and returned
            up for custom parsing. Already completed items will be returned as well.
        checkpoints : bool
            To do
        merging : bool | tuple(int, int, int), optional
            Enables submitting intermediate merge jobs to the executor. Format is
            (n_batches, min_batch_size, max_batch_size). Passing ``True`` will use default: (5, 4, 100),
            aka as they are returned try to split completed jobs into 5 batches, but of at least 4 and at most 100 items.
            Default is ``False`` - results get merged as they finish in the main process.
        nparts : int, optional
            Number of merge jobs to create at a time. Also pass via ``merging(X, ..., ...)``
        minred : int, optional
            Minimum number of items to merge in one job. Also pass via ``merging(..., X, ...)``
        maxred : int, optional
            maximum number of items to merge in one job. Also pass via ``merging(..., ..., X)``
        mergepool : concurrent.futures.Executor class or instance | int | bool, optional
            Supply an additional executor to process merge jobs independently.
            An ``int`` will be interpreted as ``ProcessPoolExecutor(max_workers=int)``,
            and ``True`` as ``ProcessPoolExecutor(max_workers=workers)``.
            ``None`` (default) or ``False`` merges in the main pool.
            A class is instantiated with ``max_workers=workers``; an instance is used
            as given and is left to the caller to shut down.
        tailtimeout : int, optional
            Deprecated and ignored; it never had an effect and will be removed in a future release.
        retries : int, optional
            Number of retries for failed tasks (default: 3)
        reduce : bool, optional
            If False, only map: return the output of each item instead of
            accumulating them, and keep going when an item fails. ``merging``,
            ``mergepool`` and ``recoverable`` don't apply then (default: True)

    Returns
    -------
        out : tuple(Accumulatable, int | BaseException)
            ``(accumulator, 0)`` after all items have been merged, or
            ``(partial_accumulator, exception)`` when ``recoverable=True`` and
            an exception was captured. With ``reduce=False``, ``(results, 0)``,
            where ``results`` has one ``Ok(output)`` or ``Err(exception)`` per
            item, in order.
    """

    pool: Callable[..., concurrent.futures.Executor] | concurrent.futures.Executor = (
        loky.ProcessPoolExecutor
    )
    mergepool: None | (
        Callable[..., concurrent.futures.Executor] | concurrent.futures.Executor | bool
    ) = None
    recoverable: bool = False
    merging: bool | tuple[int, int, int] = False
    workers: int = 1
    tailtimeout: int | None = None
    retries: int = 3

    def __post_init__(self):
        if self.tailtimeout is not None:
            warnings.warn(
                "tailtimeout has never had an effect and is deprecated; it will be removed in a future release",
                DeprecationWarning,
                stacklevel=2,
            )
        if not (
            isinstance(self.merging, bool)
            or (isinstance(self.merging, tuple) and len(self.merging) == 3)
        ):
            raise ValueError(
                f"merging={self.merging} not understood. Required format is "
                "(n_batches, min_batch_size, max_batch_size)"
            )
        elif self.merging is True:
            self.merging = (5, 4, 100)

    def _merge_size(self, size: int):
        return min(self.merging[2], max(size // self.merging[0] + 1, self.merging[1]))

    def __getstate__(self):
        return dict(self.__dict__, pool=None)

    def __call__(
        self,
        items: Iterable,
        function: Callable,
        accumulator: Accumulatable,
    ):
        if len(items) == 0:
            return accumulator if self.reduce else ([], 0)
        if self.compression is not None:
            function = _compression_wrapper(self.compression, function)
        reducer = _reduce(self.compression)

        def _processwith(pool, mergepool):
            if not self.reduce:
                futures = [pool.submit(function, item) for item in items]
                return _wait_for_map(futures, self), 0
            FH = _FuturesHolder(
                {pool.submit(function, item) for item in items}, refresh=2
            )

            try:
                if mergepool is None:
                    merged = _watcher(FH, self, reducer, pool)
                else:
                    merged = _watcher(FH, self, reducer, mergepool)
                return accumulate([_decompress(merged), accumulator]), 0

            except Exception as e:
                traceback.print_exc()
                if self.recoverable:
                    print("Exception occurred, recovering progress...")
                    for job in FH.futures:
                        job.cancel()

                    merged = _wait_for_merges(FH, self)
                    return accumulate([_decompress(merged), accumulator]), e
                else:
                    raise e from None

        if isinstance(self.pool, concurrent.futures.Executor):
            with ExitStack() as stack:
                mergepoolinstance = self._resolve_mergepool(stack)
                return _processwith(pool=self.pool, mergepool=mergepoolinstance)
        else:
            # assume its a class then
            with ExitStack() as stack:
                poolinstance = stack.enter_context(self.pool(max_workers=self.workers))
                mergepoolinstance = self._resolve_mergepool(stack)
                return _processwith(pool=poolinstance, mergepool=mergepoolinstance)

    def _resolve_mergepool(self, stack):
        mp = self.mergepool
        if mp is None or mp is False:
            return None
        if mp is True:
            return stack.enter_context(
                concurrent.futures.ProcessPoolExecutor(max_workers=self.workers)
            )
        if isinstance(mp, int):
            return stack.enter_context(
                concurrent.futures.ProcessPoolExecutor(max_workers=mp)
            )
        if isinstance(mp, concurrent.futures.Executor):
            return mp
        return stack.enter_context(mp(max_workers=self.workers))


@dataclass
class DaskExecutor(ExecutorBase):
    """Execute using dask futures

    Parameters
    ----------
        items : list
            List of input arguments
        function : callable
            A function to be called on each input, which returns an accumulator instance
        accumulator : Accumulatable
            An accumulator to collect the output of the function
        client : distributed.client.Client
            A dask distributed client instance
        treereduction : int, optional
            Tree reduction factor for output accumulators (default: 20)
        status : bool, optional
            If true (default), enable progress bar
        compression : int, optional
            Compress accumulator outputs in flight with LZ4, at level specified (default 1)
            Set to ``None`` for no compression.
        priority : int, optional
            Task priority, default 0
        retries : int, optional
            Number of retries for failed tasks (default: 3)
        heavy_input : serializable, optional
            Any value placed here will be broadcast to workers and joined to input
            items in a tuple (item, heavy_input) that is passed to function.
        function_name : str, optional
            Name of the function being passed
        use_dataframes : bool, optional
            Retrieve output as a distributed Dask DataFrame (default: False).
            The outputs of individual tasks must be Pandas DataFrames.

            .. note:: If ``heavy_input`` is set, ``function`` is assumed to be pure.
        reduce : bool, optional
            If False, only map: no reduction tasks are made, each item's output is
            fetched as it completes, and an item that fails, including one that
            kills its worker (``KilledWorker``), doesn't stop the others.
            Can't be combined with ``use_dataframes`` (default: True)

    Returns
    -------
        out : tuple(Accumulatable, int | BaseException)
            ``(accumulator, 0)`` after the tree reduction completes. When
            ``use_dataframes=True``, the accumulator is ``{"out": dd.DataFrame}``.
            With ``reduce=False``, ``(results, 0)``, where ``results`` has one
            ``Ok(output)`` or ``Err(exception)`` per item, in order.
    """

    client: Optional["dask.distributed.Client"] = None  # noqa
    treereduction: int = 20
    priority: int = 0
    retries: int = 3
    heavy_input: bytes | None = None
    use_dataframes: bool = False
    # secret options
    worker_affinity: bool = False

    def __getstate__(self):
        return dict(self.__dict__, client=None)

    def __call__(
        self,
        items: Iterable,
        function: Callable,
        accumulator: Accumulatable,
    ):
        if not self.reduce and self.use_dataframes:
            raise ValueError("use_dataframes=True requires reduce=True")
        if len(items) == 0:
            return accumulator if self.reduce else ([], 0)

        distributed = _import_distributed()
        _import_dask()
        import dask.dataframe as dd

        Client = distributed.client.Client
        KilledWorker = distributed.scheduler.KilledWorker

        if self.client is None:
            self.client = Client(threads_per_worker=1)

        if self.use_dataframes:
            self.compression = None

        reducer = _reduce(self.compression)
        if self.compression is not None:
            function = _compression_wrapper(
                self.compression, function, name=self.function_name
            )

        if self.heavy_input is not None:
            # client.scatter is not robust against adaptive clusters
            # https://github.com/scikit-hep/coffea/issues/465
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "Large object of size")
                items = list(
                    zip(
                        items, repeat(self.client.submit(lambda x: x, self.heavy_input))
                    )
                )

        items = list(items)
        work, work_items = [], []
        key_to_item = {}
        if self.worker_affinity:
            workers = list(self.client.run(lambda: 0))

            def belongsto(heavy_input, workerindex, item):
                if heavy_input is not None:
                    item = item[0]
                hashed = _hash(
                    (item.fileuuid, item.treename, item.entrystart, item.entrystop)
                )
                return hashed % len(workers) == workerindex

            for workerindex, worker in enumerate(workers):
                items_worker = [
                    item
                    for item in items
                    if belongsto(self.heavy_input, workerindex, item)
                ]
                work_worker = self.client.map(
                    function,
                    items_worker,
                    pure=(self.heavy_input is not None),
                    priority=self.priority,
                    retries=self.retries,
                    workers={worker},
                    allow_other_workers=False,
                )
                work.extend(work_worker)
                work_items.extend(items_worker)
                key_to_item.update(
                    {
                        future.key: item
                        for future, item in zip(work_worker, items_worker)
                    }
                )
        else:
            work = self.client.map(
                function,
                items,
                pure=(self.heavy_input is not None),
                priority=self.priority,
                retries=self.retries,
            )
            work_items = items
            key_to_item.update({future.key: item for future, item in zip(work, items)})
        if not self.reduce:
            # equal items share a future, since the tasks are pure with a heavy_input
            keys = {id(item): future.key for future, item in zip(work, work_items)}
            results = {}
            completed = distributed.as_completed(
                work, with_results=True, raise_errors=False
            )
            # without other references, each output leaves the workers once read
            del work
            compressed = self.compression is not None
            with rich_bar() as progress:
                p_id = progress.add_task(
                    self.desc,
                    total=len(items),
                    unit=self.unit,
                    disable=not self.status,
                )
                for future, result in completed:
                    if future.status == "finished":
                        result = Ok(_decompress(result) if compressed else result)
                    else:
                        result = Err(future.exception())
                    results[future.key] = result
                    progress.update(p_id, advance=1, refresh=True)
            return [results[keys[id(item)]] for item in items], 0
        if (self.function_name == "get_metadata") or not self.use_dataframes:
            while len(work) > 1:
                work = self.client.map(
                    reducer,
                    [
                        work[i : i + self.treereduction]
                        for i in range(0, len(work), self.treereduction)
                    ],
                    pure=True,
                    priority=self.priority,
                    retries=self.retries,
                )
                key_to_item.update({future.key: "(output reducer)" for future in work})
            work = work[0]
            try:
                if self.status:
                    from ._dask import progress

                    progress(work, description=f"[green]{self.desc}", unit=self.unit)
                return (
                    accumulate(
                        [
                            (
                                work.result()
                                if self.compression is None
                                else _decompress(work.result())
                            )
                        ],
                        accumulator,
                    ),
                    0,
                )
            except KilledWorker as ex:
                baditem = key_to_item[ex.task]
                if self.heavy_input is not None and isinstance(baditem, tuple):
                    baditem = baditem[0]
                raise RuntimeError(
                    f"Work item {baditem} caused a KilledWorker exception (likely a segfault or out-of-memory issue)"
                )
        else:
            if self.status:
                progress = _import_distributed().progress
                progress(work, multi=True, notebook=False)
            return {"out": dd.from_delayed(work)}, 0


@dataclass
class ParslExecutor(ExecutorBase):
    """Execute using parsl pyapp wrapper

    Parameters
    ----------
        items : list
            List of input arguments
        function : callable
            A function to be called on each input, which returns an accumulator instance
        accumulator : Accumulatable
            An accumulator to collect the output of the function
        config : parsl.config.Config, optional
            A parsl DataFlow configuration object. Necessary if there is no active kernel

            .. note:: In general, it is safer to construct the DFK with ``parsl.load(config)`` prior to calling this function
        status : bool
            If true (default), enable progress bar
        unit : str
            Label of progress bar unit
        desc : str
            Label of progress bar description
        compression : int, optional
            Compress accumulator outputs in flight with LZ4, at level specified (default 1)
            Set to ``None`` for no compression.
        recoverable : bool, optional
            Instead of raising Exception right away, the exception is captured and returned
            up for custom parsing. Already completed items will be returned as well.
        merging : bool | tuple(int, int, int), optional
            Enables submitting intermediate merge jobs to the executor. Format is
            (n_batches, min_batch_size, max_batch_size). Passing ``True`` will use default: (5, 4, 100),
            aka as they are returned try to split completed jobs into 5 batches, but of at least 4 and at most 100 items.
            Default is ``False`` - results get merged as they finish in the main process.
        jobs_executors : list | "all" optional
            Labels of the executors (from dfk.config.executors) that will process main jobs.
            Default is 'all'. Recommended is ``['jobs']``, while passing ``label='jobs'`` to the primary executor.
        merges_executors : list | "all" optional
            Labels of the executors (from dfk.config.executors) that will process main jobs.
            Default is 'all'. Recommended is ``['merges']``, while passing ``label='merges'`` to the executor dedicated towards merge jobs.
        tailtimeout : int, optional
            Deprecated and ignored; it never had an effect and will be removed in a future release.
        retries : int, optional
            Number of retries for failed tasks (default: 3)
        reduce : bool, optional
            If False, only map: return the output of each item instead of
            accumulating them, and keep going when an item fails. ``merging``
            and ``recoverable`` don't apply then (default: True)

    Returns
    -------
        out : tuple(Accumulatable, int | BaseException)
            ``(accumulator, 0)`` after all items have been merged, or
            ``(partial_accumulator, exception)`` when ``recoverable=True`` and
            an exception was captured. With ``reduce=False``, ``(results, 0)``,
            where ``results`` has one ``Ok(output)`` or ``Err(exception)`` per
            item, in order.
    """

    tailtimeout: int | None = None
    config: Optional["parsl.config.Config"] = None  # noqa
    recoverable: bool = False
    merging: bool | tuple[int, int, int] | None = False
    jobs_executors: str | list = "all"
    merges_executors: str | list = "all"
    retries: int = 3

    def __post_init__(self):
        if self.tailtimeout is not None:
            warnings.warn(
                "tailtimeout has never had an effect and is deprecated; it will be removed in a future release",
                DeprecationWarning,
                stacklevel=2,
            )
        if not (
            isinstance(self.merging, bool)
            or (isinstance(self.merging, tuple) and len(self.merging) == 3)
        ):
            raise ValueError(
                f"merging={self.merging} not understood. Required format is "
                "(n_batches, min_batch_size, max_batch_size)"
            )
        elif self.merging is True:
            self.merging = (5, 4, 100)

    def _merge_size(self, size: int):
        return min(self.merging[2], max(size // self.merging[0] + 1, self.merging[1]))

    def __call__(
        self,
        items: Iterable,
        function: Callable,
        accumulator: Accumulatable,
    ):
        if len(items) == 0:
            return accumulator if self.reduce else ([], 0)
        import parsl
        from parsl.app.app import python_app
        from parsl.errors import NoDataFlowKernelError

        from .parsl.timeout import timeout

        if self.compression is not None:
            function = _compression_wrapper(self.compression, function)

        # Parse config if passed
        cleanup = False
        try:
            parsl.dfk()
        except NoDataFlowKernelError:
            cleanup = True
        if cleanup and self.config is None:
            raise RuntimeError(
                "No active parsl DataFlowKernel, must specify a config to construct one"
            )
        elif not cleanup and self.config is not None:
            raise RuntimeError("An active parsl DataFlowKernel already exists")
        elif self.config is not None:
            parsl.clear()
            parsl.load(self.config)

        # Check config/executors
        _exec_avail = [exe.label for exe in parsl.dfk().config.executors]
        _execs_tried = [] if self.jobs_executors == "all" else [*self.jobs_executors]
        _execs_tried += (
            [] if self.merges_executors == "all" else [*self.merges_executors]
        )
        if not all([_e in _exec_avail for _e in _execs_tried]):
            raise RuntimeError(
                f"Executors: [{','.join(_e for _e in _execs_tried if _e not in _exec_avail)}] not available in the config."
            )

        # Apps
        app = timeout(python_app(function, executors=self.jobs_executors))
        reducer = timeout(
            python_app(_reduce(self.compression), executors=self.merges_executors)
        )

        if not self.reduce:
            try:
                return _wait_for_map([app(item) for item in items], self), 0
            finally:
                if cleanup:
                    parsl.dfk().cleanup()
                    parsl.clear()

        FH = _FuturesHolder(set(map(app, items)), refresh=2)
        try:
            merged = _watcher(FH, self, reducer)
            return accumulate([_decompress(merged), accumulator]), 0

        except Exception as e:
            traceback.print_exc()
            if self.recoverable:
                print("Exception occurred, recovering progress...")
                # for job in FH.futures:  # NotImplemented in parsl
                #     job.cancel()

                merged = _wait_for_merges(FH, self)
                return accumulate([_decompress(merged), accumulator]), e
            else:
                raise e from None
        finally:
            if cleanup:
                parsl.dfk().cleanup()
                parsl.clear()


class ParquetFileUprootShim:
    def __init__(self, table, name):
        self.table = table
        self.name = name

    def array(self, **kwargs):
        import awkward

        return awkward.Array(self.table[self.name])


class ParquetFileContext:
    def __init__(self, filename):
        self.filename = filename
        self.filehandle = None
        self.branchnames = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        pass

    def _get_handle(self):
        import pyarrow.parquet as pq

        if self.filehandle is None:
            self.filehandle = pq.ParquetFile(self.filename)
            self.branchnames = {
                item.path.split(".")[0] for item in self.filehandle.schema
            }

    @property
    def num_entries(self):
        self._get_handle()
        return self.filehandle.metadata.num_rows

    @property
    def row_group_offsets(self):
        self._get_handle()
        meta = self.filehandle.metadata
        offsets = [0]
        for i in range(meta.num_row_groups):
            offsets.append(offsets[-1] + meta.row_group(i).num_rows)
        return offsets

    def keys(self):
        self._get_handle()
        return self.branchnames

    def __iter__(self):
        self._get_handle()
        return iter(self.branchnames)

    def __getitem__(self, name):
        self._get_handle()
        if name in self.branchnames:
            return ParquetFileUprootShim(
                self.filehandle.read([name], use_threads=False), name
            )
        else:
            return KeyError(name)

    def __contains__(self, name):
        self._get_handle()
        return name in self.branchnames


# The last ROOT file opened by each thread, kept open for the next chunk of the same file so that
# its TTree metadata is read and interpreted once rather than for every chunk
_open_root_file_cache = threading.local()


def _close_cached_root_file() -> None:
    entry = getattr(_open_root_file_cache, "entry", None)
    _open_root_file_cache.entry = None
    if entry is not None:
        entry[1].close()


def _open_root_file(filename, fileuuid, timeout, uproot_options):
    key = (filename, fileuuid, timeout, repr(sorted(uproot_options.items())))
    entry = getattr(_open_root_file_cache, "entry", None)
    if entry is not None and entry[0] == key:
        return entry[1]
    _close_cached_root_file()
    file = uproot.open({filename: None}, timeout=timeout, **uproot_options)
    _open_root_file_cache.entry = (key, file)
    return file


@contextmanager
def _reused_root_file(file):
    """Use a cached open file without closing it; forget it if processing fails.

    Its array cache is emptied after each chunk: the arrays are cached by entry
    range, so the next chunk cannot use them."""
    try:
        yield file
    except BaseException:
        _close_cached_root_file()
        raise
    else:
        if file.file.array_cache is not None:
            file.file.array_cache.clear()


@dataclass
class Runner:
    """A convenience wrapper to submit jobs for a file set

    A file set in this context is a dictionary where the key is the name
    of a dataset and the value is a list of files.

    Parameters
    ----------
        executor : ExecutorBase instance
            Executor, which implements a callable with inputs: items, function, accumulator
            and performs some action equivalent to:
            ``for item in items: accumulator += function(item)``
            With an executor made with ``reduce=False``, chunks are processed
            independently and the output is ``{WorkItem: output}`` of every processed
            chunk instead of an accumulated result, and ``postprocess`` isn't called.
            A failing chunk doesn't stop the others: failures ``skipbadfiles`` allows
            are reported in ``metrics["failed"]``, and the first other one is raised
            once all chunks are done, with the outputs as its ``partial_output``.
        pre_executor : ExecutorBase instance
            Executor, used to calculate fileset metadata
            Defaults to executor
        chunksize : int, optional
            Maximum number of entries to process at a time in the data frame, default: 100k
        maxchunks : int, optional
            Maximum number of chunks to process per dataset
            Defaults to processing the whole dataset
        metadata_cache : mapping, optional
            A dict-like object to use as a cache for (file, tree) metadata that is used to
            determine chunking.  Defaults to a in-memory LRU cache that holds 100k entries
            (about 1MB depending on the length of filenames, etc.)  If you edit an input file
            (please don't) during a session, the session can be restarted to clear the cache.
        skipbadfiles : bool or tuple of Exception, optional
            If True, skip files which throw an ``OSError`` exception when opened after reaching
            the limit on retry attempts.
            If a tuple of exceptions, only skip files that throw those exceptions.
            If False, propagate the exception thrown by the file open upwards, probably causing
            processing to cease.
            Defaults to False.
        xrootdtimeout : int, optional
            Passed to `uproot.open <https://uproot.readthedocs.io/en/latest/uproot.reading.open.html>`_
            as the ``timeout`` option. The time in seconds we will wait before giving up on the file.
            Defaults to 60, ignored if ``format`` is not ``"root"``.
        align_clusters: bool, optional
            ROOT files write data from adjacent entries of TTree branches and RNTuple fields into clusters.
            If this option is True, we attempt to read those clusters in sequence together,
            hopefully improving overall read performance.
            Defaults to False, only usable when input ``format`` is ``"root"``.
        align_row_groups: bool, optional
            Parquet files store groups of rows into row groups compressed as a unit.
            If this option is True, chunks are aligned to row-group boundaries so no
            partial row groups are decompressed and discarded.
            Defaults to False, only usable when input ``format`` is ``"parquet"``.
        savemetrics: bool, optional
            If True, include timing, I/O, and memory usage metrics in the output result.
            ``metrics["failed"]`` maps each chunk that was not processed to the reason:
            the exception ``skipbadfiles`` matched, as ``"ExceptionType: message"``, or
            ``None`` if a recoverable executor stopped before the chunk was done.
            ``runner(list(metrics["failed"]), processor)`` resubmits them.
            Defaults to False.
        schema: BaseSchema instance, optional
            The schema to use for opening the file and interpreting the data.
            Defaults to the NanoAODSchema.
        processor_compression: int, optional
            The compression level to use when compressing the processor instance before
            sending it to the worker. A value of ``None`` will prevent any compression from
            being done on the processor instance which can be helpful in the case where your
            processor instance is failing to be handled by ``cloudpickle`` but can cause
            performance bottlenecks if sending your processor instance to/from the workers
            becomes the longest task.
            The default value is ``1``.
            This is passed as ``compression_level`` to
            `lz4.frame.compress <https://python-lz4.readthedocs.io/en/stable/lz4.frame.html#lz4.frame.compress>`_
            for those curious.
        format: str, optional
            Defines input file format, must be either ``"root"`` or ``"parquet"``.
            Defaults to ``"root"``.
        cachestrategy: "dask-worker" or callable returning a mapping, optional
            Define the cache used to hold columns of data in memory for re-processing.
            The default is ``None`` where no caching takes place.
            If the literal "dask-worker", use the :py:class:`ColumnCache <coffea.processor.dask.ColumnCache>`
            plugin added to the dask worker by name. *Warning* If the ColumnCache plugin is not
            found by name, then it is silently ignored and no caching takes place.
            The cache constructed from this strategy is passed as ``buffer_cache``
            to :py:class:`NanoEventsFactory <coffea.nanoevents.NanoEventsFactory>`.
        checkpointer : CheckpointerABC, optional
            A CheckpointerABC instance to manage checkpointing of each chunk output
        use_result_type : bool, optional
            If True, ``__call__`` returns ``Ok(output)`` or ``Err(exception)``
            instead of raising. Requires ``skipbadfiles`` to be set (``True``
            or a tuple of exception types); the same set of exception types
            controls which errors get captured as ``Err`` — anything outside
            that set still propagates. If False (default), returns the output
            directly and raises on error.
    """

    executor: ExecutorBase
    pre_executor: ExecutorBase | None = None
    chunksize: int = 100000
    maxchunks: int | None = None
    metadata_cache: MutableMapping | None = None
    skipbadfiles: bool | tuple[type[BaseException], ...] = False
    xrootdtimeout: int | None = 60
    align_clusters: bool = False
    align_row_groups: bool = False
    savemetrics: bool = False
    use_result_type: bool = False
    schema: schemas.BaseSchema | None = schemas.NanoAODSchema
    processor_compression: int = 1
    format: str = "root"
    checkpointer: CheckpointerABC | None = None
    cachestrategy: None | (
        Literal["dask-worker"] | Callable[..., MutableMapping]
    ) = None

    def __post_init__(self):
        if self.pre_executor is None:
            self.pre_executor = self.executor

        assert isinstance(self.executor, ExecutorBase), (
            "Expected executor to derive from ExecutorBase"
        )
        assert isinstance(self.pre_executor, ExecutorBase), (
            "Expected pre_executor to derive from ExecutorBase"
        )

        if self.metadata_cache is None:
            self.metadata_cache = DEFAULT_METADATA_CACHE

        if self.format not in ("root", "parquet"):
            raise ValueError(f"format must be 'root' or 'parquet', got {self.format!r}")
        if self.format == "parquet" and self.align_clusters:
            raise ValueError("align_clusters is only supported for ROOT input")
        if self.format == "root" and self.align_row_groups:
            raise ValueError("align_row_groups is only supported for parquet input")

        if self.use_result_type and self.skipbadfiles is False:
            raise ValueError(
                "use_result_type=True requires skipbadfiles to be set "
                "(True or a tuple of exception types). The skipbadfiles "
                "value defines which exception types are captured as Err; "
                "other exceptions propagate unchanged."
            )

    @property
    def retries(self):
        retries = getattr(self.executor, "retries", 0)
        assert retries >= 0
        return retries

    @property
    def use_dataframes(self):
        if isinstance(self.executor, DaskExecutor):
            return self.executor.use_dataframes
        else:
            return False

    @property
    def _allowed_exceptions(self) -> tuple[type[BaseException], ...]:
        """The exception types ``skipbadfiles`` permits us to swallow."""
        if self.skipbadfiles is True:
            return (OSError,)
        if not self.skipbadfiles:
            return ()
        return self.skipbadfiles

    @staticmethod
    def get_cache(cachestrategy):
        cache = None
        if cachestrategy == "dask-worker":
            get_worker = _import_distributed().get_worker
            from coffea.processor.dask import ColumnCache

            worker = get_worker()
            try:
                cache = worker.plugins[ColumnCache.name]
            except KeyError:
                # emit warning if not found?
                pass
        elif callable(cachestrategy):
            cache = cachestrategy()
        return cache

    @staticmethod
    def automatic_retries(
        retries: int,
        skipbadfiles: bool | tuple[type[BaseException], ...],
        func,
        *args,
        use_result_type: bool = False,
        report_skipped: bool = False,
        **kwargs,
    ):
        """This should probably defined on Executor-level.

        With ``report_skipped``, a skipped work item returns
        ``{"failed": {item: "ExceptionType: message"}}`` instead of ``None``.
        """
        import warnings

        skipbadfiles = (OSError,) if skipbadfiles is True else skipbadfiles

        retry_count = 0
        while retry_count <= retries:
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if retries == retry_count:
                    chain = _exception_chain(e)
                    matched = None
                    if skipbadfiles:
                        matched = next(
                            (c for c in chain if isinstance(c, skipbadfiles)), None
                        )
                    if matched is not None:
                        if use_result_type:
                            # surface the exception instead of silently skipping
                            # so the Runner can wrap it as Err
                            raise e
                        warnings.warn(
                            f"Skipping bad file after {retry_count + 1} attempts. The last exception was: {str(e)}"
                        )
                        if report_skipped:
                            item = args[0]
                            if isinstance(item, tuple):
                                # DaskExecutor passes (item, heavy_input)
                                item = item[0]
                            return {
                                "failed": {item: f"{type(matched).__name__}: {matched}"}
                            }
                        break
                    raise e
                warnings.warn(
                    f"Performed attempt {retry_count + 1} out of {retries + 1}"
                )
            retry_count += 1

    @staticmethod
    def _normalize_fileset(
        fileset: dict,
        treename: str,
    ) -> Generator[FileMeta, None, None]:
        if isinstance(fileset, str):
            with open(fileset) as fin:
                fileset = json.load(fin)
        elif not isinstance(fileset, Mapping):
            raise ValueError("Expected fileset to be a path string or mapping")
        reserved_metakeys = _PROTECTED_NAMES
        for dataset, filelist in fileset.items():
            user_meta = None
            local_preload = None
            if isinstance(filelist, dict):
                user_meta = filelist["metadata"] if "metadata" in filelist else None
                if user_meta is not None:
                    for rkey in reserved_metakeys:
                        if rkey in user_meta.keys():
                            raise ValueError(
                                f'Reserved word "{rkey}" in metadata section of fileset dictionary, please rename this entry!'
                            )
                if "treename" not in filelist and treename is None:
                    if not isinstance(filelist["files"], dict):
                        raise ValueError(
                            "treename must be specified if the fileset does not contain tree names"
                        )
                local_treename = (
                    filelist["treename"] if "treename" in filelist else treename
                )
                if "preload" in filelist:
                    local_preload = frozenset(filelist["preload"])
                filelist = filelist["files"]
            elif isinstance(filelist, list):
                if treename is None:
                    raise ValueError(
                        "treename must be specified if the fileset does not contain tree names"
                    )
                local_treename = treename
            else:
                raise ValueError(
                    "list of filenames in fileset must be a list or a dict"
                )
            if local_treename is None:
                for filename, local_treename in filelist.items():
                    yield FileMeta(
                        dataset, filename, local_treename, user_meta, local_preload
                    )
            else:
                for filename in filelist:
                    yield FileMeta(
                        dataset, filename, local_treename, user_meta, local_preload
                    )

    @staticmethod
    def metadata_fetcher_root(
        xrootdtimeout: int,
        align_clusters: bool,
        uproot_options: dict,
        item: FileMeta,
    ) -> Accumulatable:
        uproot_options = dict(uproot_options)
        xrootdtimeout = uproot_options.pop("timeout", xrootdtimeout)
        with uproot.open(
            {item.filename: None}, timeout=xrootdtimeout, **uproot_options
        ) as file:
            try:
                tree = file[item.treename]
            except uproot.exceptions.KeyInFileError as e:
                raise UprootMissTreeError(str(e)) from e

            metadata = {}
            if item.metadata:
                metadata.update(item.metadata)
            metadata.update({"numentries": tree.num_entries, "uuid": file.file.fUUID})
            if align_clusters:
                if isinstance(tree, uproot.behaviors.RNTuple.HasFields):
                    cluster_starts = [c.num_first_entry for c in tree.cluster_summaries]
                    metadata["clusters"] = sorted(
                        set(cluster_starts) | {tree.num_entries}
                    )
                else:
                    metadata["clusters"] = tree.common_entry_offsets()
            out = set_accumulator(
                [FileMeta(item.dataset, item.filename, item.treename, metadata)]
            )
        return out

    @staticmethod
    def metadata_fetcher_parquet(item: FileMeta, align_row_groups: bool = False):
        with ParquetFileContext(item.filename) as file:
            metadata = {}
            if item.metadata:
                metadata.update(item.metadata)
            metadata.update(
                {
                    "numentries": file.num_entries,
                    "uuid": hashlib.md5(item.filename.encode()).digest(),
                }
            )
            if align_row_groups:
                metadata["row_groups"] = file.row_group_offsets
            out = set_accumulator(
                [FileMeta(item.dataset, item.filename, item.treename, metadata)]
            )
        return out

    def _preprocess_fileset_root(self, fileset: dict, uproot_options: dict) -> None:
        # this is a bit of an abuse of map-reduce but ok
        to_get = {
            filemeta
            for filemeta in fileset
            if not filemeta.populated(clusters=self.align_clusters)
        }
        if len(to_get) > 0:
            out = set_accumulator()
            pre_arg_override = {
                "function_name": "get_metadata",
                "desc": "Preprocessing",
                "unit": "file",
                "compression": None,
                "reduce": True,
            }
            if isinstance(self.pre_executor, (DaskExecutor)):
                self.pre_executor.heavy_input = None
                pre_arg_override.update({"worker_affinity": False})
            pre_executor = self.pre_executor.copy(**pre_arg_override)
            closure = partial(
                self.automatic_retries,
                0 if isinstance(pre_executor, DaskExecutor) else self.retries,
                self.skipbadfiles,
                partial(
                    self.metadata_fetcher_root,
                    self.xrootdtimeout,
                    self.align_clusters,
                    uproot_options,
                ),
                use_result_type=self.use_result_type,
            )
            out, _ = pre_executor(to_get, closure, out)
            self._cache_and_populate(fileset, out)

    def _preprocess_fileset_parquet(self, fileset: dict) -> None:
        # this is a bit of an abuse of map-reduce but ok
        to_get = {
            filemeta
            for filemeta in fileset
            if not filemeta.populated(row_groups=self.align_row_groups)
        }
        if len(to_get) > 0:
            out = set_accumulator()
            pre_arg_override = {
                "function_name": "get_metadata",
                "desc": "Preprocessing",
                "unit": "file",
                "compression": None,
                "reduce": True,
            }
            if isinstance(self.pre_executor, (DaskExecutor)):
                self.pre_executor.heavy_input = None
                pre_arg_override.update({"worker_affinity": False})
            pre_executor = self.pre_executor.copy(**pre_arg_override)
            closure = partial(
                self.automatic_retries,
                0 if isinstance(pre_executor, DaskExecutor) else self.retries,
                self.skipbadfiles,
                partial(
                    self.metadata_fetcher_parquet,
                    align_row_groups=self.align_row_groups,
                ),
                use_result_type=self.use_result_type,
            )
            out, _ = pre_executor(to_get, closure, out)
            self._cache_and_populate(fileset, out)

    def _cache_and_populate(self, fileset: list, out: set_accumulator) -> None:
        fetched = {}
        while out:
            item = out.pop()
            self.metadata_cache[item] = item.metadata
            fetched[item] = item.metadata
        for filemeta in fileset:
            if filemeta in fetched:
                filemeta.metadata = fetched[filemeta]
            else:
                filemeta.maybe_populate(self.metadata_cache)

    def _filter_badfiles(self, fileset: dict) -> list:
        final_fileset = []
        for filemeta in fileset:
            if filemeta.populated(
                clusters=self.align_clusters, row_groups=self.align_row_groups
            ):
                final_fileset.append(filemeta)
            elif not self.skipbadfiles:
                raise RuntimeError(
                    f"Metadata for file {filemeta.filename} could not be accessed."
                )
        return final_fileset

    def _limit_preprocess_files(self, fileset):
        if self.maxchunks is None or self.skipbadfiles:
            # the premise below only holds for files that open, so with
            # skipbadfiles a head of unreadable files would eat the budget
            return fileset
        # each file yields at least one chunk, so at most maxchunks files per
        # dataset need opening to satisfy maxchunks chunks
        seen = defaultdict(int)
        limited = []
        for filemeta in fileset:
            if seen[filemeta.dataset] >= self.maxchunks:
                continue
            limited.append(filemeta)
            seen[filemeta.dataset] += 1
        return limited

    def _trace_preload(
        self,
        fileset: list[FileMeta],
        trace_fn: Callable,
        process_fn: Callable,
        uproot_options: dict,
    ) -> None:
        """Trace columns needed per dataset using the first openable file.

        Sets ``filemeta.preload`` on all FileMeta entries for each dataset,
        overriding any preload that was specified in the fileset.
        """
        # group filemetas by dataset
        datasets: dict[str, list[FileMeta]] = defaultdict(list)
        for filemeta in fileset:
            datasets[filemeta.dataset].append(filemeta)

        for dataset, metas in datasets.items():
            preload = None
            last_exc = None
            for filemeta in metas:
                try:
                    with uproot.open(
                        {filemeta.filename: None},
                        timeout=self.xrootdtimeout,
                        **uproot_options,
                    ) as file:
                        factory = NanoEventsFactory.from_root(
                            file=file,
                            treepath=filemeta.treename,
                            schemaclass=self.schema,
                            metadata={
                                "dataset": filemeta.dataset,
                                "filename": filemeta.filename,
                                "treename": filemeta.treename,
                            },
                            mode="virtual",
                            entry_start=0,
                            entry_stop=0,
                        )
                        events = factory.events()
                        preload = trace_fn(process_fn, events)
                    break
                except Exception as e:
                    last_exc = e
                    continue

            if preload is None and last_exc is not None:
                if not self.skipbadfiles:
                    raise RuntimeError(
                        f"Could not open any file for dataset {dataset!r} for tracing. "
                        f"Last error: {last_exc!r}"
                    ) from last_exc
                warnings.warn(
                    f"Could not trace columns for dataset {dataset!r}, "
                    f"skipping preload for this dataset. Last error: {last_exc!r}",
                    stacklevel=2,
                )
                continue

            preload = frozenset(preload)
            for meta in metas:
                meta.preload = preload

    def _chunk_generator(self, fileset: dict, treename: str) -> Generator:
        if self.maxchunks is None:
            last_chunksize = self.chunksize
            for filemeta in fileset:
                last_chunksize = yield from filemeta.chunks(
                    last_chunksize,
                    self.align_clusters,
                    self.align_row_groups,
                )
        else:
            # get just enough file info to compute chunking
            nchunks = defaultdict(int)
            chunks = []
            for filemeta in fileset:
                if nchunks[filemeta.dataset] >= self.maxchunks:
                    continue
                for chunk in filemeta.chunks(
                    self.chunksize, self.align_clusters, self.align_row_groups
                ):
                    chunks.append(chunk)
                    nchunks[filemeta.dataset] += 1
                    if nchunks[filemeta.dataset] >= self.maxchunks:
                        break
            yield from (c for c in chunks)

    @staticmethod
    def _work_function(
        format: str,
        xrootdtimeout: int,
        schema: schemas.BaseSchema,
        use_dataframes: bool,
        savemetrics: bool,
        item: WorkItem,
        processor_instance: ProcessorABC | Callable[[awkward.highlevel.Array], Any],
        uproot_options: dict,
        iteritems_options: dict,
        checkpointer: CheckpointerABC,
        cache_function: Callable[[], MutableMapping],
    ) -> dict:
        uproot_options = dict(uproot_options)
        xrootdtimeout = uproot_options.pop("timeout", xrootdtimeout)
        if processor_instance == "heavy":
            item, processor_instance = item
        if not isinstance(processor_instance, ProcessorABC) and not callable(
            processor_instance
        ):
            processor_instance = cloudpickle.loads(lz4f.decompress(processor_instance))

        metadata = {
            "dataset": item.dataset,
            "filename": item.filename,
            "treename": item.treename,
            "entrystart": item.entrystart,
            "entrystop": item.entrystop,
            "fileuuid": (
                str(uuid.UUID(bytes=item.fileuuid)) if len(item.fileuuid) > 0 else ""
            ),
        }
        if item.usermeta is not None:
            metadata.update(item.usermeta)

        if checkpointer is not None:
            if not isinstance(checkpointer, CheckpointerABC):
                raise TypeError("Expected checkpointer to derive from CheckpointerABC")
            # try to load from checkpoint
            out = checkpointer.load(metadata, processor_instance)
            # if we got something, return it
            if out is not None:
                return out

        try:
            if format == "root":
                filecontext = _reused_root_file(
                    _open_root_file(
                        item.filename, item.fileuuid, xrootdtimeout, uproot_options
                    )
                )
            elif format == "parquet":
                filecontext = ParquetFileContext(item.filename)
        except Exception as e:
            raise Exception(
                f"Failed to open file: {item!r}. The error was: {e!r}."
            ) from e

        with filecontext as file:
            if schema is None:
                raise ValueError("Schema must be set")
            elif issubclass(schema, schemas.BaseSchema):
                try:
                    # change here
                    if format == "root":
                        materialized = []
                        factory = NanoEventsFactory.from_root(
                            file=file,
                            treepath=item.treename,
                            schemaclass=schema,
                            metadata=metadata,
                            access_log=materialized,
                            mode="virtual",
                            entry_start=item.entrystart,
                            entry_stop=item.entrystop,
                            iteritems_options=iteritems_options,
                            preload=item.preload,
                            buffer_cache=cache_function(),
                        )
                        events = factory.events()
                    elif format == "parquet":
                        materialized = []
                        factory = NanoEventsFactory.from_parquet(
                            file=item.filename,
                            schemaclass=schema,
                            metadata=metadata,
                            mode="virtual",
                            entry_start=item.entrystart,
                            entry_stop=item.entrystop,
                            access_log=materialized,
                            buffer_cache=cache_function(),
                        )
                        events = factory.events()
                except Exception as e:
                    raise Exception(
                        f"Failed creating nanoevents: {item!r}. The error was: {e!r}."
                    ) from e
            else:
                raise ValueError(
                    "Expected schema to derive from nanoevents.BaseSchema, instead got %r"
                    % schema
                )
            tic = time.time()
            try:
                if isinstance(processor_instance, ProcessorABC):
                    out = processor_instance.process(events)
                else:
                    out = processor_instance(events)
            except Exception as e:
                raise Exception(
                    f"Failed processing file: {item!r}. The error was: {e!r}."
                ) from e
            if out is None:
                raise ValueError(
                    "Output of process() should not be None. Make sure your processor's process() function returns an accumulator."
                )
            toc = time.time()
            if not use_dataframes:
                if savemetrics:
                    metrics = {}
                    if isinstance(file, uproot.ReadOnlyDirectory):
                        metrics["bytesread"] = file.file.source.num_requested_bytes
                    if schema is not None and issubclass(schema, schemas.BaseSchema):
                        metrics["columns"] = {
                            f"{x.branch}-{key_to_tuple(x.buffer_key)[3]}"
                            for x in materialized
                        }
                        metrics["entries"] = len(events)
                    metrics["processtime"] = toc - tic
                    out = {"out": out, "metrics": metrics, "processed": {item}}
                else:
                    out = {"out": out, "processed": {item}}

            if checkpointer is not None:
                if not isinstance(checkpointer, CheckpointerABC):
                    raise TypeError(
                        "Expected checkpointer to derive from CheckpointerABC"
                    )
                # save the output
                checkpointer.save(out, metadata, processor_instance)

            return out

    def __call__(
        self,
        fileset: dict,
        processor_instance: ProcessorABC | Callable[[awkward.highlevel.Array], Any],
        *,
        treename: str | None = None,
        uproot_options: dict | None = {},
        iteritems_options: dict | None = {},
        trace: Callable | None = None,
    ) -> Result | Accumulatable:
        """Run the processor_instance on a given fileset

        Parameters
        ----------
            fileset : dict
                A dictionary ``{dataset: [file, file], }``
                Optionally, if some files' tree name differ, the dictionary can be specified:
                ``{dataset: {'treename': 'name', 'files': [file, file]}, }``
                You can also define branches to preload per dataset:
                ``{dataset: {'preload': ['branch1', 'branch2'], 'files': [file, file]}, }``
            processor_instance : ProcessorABC or Callable
                An instance of a class deriving from ProcessorABC or a single-argument callable
            treename : str
                name of tree inside each root file, can be ``None``;
                treename can also be defined in fileset, which will override the passed treename
            uproot_options : dict, optional
                Any options to pass to ``uproot.open``
            iteritems_options : dict, optional
                Any options to pass to ``tree.iteritems``
            trace : Callable, optional
                A tracing function that determines which columns a processing function
                accesses. It takes two arguments — a processing function (accepting events)
                and a NanoEvents array — and returns an iterable of column name strings.
                See ``coffea.nanoevents.trace.trace`` for the default implementation.
                When provided and preprocessing is needed, tracing is performed and takes
                precedence over fileset-level ``preload``.

        Returns
        -------
            Result or Accumulatable
                When ``use_result_type=True``, returns ``Ok(output)`` or ``Err(exception)``.
                When ``use_result_type=False`` (default), returns the output directly and raises on error.
                When ``savemetrics=True``, the output value is ``(output, metrics)``.

        Raises
        ------
            Exception
                Any failure a recoverable executor captured that is outside the
                ``skipbadfiles`` set, with the partial accumulator attached as
                its ``partial_output`` attribute.
        """
        if uproot_options is None:
            uproot_options = {}
        if iteritems_options is None:
            iteritems_options = {}
        if self.use_result_type:
            result = self.run(
                fileset=fileset,
                processor_instance=processor_instance,
                treename=treename,
                uproot_options=uproot_options,
                iteritems_options=iteritems_options,
                trace=trace,
            )
            if isinstance(result, Err):
                return result
            wrapped_out = result.unwrap()
            if self.use_dataframes:
                return Ok(wrapped_out)  # already the raw out from run()
            exception = wrapped_out.get("exception", 0)
            if self.savemetrics:
                out = (wrapped_out["out"], wrapped_out["metrics"])
            else:
                out = wrapped_out["out"]
            if exception != 0:
                # a recoverable executor captured an allowed failure; anything
                # outside the allowed set was already re-raised by ``_run``
                return Err(exception, value=out)
            return Ok(out)
        wrapped_out = self.run(
            fileset=fileset,
            processor_instance=processor_instance,
            treename=treename,
            uproot_options=uproot_options,
            iteritems_options=iteritems_options,
            trace=trace,
        )
        if self.use_dataframes:
            return wrapped_out  # not wrapped anymore
        if self.savemetrics:
            return wrapped_out["out"], wrapped_out["metrics"]
        return wrapped_out["out"]

    def preprocess(
        self,
        fileset: dict,
        *,
        treename: str | None = None,
        uproot_options: dict | None = {},
        trace: Callable | None = None,
        processor_instance: ProcessorABC | Callable | None = None,
    ) -> Generator:
        """Preprocess the fileset and generate work items

        Parameters
        ----------
            fileset : dict
                A dictionary ``{dataset: [file, file], }``
                Optionally, if some files' tree name differ, the dictionary can be specified:
                ``{dataset: {'treename': 'name', 'files': [file, file]}, }``
                You can also define a different tree name per file in the dictionary:
                ``{dataset: {'files': {file: 'name'}}, }``
                You can also define branches to preload per dataset:
                ``{dataset: {'preload': ['branch1', 'branch2'], 'files': [file, file]}, }``
            treename : str
                name of tree inside each root file, can be ``None``;
                treename can also be defined in fileset, which will override the passed treename
            uproot_options : dict, optional
                Any options to pass to ``uproot.open``
            trace : Callable, optional
                A tracing function that determines which columns a processing function
                accesses. It takes two arguments — a processing function (accepting events)
                and a NanoEvents array — and returns an iterable of column name strings.
                See ``coffea.nanoevents.trace.trace`` for the default implementation.
                When provided, ``processor_instance`` must also be given. Tracing is
                performed using the first openable file per dataset and the result
                overrides any ``preload`` specified in the fileset. If ``None``, no
                tracing is performed and only fileset-level ``preload`` (if any) is used.
            processor_instance : ProcessorABC or Callable, optional
                The processor whose column access will be traced. Required when ``trace``
                is provided.

        Returns
        -------
            chunks : Generator[WorkItem, int, int]
                A generator yielding :class:`WorkItem` chunks ready to be passed to
                :meth:`run`. The caller may ``.send(new_chunksize)`` to adjust the
                target chunksize on the fly; the generator's return value is the
                final chunksize used.
        """
        if trace is not None and processor_instance is None:
            raise ValueError(
                "processor_instance must be provided when trace is specified"
            )
        if self.format == "parquet" and trace is not None:
            raise NotImplementedError(
                "trace/preload is not supported for parquet input"
            )
        if self.format == "parquet" and uproot_options:
            raise ValueError("uproot_options has no effect with format='parquet'")
        if not isinstance(fileset, (Mapping, str)):
            raise ValueError(
                "Expected fileset to be a mapping dataset: list(files) or filename"
            )
        if uproot_options is None:
            uproot_options = {}
        with self._auto_dask_client():
            if self.format == "root":
                fileset = self._limit_preprocess_files(
                    list(self._normalize_fileset(fileset, treename))
                )
                for filemeta in fileset:
                    filemeta.maybe_populate(self.metadata_cache)

                self._preprocess_fileset_root(fileset, uproot_options=uproot_options)
                fileset = self._filter_badfiles(fileset)

                if trace is not None:
                    if isinstance(processor_instance, ProcessorABC):
                        process_fn = processor_instance.process
                    else:
                        process_fn = processor_instance
                    self._trace_preload(fileset, trace, process_fn, uproot_options)
            elif self.format == "parquet":
                fileset = self._limit_preprocess_files(
                    list(self._normalize_fileset(fileset, treename))
                )
                if any(filemeta.preload is not None for filemeta in fileset):
                    raise NotImplementedError(
                        "fileset-level 'preload' is not supported for parquet input"
                    )
                for filemeta in fileset:
                    filemeta.maybe_populate(self.metadata_cache)

                self._preprocess_fileset_parquet(fileset)
                fileset = self._filter_badfiles(fileset)

        return self._chunk_generator(fileset, treename)

    def run(
        self,
        fileset: dict | str | list[WorkItem] | Generator,
        processor_instance: ProcessorABC | Callable[[awkward.highlevel.Array], Any],
        *,
        treename: str | None = None,
        uproot_options: dict | None = {},
        iteritems_options: dict | None = {},
        trace: Callable | None = None,
    ) -> Result | Accumulatable:
        """Run the processor_instance on a given fileset

        Parameters
        ----------
            fileset : dict | str | List[WorkItem] | Generator
                Fileset can be one of the following:

                - A dictionary ``{dataset: [file, file], }``
                  Optionally, if some files' tree name differ, the dictionary can be specified:
                  ``{dataset: {'treename': 'name', 'files': [file, file]}, }``
                  You can also define a different tree name per file in the dictionary:
                  ``{dataset: {'files': {file: 'name'}}, }``
                  You can also define branches to preload per dataset:
                  ``{dataset: {'preload': ['branch1', 'branch2'], 'files': [file, file]}, }``
                - A single file name
                - File chunks for self.preprocess()
                - Chunk generator
            processor_instance : ProcessorABC or Callable
                An instance of a class deriving from ProcessorABC or a single-argument callable
            treename : str, optional
                name of tree inside each root file, can be ``None``;
                treename can also be defined in fileset, which will override the passed treename
                Not needed if processing premade chunks
            uproot_options : dict, optional
                Any options to pass to ``uproot.open``
            iteritems_options : dict, optional
                Any options to pass to ``tree.iteritems``
            trace : Callable, optional
                A tracing function that determines which columns a processing function
                accesses. It takes two arguments — a processing function (accepting events)
                and a NanoEvents array — and returns an iterable of column name strings.
                See ``coffea.nanoevents.trace.trace`` for the default implementation.
                When provided and preprocessing is needed, tracing is performed and takes
                precedence over fileset-level ``preload``.

        Returns
        -------
            Result or Accumulatable
                When ``use_result_type=True``, returns ``Ok(output)`` on success
                and ``Err(exception)`` on failure (exceptions are captured, not
                raised). When ``use_result_type=False`` (default), returns the
                raw output dict and exceptions propagate. Its ``"failed"`` entry
                is the same as ``metrics["failed"]``, see ``savemetrics``. See
                ``__call__`` for the user-facing output with ``savemetrics`` /
                ``use_dataframes`` extraction applied.

        Raises
        ------
            Exception
                Any failure a recoverable executor captured that is outside the
                ``skipbadfiles`` set, with the partial accumulator attached as
                its ``partial_output`` attribute.
        """
        if not self.use_result_type:
            return self._run(
                fileset,
                processor_instance,
                treename=treename,
                uproot_options=uproot_options,
                iteritems_options=iteritems_options,
                trace=trace,
            )
        try:
            return Ok(
                self._run(
                    fileset,
                    processor_instance,
                    treename=treename,
                    uproot_options=uproot_options,
                    iteritems_options=iteritems_options,
                    trace=trace,
                )
            )
        except Exception as e:
            # Match against the full exception chain to stay consistent with
            # ``automatic_retries`` — a wrapped exception whose ``__cause__``
            # matches ``skipbadfiles`` should still surface as ``Err``.
            if any(
                isinstance(c, self._allowed_exceptions) for c in _exception_chain(e)
            ):
                return Err(e)
            raise

    def _collect_mapped(self, chunks: list, results: list) -> tuple:
        """Turn the per-chunk results of a ``reduce=False`` executor into the output of :meth:`run`"""
        out, processed, failed, metrics = {}, set(), {}, None
        exception = 0
        for chunk, result in zip(chunks, results):
            if result.is_err():
                chain = _exception_chain(result.exception)
                matched = next(
                    (c for c in chain if isinstance(c, self._allowed_exceptions)), None
                )
                if matched is not None:
                    failed[chunk] = f"{type(matched).__name__}: {matched}"
                elif exception == 0:
                    exception = result.exception
                continue
            value = result.unwrap()
            if "failed" in value:
                failed.update(value["failed"])
                continue
            out[chunk] = value["out"]
            processed.update(value["processed"])
            if "metrics" in value:
                metrics = accumulate([value["metrics"]], metrics)
        if not processed and exception == 0:
            return None, 0
        wrapped_out = {"out": out, "processed": processed, "failed": failed}
        if metrics is not None:
            wrapped_out["metrics"] = metrics
        return wrapped_out, exception

    @contextmanager
    def _auto_dask_client(self):
        if self.use_dataframes:
            # the lazy dd.DataFrame handed back to the caller outlives this call
            # and needs a live client, so leave DaskExecutor to make and keep one
            yield None
            return
        auto = []
        if isinstance(self.executor, DaskExecutor) and self.executor.client is None:
            auto.append(self.executor)
        if (
            self.pre_executor is not self.executor
            and isinstance(self.pre_executor, DaskExecutor)
            and self.pre_executor.client is None
        ):
            auto.append(self.pre_executor)
        if not auto:
            yield None
            return
        client = _import_distributed().client.Client(threads_per_worker=1)
        for ex in auto:
            ex.client = client
        try:
            yield client
        finally:
            for ex in auto:
                ex.client = None
            client.close()

    def _run(
        self,
        fileset: dict | str | list[WorkItem] | Generator,
        processor_instance: ProcessorABC | Callable[[awkward.highlevel.Array], Any],
        *,
        treename: str | None = None,
        uproot_options: dict | None = {},
        iteritems_options: dict | None = {},
        trace: Callable | None = None,
    ) -> Accumulatable:
        with self._auto_dask_client():
            try:
                out = self._run_impl(
                    fileset,
                    processor_instance,
                    treename=treename,
                    uproot_options=uproot_options,
                    iteritems_options=iteritems_options,
                    trace=trace,
                )
            finally:
                # executors that process chunks in this thread leave the last file open
                _close_cached_root_file()
        if self.use_dataframes:
            return out
        exception = out.get("exception", 0)
        if exception != 0 and not any(
            isinstance(c, self._allowed_exceptions) for c in _exception_chain(exception)
        ):
            # a recoverable executor captured this; the caller still gets the
            # work that did complete, per the recoverable contract
            exception.partial_output = out["out"]
            raise exception
        return out

    def _run_impl(
        self,
        fileset: dict | str | list[WorkItem] | Generator,
        processor_instance: ProcessorABC | Callable[[awkward.highlevel.Array], Any],
        *,
        treename: str | None = None,
        uproot_options: dict | None = {},
        iteritems_options: dict | None = {},
        trace: Callable | None = None,
    ) -> Accumulatable:
        if uproot_options is None:
            uproot_options = {}
        if iteritems_options is None:
            iteritems_options = {}
        if self.format == "parquet" and (uproot_options or iteritems_options):
            raise ValueError(
                "uproot_options/iteritems_options have no effect with format='parquet'"
            )
        if not isinstance(processor_instance, ProcessorABC) and not callable(
            processor_instance
        ):
            raise ValueError(
                "Expected processor_instance to derive from ProcessorABC or be a single-argument callable"
            )

        meta = False
        if not isinstance(fileset, (Mapping, str)):
            if isinstance(fileset, Generator) or isinstance(fileset[0], WorkItem):
                meta = True
            else:
                raise ValueError(
                    "Expected fileset to be a mapping dataset: list(files) or filename"
                )

        if meta:
            chunks = fileset
        else:
            chunks = self.preprocess(
                fileset,
                treename=treename,
                uproot_options=uproot_options,
                trace=trace,
                processor_instance=processor_instance,
            )

        if self.processor_compression is None:
            pi_to_send = processor_instance
        else:
            pi_to_send = lz4f.compress(
                cloudpickle.dumps(processor_instance),
                compression_level=self.processor_compression,
            )
        # hack around dask/dask#5503 which is really a silly request but here we are
        if isinstance(self.executor, DaskExecutor):
            self.executor.heavy_input = pi_to_send
            closure = partial(
                self._work_function,
                self.format,
                self.xrootdtimeout,
                self.schema,
                self.use_dataframes,
                self.savemetrics,
                processor_instance="heavy",
                uproot_options=uproot_options,
                iteritems_options=iteritems_options,
                checkpointer=self.checkpointer,
                cache_function=partial(self.get_cache, self.cachestrategy),
            )
        else:
            closure = partial(
                self._work_function,
                self.format,
                self.xrootdtimeout,
                self.schema,
                self.use_dataframes,
                self.savemetrics,
                processor_instance=pi_to_send,
                uproot_options=uproot_options,
                iteritems_options=iteritems_options,
                checkpointer=self.checkpointer,
                cache_function=partial(self.get_cache, self.cachestrategy),
            )

        chunks = list(chunks)
        if len(chunks) == 0:
            raise ValueError(
                "No chunks survived preprocessing.\n"
                "If you used skipbadfiles=True or similar, it is possible all your files are bad."
            )

        exe_args = {
            "unit": "chunk",
            "function_name": type(processor_instance).__name__,
        }
        executor = self.executor.copy(**exe_args)

        closure = partial(
            self.automatic_retries,
            0 if isinstance(executor, DaskExecutor) else self.retries,
            self.skipbadfiles,
            closure,
            use_result_type=self.use_result_type,
            report_skipped=not self.use_dataframes,
        )

        wrapped_out, e = executor(chunks, closure, None)
        if not executor.reduce:
            wrapped_out, e = self._collect_mapped(chunks, wrapped_out)
        if wrapped_out is None or "out" not in wrapped_out:
            raise ValueError(
                "No chunks returned results, verify ``processor`` instance structure.\n"
                "If you used skipbadfiles=True or similar, it is possible all your files are bad."
            )
        wrapped_out["exception"] = e
        if not self.use_dataframes:
            # a recoverable executor stops at the first exception, and doesn't
            # tell which chunk raised it
            failed = wrapped_out.setdefault("failed", {})
            processed = wrapped_out["processed"]
            for chunk in chunks:
                if chunk not in processed and chunk not in failed:
                    failed[chunk] = None

        if (
            not self.use_dataframes
            and executor.reduce
            and hasattr(processor_instance, "postprocess")
            and callable(processor_instance.postprocess)
        ):
            postprocess_out = processor_instance.postprocess(wrapped_out["out"])
            if postprocess_out is not None:
                wrapped_out["out"] = postprocess_out

        if "metrics" in wrapped_out.keys():
            wrapped_out["metrics"]["chunks"] = len(chunks)
            wrapped_out["metrics"]["failed"] = wrapped_out["failed"]
            for k, v in wrapped_out["metrics"].items():
                if isinstance(v, set):
                    wrapped_out["metrics"][k] = list(v)
        if self.use_dataframes:
            return wrapped_out["out"]
        else:
            return wrapped_out
