from abc import abstractmethod
from collections import Counter
from collections.abc import Mapping
from functools import partial
from typing import NamedTuple

import numpy
from cachetools import LRUCache

from coffea.nanoevents import transforms
from coffea.nanoevents.util import key_to_tuple, tuple_to_key

_MISSING = object()


class Accessed(NamedTuple):
    branch: str
    buffer_key: str


class UUIDOpener:
    def __init__(self, uuid_pfnmap):
        self._uuid_pfnmap = uuid_pfnmap

    @abstractmethod
    def open_uuid(self, uuid):
        pass


class BaseSourceMapping(Mapping):
    _debug = False

    def __init__(
        self,
        fileopener,
        start,
        stop,
        cache=None,
        access_log=None,
        file_handle=None,
        use_ak_forth=False,
        virtual=False,
        buffer_cache=None,
    ):
        self._fileopener = fileopener
        self._cache = cache
        self._access_log = access_log
        self._file_handle = file_handle
        self._start = start
        self._stop = stop
        self._use_ak_forth = use_ak_forth
        self._virtual = virtual
        self._buffer_cache = buffer_cache
        # In virtual mode, every buffer key is requested before any column is read, so
        # a column that several buffers load (e.g. the offsets and content of a jagged
        # branch) is read once and kept until the last of those buffers is built.
        self._column_uses = Counter()
        self._shared_columns = {}
        self.setup()

    def setup(self):
        if self._cache is None:
            self._cache = LRUCache(1)

    @classmethod
    @abstractmethod
    def _extract_base_form(cls, source):
        pass

    def _column_source(self, uuid, path_in_source):
        key = self.key_root() + tuple_to_key((uuid, path_in_source))
        try:
            return self._cache[key]
        except KeyError:
            pass
        source = self._fileopener.open_uuid(uuid)[path_in_source]
        self._cache[key] = source
        return source

    def preload_column_source(self, uuid, path_in_source, source):
        """To save a double-open when using NanoEventsFactory._from_mapping"""
        key = self.key_root() + tuple_to_key((uuid, path_in_source))
        self._cache[key] = source

    @abstractmethod
    def get_column_handle(self, columnsource, name, allow_missing):
        pass

    @abstractmethod
    def extract_column(self, columnhandle, start, stop, allow_missing, **kwargs):
        pass

    @classmethod
    def interpret_key(cls, key):
        uuid, treepath, entryrange, partition, form_key, *layoutattr = key_to_tuple(key)
        start, stop = (int(x) for x in entryrange.split("-"))
        nodes = form_key.split(",")
        if len(layoutattr) == 1:
            nodes.append("!" + layoutattr[0])
        elif len(layoutattr) > 1:
            raise RuntimeError(f"Malformed key: {key}")
        return uuid, treepath, start, stop, partition, nodes

    @staticmethod
    def _column_loads(nodes):
        skip = False
        previous = None
        for node in nodes:
            if skip:
                skip = False
            elif node == "!skip":
                skip = True
            else:
                if node.startswith("!load"):
                    yield previous, node
                previous = node

    def _load_column(self, uuid, treepath, start, stop, name, load):
        column_key = (uuid, treepath, start, stop, name, load)
        column = self._shared_columns.get(column_key, _MISSING)
        if column is _MISSING:
            allow_missing = load == "!loadallowmissing"
            handle = self.get_column_handle(
                self._column_source(uuid, treepath), name, allow_missing
            )
            column = self.extract_column(
                handle, start, stop, allow_missing, use_ak_forth=self._use_ak_forth
            )
        uses = self._column_uses.pop(column_key, 0)
        if uses > 1:
            self._column_uses[column_key] = uses - 1
            self._shared_columns[column_key] = column
        else:
            self._shared_columns.pop(column_key, None)
        return column

    def __getitem__(self, key):
        def _getitem(key, parsed=None):
            if self._buffer_cache is not None:
                cached = self._buffer_cache.get(key, _MISSING)
                if cached is not _MISSING:
                    return cached
            uuid, treepath, start, stop, partition, nodes = (
                parsed if parsed is not None else self.interpret_key(key)
            )
            if self._debug:
                print(
                    "Getting (",
                    key,
                    ") :",
                    uuid,
                    treepath,
                    start,
                    stop,
                    partition,
                    nodes,
                )
            stack = []
            skip = False
            for node in nodes:
                if skip:
                    skip = False
                    continue
                elif node == "!skip":
                    skip = True
                    continue
                elif node.startswith("!load"):
                    handle_name = stack.pop()
                    if self._access_log is not None:
                        self._access_log.append(
                            Accessed(branch=handle_name, buffer_key=key)
                        )
                    stack.append(
                        self._load_column(
                            uuid, treepath, start, stop, handle_name, node
                        )
                    )
                elif node.startswith("!"):
                    tname = node[1:]
                    if not hasattr(transforms, tname):
                        raise RuntimeError(
                            f"Syntax error in form_key: no transform named {tname}"
                        )
                    getattr(transforms, tname)(stack)
                else:
                    stack.append(node)
            if len(stack) != 1:
                raise RuntimeError(f"Syntax error in form key {nodes}")
            out = stack.pop()
            import awkward

            if isinstance(out, awkward.contents.Content):
                out = awkward.to_numpy(out)
            else:
                try:
                    out = numpy.array(out)
                except ValueError:
                    if self._debug:
                        print(out)
                    raise RuntimeError(
                        f"Left with non-bare array after evaluating form key {nodes}"
                    )
            if self._buffer_cache is not None:
                self._buffer_cache[key] = out
            return out

        if self._virtual:
            parsed = self.interpret_key(key)
            uuid, treepath, start, stop, _, nodes = parsed
            for name, load in self._column_loads(nodes):
                self._column_uses[uuid, treepath, start, stop, name, load] += 1
            return partial(_getitem, key, parsed)
        return _getitem(key)

    @abstractmethod
    def __len__(self):
        pass

    @abstractmethod
    def __iter__(self):
        pass
