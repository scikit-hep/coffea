import json
import warnings

import awkward
import numpy
from cachetools import LRUCache
from fsspec.core import OpenFile

from coffea.nanoevents.mapping.base import BaseSourceMapping, UUIDOpener
from coffea.nanoevents.util import quote, tuple_to_key

# A jagged column is requested once per buffer (offsets, content); caching a few
# columns per open file makes that one read.
_PARQUET_COLUMN_CACHE_SIZE = 16


def _row_groups_for_range(file, entry_start, entry_stop):
    """Return overlapping row-group indices and the global offset of the first row read."""
    if entry_start is None or entry_stop is None:
        return None, 0
    meta = file.metadata
    num_row_groups = meta.num_row_groups
    row_groups = []
    first_offset = None
    offset = 0
    if entry_start < entry_stop:
        for i in range(num_row_groups):
            rg_end = offset + meta.row_group(i).num_rows
            if rg_end > entry_start and offset < entry_stop:
                if first_offset is None:
                    first_offset = offset
                row_groups.append(i)
            offset = rg_end
    if len(row_groups) == num_row_groups:
        return None, 0
    if first_offset is None:
        return [], entry_start
    return row_groups, first_offset


# IMPORTANT -> For now the uuid is just the uuid of the pfn.
#              Later we should use the ParquetFile common_metadata to populate.
class TrivialParquetOpener(UUIDOpener):
    class UprootLikeShim:
        def __init__(
            self,
            file,
            dataset=None,
            openfile: OpenFile = None,
            entry_start=None,
            entry_stop=None,
        ):
            """
            Shim to allow uproot to read parquet files via pyArrow
            :param file: Open ParquetReader handle
            :param dataset: Optional dataset to support SkyHook
            :param openfile: If the source for the Parquet used fsspec then we may need to
                             explicitly close the OpenFile instance to clean up any
                             materialized copies.
            :param entry_start: Optional first global entry index to read
            :param entry_stop: Optional exclusive upper entry index to read
            """
            self.file = file
            self.dataset = dataset
            self.openfile = openfile
            self._column_cache = LRUCache(_PARQUET_COLUMN_CACHE_SIZE)
            self._row_groups, self.entry_offset = _row_groups_for_range(
                file, entry_start, entry_stop
            )

        def __del__(self):
            """
            If we used fsspec to open the ParquetReader then there may be a
            materialized view of the file floating around. Make sure we close it to
            remove it from the local drive
            """
            if self.openfile:
                self.openfile.close()

        def read(self, column_name):
            try:
                return self._column_cache[column_name]
            except KeyError:
                pass
            # make sure uproot is single-core since our calling context might not be
            if self.dataset is not None:
                table = self.dataset.to_table(use_threads=False, columns=[column_name])
            elif self._row_groups is not None:
                table = self.file.read_row_groups(
                    self._row_groups, columns=[column_name], use_threads=False
                )
            else:
                table = self.file.read([column_name], use_threads=False)
            self._column_cache[column_name] = table
            return table

        # for right now spoof the notion of directories in files
        # parquet can do it but we've gotta convince people to
        # use it like that
        def __getitem__(self, name):
            return self.file

    def __init__(self, uuid_pfnmap, parquet_options={}):
        super().__init__(uuid_pfnmap)
        self._parquet_options = parquet_options
        self._schema_map = None

    def open_uuid(self, uuid):
        import pyarrow.parquet as pq

        pfn = self._uuid_pfnmap[uuid]
        parfile = pq.ParquetFile(pfn, **self._parquet_options)
        pqmeta = parfile.schema_arrow.metadata
        pquuid = None if pqmeta is None else pqmeta.get(b"uuid", None)
        pfn = None if pqmeta is None else pqmeta.get(b"url", None)
        if str(pquuid) != uuid:
            raise RuntimeError(
                f"UUID of file {pfn} does not match expected value ({uuid})"
            )
        return TrivialParquetOpener.UprootLikeShim(parfile)


def arrow_schema_to_awkward_form(schema):
    import pyarrow as pa
    from awkward._connect.pyarrow import to_awkwardarrow_storage_types

    schema = to_awkwardarrow_storage_types(schema)[1]

    if isinstance(schema, (pa.lib.ListType, pa.lib.LargeListType)):
        value_type = to_awkwardarrow_storage_types(schema.value_type)[1]
        dtype = value_type.to_pandas_dtype()()
        return awkward.forms.ListOffsetForm(
            offsets="i64",
            content=awkward.forms.NumpyForm(
                inner_shape=[],
                primitive=dtype.dtype.name,
            ),
        )
    elif isinstance(schema, pa.lib.DataType):
        dtype = schema.to_pandas_dtype()()
        return awkward.forms.NumpyForm(
            inner_shape=[],
            primitive=dtype.dtype.name,
        )
    else:
        raise Exception("Unrecognized pyarrow array type")
    return None


class ParquetSourceMapping(BaseSourceMapping):
    _debug = False

    class UprootLikeShim:
        def __init__(self, source, column):
            self.source = source
            self.column = column

        def array(self, entry_start, entry_stop):
            import pyarrow as pa

            entry_offset = getattr(self.source, "entry_offset", 0)
            local_start = max(0, entry_start - entry_offset)
            local_stop = max(local_start, entry_stop - entry_offset)
            aspa = self.source.read(self.column)[local_start:local_stop][
                0
            ].combine_chunks()
            if isinstance(aspa, awkward._connect.pyarrow.AwkwardArrowArray):
                aspa = aspa.storage

            out = None
            if isinstance(aspa, (pa.lib.ListArray, pa.lib.LargeListArray)):
                value_type = aspa.type.value_type
                # A sliced (Large)ListArray shares its buffers and records a logical
                # offset; take len+1 offsets from there and rebase to 0 to match flatten().
                dtype = (
                    numpy.int64
                    if isinstance(aspa, pa.lib.LargeListArray)
                    else numpy.int32
                )
                offsets = numpy.frombuffer(aspa.buffers()[1], dtype=dtype)[
                    aspa.offset : aspa.offset + len(aspa) + 1
                ].astype(numpy.int64)
                offsets = awkward.index.Index64(offsets - offsets[0])

                if not isinstance(value_type, pa.lib.DataType):
                    raise Exception(
                        "arrow only accepts single jagged arrays for now..."
                    )
                flat = aspa.flatten()
                content = awkward.contents.NumpyArray(flat)
                out = awkward.contents.ListOffsetArray(offsets, content)
            elif isinstance(aspa, (pa.lib.NumericArray, pa.lib.BooleanArray)):
                out = awkward.contents.NumpyArray(aspa)
            else:
                raise Exception("array is not flat array or jagged list")
            return awkward.Array(out)

    def __init__(
        self,
        fileopener,
        start,
        stop,
        cache=None,
        access_log=None,
        file_handle=None,
        virtual=False,
        buffer_cache=None,
    ):
        super().__init__(
            fileopener=fileopener,
            start=start,
            stop=stop,
            cache=cache,
            access_log=access_log,
            file_handle=file_handle,
            virtual=virtual,
            buffer_cache=buffer_cache,
        )

    @classmethod
    def _extract_base_form(cls, arrow_schema):
        column_forms = {}
        for field in arrow_schema:
            key = field.name
            fmeta = {} if field.metadata is None else field.metadata

            if "," in key or "!" in key:
                warnings.warn(
                    f"Skipping {key} because it contains characters that NanoEvents cannot accept [,!]"
                )
                continue

            form = None
            if b"form" in fmeta:
                form = json.loads(fmeta[b"form"])
            else:
                schema = field.type
                form = arrow_schema_to_awkward_form(schema)
                form = json.loads(form.to_json())

            if (
                form["class"].startswith("ListOffset")
                and form["content"]["class"] == "NumpyArray"  # noqa
            ):
                form["form_key"] = quote(f"{key},!load")
                form["content"]["form_key"] = quote(f"{key},!load,!content")
                if b"title" in fmeta:
                    form["content"]["parameters"] = {
                        "__doc__": fmeta[b"title"].decode()
                    }
                elif "__doc__" not in form["content"]["parameters"]:
                    form["content"]["parameters"] = {"__doc__": key}
            elif form["class"] == "NumpyArray":
                form["form_key"] = quote(f"{key},!load")
                if b"title" in fmeta:
                    form["parameters"] = {"__doc__": fmeta[b"title"].decode()}
                elif "__doc__" not in form["parameters"]:
                    form["parameters"] = {"__doc__": key}
            else:
                warnings.warn(
                    f"Skipping {key} as it is not interpretable by NanoEvents"
                )
                continue
            column_forms[key] = form
        return {
            "class": "RecordArray",
            "contents": [*column_forms.values()],
            "fields": [*column_forms.keys()],
            "parameters": {"__doc__": "parquetfile"},
            "form_key": "",
        }

    def key_root(self):
        return "ParquetSourceMapping:"

    def preload_column_source(self, uuid, path_in_source, source):
        """To save a double-open when using NanoEventsFactory.from_file"""
        key = self.key_root() + tuple_to_key((uuid, path_in_source))
        self._cache[key] = source

    def get_column_handle(self, columnsource, name, allow_missing):
        if allow_missing:
            return (
                ParquetSourceMapping.UprootLikeShim(columnsource, name)
                if name in columnsource.file.schema_arrow.names
                else None
            )
        return ParquetSourceMapping.UprootLikeShim(columnsource, name)

    def extract_column(self, columnhandle, start, stop, allow_missing, **kwargs):
        if allow_missing and columnhandle is None:
            return awkward.contents.IndexedOptionArray(
                awkward.index.Index64(numpy.full(stop - start, -1, dtype=numpy.int64)),
                awkward.contents.NumpyArray(numpy.array([], dtype=bool)),
            )
        elif not allow_missing and columnhandle is None:
            raise RuntimeError(
                "Received columnhandle of None when missing column in file is not allowed!"
            )

        the_array = columnhandle.array(entry_start=start, entry_stop=stop)

        if allow_missing:
            the_array = awkward.contents.IndexedOptionArray(
                awkward.index.Index64(numpy.arange(stop - start, dtype=numpy.int64)),
                awkward.contents.NumpyArray(the_array),
            )

        return the_array

    def __len__(self):
        return self._stop - self._start

    def __iter__(self):
        raise NotImplementedError
