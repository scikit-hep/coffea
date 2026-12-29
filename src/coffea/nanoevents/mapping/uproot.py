import json
import warnings

import awkward
import numpy
import uproot

from coffea.nanoevents.mapping.base import BaseSourceMapping, UUIDOpener
from coffea.nanoevents.util import quote, tuple_to_key
from coffea.util import _is_interpretable


class TrivialUprootOpener(UUIDOpener):
    def __init__(self, uuid_pfnmap, uproot_options={}):
        super().__init__(uuid_pfnmap)
        self._uproot_options = uproot_options

    def open_uuid(self, uuid):
        pfn = self._uuid_pfnmap[uuid]
        rootdir = uproot.open({pfn: None}, **self._uproot_options)
        if str(rootdir.file.uuid) != uuid:
            raise RuntimeError(
                f"UUID of file {pfn} does not match expected value ({uuid})"
            )
        return rootdir


class CannotBeNanoEvents(Exception):
    pass


def _rntuple_first_leaf_path(form, path):
    while True:
        if form["class"] == "RecordArray" and form["contents"]:
            # tuples have no field names, and uproot calls their subfields 0, 1, ...
            field = form["fields"][0] if form["fields"] is not None else "0"
            path = f"{path}.{field}"
            form = form["contents"][0]
        elif "content" in form and form["class"] != "RegularArray":
            form = form["content"]
        else:
            # below a RegularArray, subfields are read with the whole field
            return path


def _preloaded(preloaded_arrays, path, start, stop):
    # RNTuple preloads are keyed by top-level field, so walk down to the subfield
    if preloaded_arrays is None:
        return None
    top, *subfields = path.split(".")
    if top not in preloaded_arrays:
        return None
    array = preloaded_arrays[top][start:stop]
    for field in subfields:
        if field not in awkward.fields(array):
            return None
        array = array[field]
    return array


def _lazify_form(form, prefix, docstr=None, typestr=None, path=None):
    """
    If ``path`` is given, ``form`` belongs to the RNTuple field at that path and
    ``prefix`` starts by loading it. Every subfield of a record is then loaded
    by its own path, so reading one leaf does not read the whole field.
    """
    if not isinstance(form, dict) or "class" not in form:
        raise RuntimeError("form should have been normalized by now")

    parameters = _lazify_parameters(
        form.get("parameters", {}), docstr=docstr, typestr=typestr
    )
    if form["class"].startswith("ListOffset"):
        form["parameters"] = {
            key: value
            for key, value in form.get("parameters", {}).items()
            if key not in ("__doc__", "typename")
        }
        # awkward will add !offsets
        if path is None:
            form["form_key"] = quote(prefix)
        else:
            # the offsets are the same for all leaves, so any one of them is enough
            leaf_path = _rntuple_first_leaf_path(form, path)
            form["form_key"] = quote(leaf_path + prefix[len(path) :])
        form["content"] = _lazify_form(
            form["content"],
            prefix + ",!content",
            docstr=docstr,
            typestr=typestr,
            path=path,
        )
    elif form["class"] == "NumpyArray":
        form["form_key"] = quote(prefix)
        if parameters:
            form["parameters"] = parameters
    elif form["class"] == "RegularArray":
        # uproot does not keep the fixed size when reading a subfield of a
        # std::array, so the subfields below it are read with the whole field
        form["content"] = _lazify_form(
            form["content"], prefix + ",!content", docstr=docstr, typestr=typestr
        )
        if parameters:
            form["parameters"] = parameters
    elif form["class"] == "IndexedOptionArray":
        if (
            form["content"]["class"] != "NumpyArray"
            or form["content"]["primitive"] != "bool"
        ):
            raise ValueError(
                "Only boolean NumpyArrays can be created dynamically if "
                "missing in file!"
            )
        assert prefix.endswith("!load")
        form["form_key"] = quote(prefix + "allowmissing,!index")
        form["content"] = _lazify_form(
            form["content"],
            prefix + "allowmissing,!content",
            docstr=docstr,
            typestr=typestr,
        )
        if parameters:
            form["parameters"] = parameters
    elif form["class"] == "RecordArray":
        newfields, newcontents = [], []
        fields = (
            form["fields"]
            if form["fields"] is not None
            else [str(i) for i in range(len(form["contents"]))]
        )
        for field, value in zip(fields, form["contents"]):
            if "," in field or "!" in field:
                # Could also skip here
                raise CannotBeNanoEvents(
                    f"A subform contains a field with invalid characters: {field}"
                )
            elif field.startswith("@"):
                # workaround uproot5 bug
                continue

            newfields.append(field)
            if path is None:
                newcontents.append(_lazify_form(value, prefix + f",{field},!item"))
            else:
                subfield_path = f"{path}.{field}"
                newcontents.append(
                    _lazify_form(
                        value,
                        subfield_path + prefix[len(path) :],
                        path=subfield_path,
                    )
                )
        form["fields"] = newfields
        form["contents"] = newcontents
        if parameters:
            form["parameters"] = parameters
    else:
        raise CannotBeNanoEvents("Unknown form")
    return form


def _lazify_parameters(form_parameters, docstr=None, typestr=None):
    parameters = {}
    if "__array__" in form_parameters:
        parameters["__array__"] = form_parameters["__array__"]
    if docstr is not None:
        parameters["__doc__"] = docstr
    if typestr is not None:
        parameters["typename"] = typestr
    if "typename" in form_parameters:  # eager mode
        parameters["typename"] = form_parameters["typename"]
    return parameters


class UprootSourceMapping(BaseSourceMapping):
    _debug = False
    _fix_awkward_form_of_iter = False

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
        decompression_executor=None,
        interpretation_executor=None,
        preloaded_arrays=None,
        buffer_cache=None,
    ):
        super().__init__(
            fileopener=fileopener,
            start=start,
            stop=stop,
            cache=cache,
            access_log=access_log,
            file_handle=file_handle,
            use_ak_forth=use_ak_forth,
            virtual=virtual,
            buffer_cache=buffer_cache,
        )
        self.decompression_executor = (
            decompression_executor or uproot.source.futures.TrivialExecutor()
        )
        self.interpretation_executor = (
            interpretation_executor or uproot.source.futures.TrivialExecutor()
        )
        self.preloaded_arrays = preloaded_arrays

    @classmethod
    def _extract_base_form(cls, tree, iteritems_options={}):
        branch_forms = {}
        for key, branch in tree.iteritems(**iteritems_options):
            if key in branch_forms:
                warnings.warn(
                    f"Found duplicate branch {key} in {tree}, taking first instance"
                )
                continue
            if "," in key or "!" in key:
                warnings.warn(
                    f"Skipping {key} because it contains characters that NanoEvents cannot accept [,!]"
                )
                continue
            if not _is_interpretable(branch):
                continue
            is_rntuple = isinstance(branch, uproot.behaviors.RNTuple.HasFields)
            if is_rntuple:
                form = branch.to_akform()[0].contents[0]
            else:
                form = branch.interpretation.awkward_form(None)
            # until awkward-forth is available, this fixer is necessary
            if cls._fix_awkward_form_of_iter:
                form = uproot._util.recursively_fix_awkward_form_of_iter(
                    awkward, branch.interpretation, form
                )
            form = json.loads(
                form.to_json()
            )  # normalizes form (expand NumpyArray classes)
            try:
                form = _lazify_form(
                    form,
                    f"{key},!load",
                    docstr=branch.description if is_rntuple else branch.title,
                    typestr=branch.typename,
                    path=key if is_rntuple else None,
                )
            except CannotBeNanoEvents as ex:
                warnings.warn(
                    f"Skipping {key} as it is not interpretable by NanoEvents\nDetails: {ex}"
                )
                continue
            branch_forms[key] = form

        return {
            "class": "RecordArray",
            "contents": [*branch_forms.values()],
            "fields": [*branch_forms.keys()],
            "parameters": {
                "__doc__": (
                    tree.description
                    if isinstance(tree, uproot.behaviors.RNTuple.HasFields)
                    else tree.title
                )
            },
            "form_key": None,
        }

    def key_root(self):
        return "UprootSourceMapping:"

    def preload_column_source(self, uuid, path_in_source, source):
        """To save a double-open when using NanoEventsFactory.from_file"""
        key = self.key_root() + tuple_to_key((uuid, path_in_source))
        self._cache[key] = source

    def get_column_handle(self, columnsource, name, allow_missing):
        if allow_missing:
            return columnsource[name] if name in columnsource else None
        return columnsource[name]

    def extract_column(
        self, columnhandle, start, stop, allow_missing, use_ak_forth=True
    ):
        # make sure uproot is single-core since our calling context might not be
        if allow_missing and columnhandle is None:
            return awkward.contents.IndexedOptionArray(
                awkward.index.Index64(numpy.full(stop - start, -1, dtype=numpy.int64)),
                awkward.contents.NumpyArray(numpy.array([], dtype=bool)),
            )
        elif not allow_missing and columnhandle is None:
            raise RuntimeError(
                "Received columnhandle of None when missing column in file is not allowed!"
            )

        is_rntuple = isinstance(columnhandle, uproot.behaviors.RNTuple.HasFields)
        the_array = _preloaded(
            self.preloaded_arrays,
            # a subfield's name is only its last component; its path is unique
            columnhandle.path if is_rntuple else columnhandle.name,
            start,
            stop,
        )
        if the_array is None:
            if is_rntuple:
                the_array = columnhandle.array(
                    entry_start=start,
                    entry_stop=stop,
                    decompression_executor=self.decompression_executor,
                    interpretation_executor=self.interpretation_executor,
                )
            else:
                interp = columnhandle.interpretation
                interp._forth = use_ak_forth

                the_array = columnhandle.array(
                    interp,
                    entry_start=start,
                    entry_stop=stop,
                    decompression_executor=self.decompression_executor,
                    interpretation_executor=self.interpretation_executor,
                    # virtual arrays already share columns between buffers (see
                    # BaseSourceMapping._load_column), so uproot's cache would only
                    # hold another copy of them for as long as the file is open
                    array_cache=None if self._virtual else "inherit",
                )
        if isinstance(the_array.layout, awkward.contents.ListOffsetArray):
            the_array = awkward.Array(the_array.layout.to_packed(True))

        if allow_missing:
            the_array = awkward.Array(
                awkward.contents.IndexedOptionArray(
                    awkward.index.Index64(
                        numpy.arange(stop - start, dtype=numpy.int64)
                    ),
                    awkward.contents.NumpyArray(the_array),
                )
            )

        return the_array

    def __len__(self):
        return self._stop - self._start

    def __iter__(self):
        raise NotImplementedError
