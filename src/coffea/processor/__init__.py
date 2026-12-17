"""A framework for analysis scale-out"""

from .accumulator import (
    Accumulatable,
    AccumulatorABC,
    accumulate,
    column_accumulator,
    defaultdict_accumulator,
    dict_accumulator,
    list_accumulator,
    set_accumulator,
    value_accumulator,
)
from .checkpointer import CheckpointerABC, SimpleCheckpointer
from .executor import (
    DaskExecutor,
    Err,
    FuturesExecutor,
    IterativeExecutor,
    Ok,
    ParslExecutor,
    RayExecutor,
    Result,
    Runner,
)
from .processor import ProcessorABC
from .taskvine_executor import TaskVineExecutor

__all__ = [
    "ProcessorABC",
    "IterativeExecutor",
    "FuturesExecutor",
    "DaskExecutor",
    "ParslExecutor",
    "RayExecutor",
    "TaskVineExecutor",
    "Runner",
    "CheckpointerABC",
    "SimpleCheckpointer",
    "accumulate",
    "Accumulatable",
    "AccumulatorABC",
    "value_accumulator",
    "list_accumulator",
    "set_accumulator",
    "dict_accumulator",
    "defaultdict_accumulator",
    "column_accumulator",
    "Result",
    "Ok",
    "Err",
]
