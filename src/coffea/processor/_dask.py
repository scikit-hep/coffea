from dask.distributed.diagnostics.progressbar import ProgressBar
from distributed.client import futures_of
from distributed.core import clean_exception
from distributed.utils import LoopRunner
from rich.progress import Progress
from rich.traceback import Traceback
from tornado.ioloop import IOLoop

from coffea.util import _import_distributed, rich_bar


class RichProgressBar(ProgressBar):
    __loop: IOLoop | None = None

    def __init__(
        self,
        keys,
        scheduler=None,
        interval="100ms",
        complete=False,
        progress_bar=None,
        description="Processing",
        unit="tasks",
    ):
        super().__init__(keys, scheduler, interval, complete)
        if progress_bar is not None:
            if not isinstance(progress_bar, Progress):
                raise ValueError(
                    "progress_bar must be a rich.progress.Progress instance"
                )
            self.pbar = progress_bar
        else:
            self.pbar = rich_bar()
        self.pbar.start()
        try:
            self.task = self.pbar.add_task(description, total=len(keys), unit=unit)

            self._loop_runner = LoopRunner(loop=None)
            self._loop_runner.run_sync(self.listen)
        finally:
            if self.pbar.live.is_started:
                self.pbar.stop()

    @property
    def loop(self) -> IOLoop | None:
        loop = self.__loop
        if loop is None:
            # If the loop is not running when this is called, the LoopRunner.loop
            # property will raise a DeprecationWarning
            # However subsequent calls might occur - eg atexit, where a stopped
            # loop is still acceptable - so we cache access to the loop.
            self.__loop = loop = self._loop_runner.loop
        return loop

    def _draw_stop(self, remaining, all, status, exception=None, **kwargs):
        key = kwargs.get("key")
        traceback = kwargs.get("traceback")

        if status == "error":
            exc_type, exception, tb = clean_exception(exception, traceback)
            if exception is None:
                msg = (
                    f"[red]Task {key!r} was cancelled or failed without an exception"
                    if key is not None
                    else "[red]A task was cancelled or failed without an exception"
                )
                self.pbar.console.print(msg)
            else:
                rtc = Traceback.from_exception(
                    exc_type,
                    exception,
                    tb if tb is not None else exception.__traceback__,
                )
                self.pbar.console.print(rtc)

        if not remaining:
            self.pbar.update(self.task, total=all, completed=all)
        if not remaining or status == "error":
            self.pbar.stop()

    def _draw_bar(self, remaining, all, **kwargs):
        del kwargs
        self.pbar.update(self.task, total=all, completed=all - remaining, refresh=True)


def progress(*futures, complete=True, **kwargs):
    # fallback to normal dask progress bar if any special kwargs are given
    if "multi" in kwargs or "group_by" in kwargs:
        dask_progress = _import_distributed().progress
        dask_progress(*futures, complete=complete, **kwargs)
    else:
        futures = futures_of(futures)
        if not isinstance(futures, (set, list)):
            futures = [futures]
        RichProgressBar(futures, complete=complete, **kwargs)
