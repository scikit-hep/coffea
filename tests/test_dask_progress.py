import io
import threading
import time

import pytest
from rich.console import Console
from rich.progress import Progress

distributed = pytest.importorskip("distributed")

from coffea import processor  # noqa: E402
from coffea.processor._dask import RichProgressBar, progress  # noqa: E402


def _make_stub_bar():
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=120)
    pbar = Progress(console=console)
    pbar.start()
    task = pbar.add_task("Processing", total=2)

    bar = object.__new__(RichProgressBar)
    bar.pbar = pbar
    bar.task = task
    return bar, buf


def test_draw_stop_cancelled_task_without_exception():
    bar, buf = _make_stub_bar()

    bar._draw_stop(remaining=1, all=2, status="error", exception=None, key="task-1")

    assert not bar.pbar.live.is_started
    assert "task-1" in buf.getvalue()
    assert "cancelled or failed without an exception" in buf.getvalue()


def test_draw_stop_cancelled_task_without_key():
    bar, buf = _make_stub_bar()

    bar._draw_stop(remaining=2, all=2, status="error", exception=None)

    assert not bar.pbar.live.is_started
    assert "cancelled or failed without an exception" in buf.getvalue()


def test_draw_stop_error_with_exception_stops_progress_bar():
    bar, buf = _make_stub_bar()
    try:
        raise ValueError("boom-1668")
    except ValueError as err:
        bar._draw_stop(remaining=1, all=2, status="error", exception=err)

    assert not bar.pbar.live.is_started
    assert "ValueError" in buf.getvalue()
    assert "boom-1668" in buf.getvalue()


def test_draw_stop_finished_completes_and_stops():
    bar, _ = _make_stub_bar()

    bar._draw_stop(remaining=0, all=2, status="finished")

    assert not bar.pbar.live.is_started
    assert bar.pbar.tasks[0].completed == 2


def test_init_stops_progress_bar_when_listen_exits_without_draw_stop(monkeypatch):
    buf = io.StringIO()
    pbar = Progress(console=Console(file=buf, force_terminal=False, width=120))

    async def fake_listen(self):
        # Simulates CommClosedError breaking out of listen() before _draw_stop runs.
        return None

    monkeypatch.setattr(RichProgressBar, "listen", fake_listen)
    RichProgressBar([], scheduler="tcp://127.0.0.1:8786", progress_bar=pbar)

    assert not pbar.live.is_started


def _slow_task(item):
    time.sleep(5)
    return {"n": item}


def _failing_task(item):
    raise ValueError(f"failed on {item}")


def test_progress_and_dask_executor_cancelled_task():
    with (
        distributed.LocalCluster(
            n_workers=1,
            threads_per_worker=1,
            processes=False,
            dashboard_address=None,
        ) as cluster,
        distributed.Client(cluster) as client,
    ):
        # 1. progress(future) returns normally instead of raising AttributeError
        buf = io.StringIO()
        pbar = Progress(console=Console(file=buf, force_terminal=False, width=120))
        fut = client.submit(_slow_task, 0)
        timer = threading.Timer(0.25, lambda: client.cancel(fut))
        timer.start()
        try:
            progress(fut, progress_bar=pbar)
        finally:
            timer.cancel()

        assert not pbar.live.is_started
        assert "cancelled or failed without an exception" in buf.getvalue()

        # 2. DaskExecutor surfaces the real CancelledError from work.result()
        cancel_stop = threading.Event()

        def cancel_when_submitted():
            deadline = time.monotonic() + 5.0
            while not cancel_stop.is_set() and time.monotonic() < deadline:
                keys = list(client.futures)
                if keys:
                    time.sleep(0.2)
                    client.cancel([distributed.Future(k, client) for k in keys])
                    return
                time.sleep(0.05)

        canceller = threading.Thread(target=cancel_when_submitted, daemon=True)
        canceller.start()
        try:
            with pytest.raises(distributed.CancelledError):
                processor.DaskExecutor(client=client, status=True)(
                    list(range(2)), _slow_task, None
                )
        finally:
            cancel_stop.set()
            canceller.join(timeout=2)


def test_dask_executor_task_error_surfaces_original_exception():
    with (
        distributed.LocalCluster(
            n_workers=1,
            threads_per_worker=1,
            processes=False,
            dashboard_address=None,
        ) as cluster,
        distributed.Client(cluster) as client,
    ):
        with pytest.raises(ValueError, match="failed on"):
            processor.DaskExecutor(client=client, status=True)(
                [1, 2], _failing_task, None
            )
