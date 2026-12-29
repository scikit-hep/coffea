import threading

import pytest

from coffea import processor
from coffea.util import rich_bar

distributed = pytest.importorskip("distributed")


@pytest.mark.dask_client
def test_progress_cancelled_task(dask_client):
    from coffea.processor._dask import progress

    never_set = distributed.Event("test_progress_cancelled_task")
    future = dask_client.submit(never_set.wait, 60)
    bar = rich_bar()
    timer = threading.Timer(0.5, future.cancel)
    timer.start()
    # must return, so that DaskExecutor gets to raise the real error
    progress(future, progress_bar=bar)
    timer.join()
    never_set.set()
    assert not bar.live.is_started


@pytest.mark.dask_client
def test_dask_executor_error_with_progress(dask_client):
    def fail(item):
        raise ValueError("bad item")

    executor = processor.DaskExecutor(client=dask_client, retries=0)
    with pytest.raises(ValueError, match="bad item"):
        executor([1, 2], fail, None)
