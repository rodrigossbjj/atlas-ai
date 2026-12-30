import time
from typing import Callable, TypeVar

T = TypeVar("T")


def retry_call(
    fn: Callable[[], T],
    max_retries: int = 2,
    base_delay: float = 0.5,
) -> T:
    """Executa uma chamada com limite máximo de retentativas e backoff exponencial."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries:
                break
            time.sleep(base_delay * (2**attempt))

    assert last_exc is not None
    raise last_exc

