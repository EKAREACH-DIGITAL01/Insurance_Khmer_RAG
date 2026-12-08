"""Process-wide admission control for the single-instance deployment."""

import logging
from threading import BoundedSemaphore, Timer

from khmer_rag.config import MAX_CONCURRENT_REQUESTS, PIPELINE_TIMEOUT_SECONDS

_slots = BoundedSemaphore(MAX_CONCURRENT_REQUESTS)
logger = logging.getLogger(__name__)
BUSY_TEXT = "ប្រព័ន្ធកំពុងរវល់។ សូមសាកល្បងម្តងទៀតនៅពេលក្រោយ។"
TIMEOUT_TEXT = "សំណើចំណាយពេលយូរពេក។ សូមសាកល្បងសំណួរខ្លីជាងនេះ។"
ERROR_TEXT = "សូមអភ័យទោស ប្រព័ន្ធមិនអាចឆ្លើយបាននៅពេលនេះ។ សូមសាកល្បងម្តងទៀត។"


def run_bounded_pipeline(target, args):
    """A timed-out worker retains its slot until it actually exits.

    Python cannot kill a thread in a native model call. Keeping the lease avoids
    spawning unbounded workers after cancellation, timeout, or a browser refresh.
    """
    out_q, stop_event = args[-2:]
    if not _slots.acquire(blocking=False):
        out_q.put(("error", BUSY_TEXT))
        return

    def expire():
        stop_event.set()
        out_q.put(("error", TIMEOUT_TEXT))

    timer = Timer(PIPELINE_TIMEOUT_SECONDS, expire)
    timer.daemon = True
    timer.start()
    try:
        if not stop_event.is_set():
            target(*args)
    except Exception as exc:
        logger.error("Pipeline worker failed (%s)", type(exc).__name__)
        out_q.put(("error", ERROR_TEXT))
    finally:
        timer.cancel()
        _slots.release()
