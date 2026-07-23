"""
cdn.aio — an asyncio edge with real request coalescing.

Where the synchronous edge can only *count* the origin shield, the async edge
*demonstrates* it: concurrent misses for the same key genuinely overlap on the
event loop, and all but the first coalesce onto a single in-flight origin fetch
via an `asyncio.Future` (single-flight). See the module docstrings for detail.
"""

from .async_edge import AsyncEdgeServer
from .async_origin import AsyncOriginServer

__all__ = ["AsyncEdgeServer", "AsyncOriginServer"]
