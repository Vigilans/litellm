from contextvars import ContextVar
from typing import Any

search_router: ContextVar[Any | None] = ContextVar("search_router", default=None)
