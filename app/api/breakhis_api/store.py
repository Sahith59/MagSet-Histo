"""In-memory result store with a time-to-live and a size cap; optional JSON copies on disk."""
from collections import OrderedDict
import json
import logging
from pathlib import Path
import threading
import time

log = logging.getLogger("breakhis_api")


class ResultStore:
    def __init__(self, ttl_seconds: int, max_items: int, keep_dir: Path | None = None, clock=time.monotonic):
        self.ttl, self.max_items, self.keep_dir, self.clock = ttl_seconds, max_items, keep_dir, clock
        self.items: OrderedDict = OrderedDict()
        self.lock = threading.Lock()

    def _prune(self, now):
        while self.items:
            key, (stored_at, _) = next(iter(self.items.items()))
            if now - stored_at < self.ttl and len(self.items) <= self.max_items:
                break
            self.items.pop(key)

    def put(self, result: dict):
        with self.lock:
            now = self.clock()
            self.items[result["id"]] = (now, result)
            self._prune(now)
        if self.keep_dir is not None:
            self.keep_dir.mkdir(parents=True, exist_ok=True)
            (self.keep_dir / f"{result['id']}.json").write_text(json.dumps(result))
            log.info("Kept result %s on disk (APP_KEEP_RESULTS=1)", result["id"])

    def get(self, result_id: str):
        with self.lock:
            self._prune(self.clock())
            found = self.items.get(result_id)
        return None if found is None else found[1]
