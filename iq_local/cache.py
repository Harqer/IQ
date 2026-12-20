"""Content-addressed LRU byte store on NVMe with a budget and a disk guard."""

from __future__ import annotations

import hashlib
import os
import shutil
from collections import OrderedDict
from pathlib import Path
from urllib.parse import quote, unquote


def checkpoint_cache_root(root: Path, bucket_id: str, run_prefix: str) -> Path:
    """Keep manifests and shard/INT4 caches isolated by checkpoint identity.

    The full digest avoids collisions and permits safe reuse of the same
    checkpoint across restarts without trusting a cache from another run.
    """
    identity = f"{bucket_id}\0{run_prefix.rstrip('/')}".encode("utf-8")
    return Path(root) / "checkpoints-v2" / hashlib.sha256(identity).hexdigest()


class CacheDiskFullError(RuntimeError):
    """Writing would leave the cache filesystem under the free-space floor."""


class LocalCache:
    def __init__(
        self,
        root: Path,
        budget_bytes: int,
        *,
        min_free_bytes: int = 12 * (1 << 30),
    ) -> None:
        self.root = Path(root)
        self.budget_bytes = int(budget_bytes)
        self.min_free_bytes = int(min_free_bytes)
        if self.budget_bytes<=0 or self.min_free_bytes<0:
            raise ValueError("invalid cache budget")
        self.root.mkdir(parents=True, exist_ok=True)
        self._entries: OrderedDict[str, int] = OrderedDict()  # key -> size, LRU order
        self._pinned: set[str] = set()
        self._bytes = 0
        self._rehydrate()

    def path_for(self, key: str) -> Path:
        if not isinstance(key,str) or not key: raise ValueError("invalid cache key")
        return self.root / ("key-" + quote(key,safe=""))

    def staging_path(self, name: str) -> Path:
        if name not in ("staging.tmp","int4-staging.tmp"): raise ValueError("invalid staging name")
        return self.root / (".staging-" + name)

    def contains(self, key: str) -> bool:
        return key in self._entries

    def commit(self, key: str, tmp_path: Path) -> Path:
        size = os.path.getsize(tmp_path)
        free = shutil.disk_usage(self.root).free
        if free < self.min_free_bytes:
            raise CacheDiskFullError(
                f"free disk {free} bytes < guard {self.min_free_bytes}; refusing write"
            )
        dest = self.path_for(key)
        if size>self.budget_bytes:
            raise CacheDiskFullError("cache entry exceeds configured budget")
        prior=self._entries.get(key,0)
        need=max(0,self._bytes-prior+size-self.budget_bytes)
        victims=[]
        for candidate,n in self._entries.items():
            if need<=0: break
            if candidate!=key and candidate not in self._pinned:
                victims.append(candidate); need-=n
        if need>0:
            raise CacheDiskFullError("cache budget exhausted by pinned entries")
        # Plan first; a rejected insertion never changes resident accounting.
        for victim in victims: self._evict(victim)
        os.replace(tmp_path,dest)
        self._entries[key]=size
        self._entries.move_to_end(key)
        self._bytes+=size-prior
        return dest

    def pin(self, key: str) -> None:
        self._pinned.add(key)

    def unpin(self, key: str) -> None:
        self._pinned.discard(key)

    def usage(self) -> tuple[int, int]:
        return self._bytes, len(self._entries)

    def _evict(self,key: str) -> None:
        self.path_for(key).unlink(missing_ok=True)
        self._bytes-=self._entries.pop(key)

    def _rehydrate(self) -> None:
        found=[]
        for path in self.root.iterdir():
            if path.name in (".staging-staging.tmp", ".staging-int4-staging.tmp"):
                if path.is_symlink() or not path.is_file(): raise ValueError("invalid staging file")
                continue # never trust an interrupted transfer as a committed shard
            if path.is_symlink() or not path.is_file() or not path.name.startswith("key-"):
                raise ValueError("Unrecognized cache entry; use a new v2 cache root (legacy keys are ambiguous)")
            key=unquote(path.name[4:],errors="strict")
            if self.path_for(key)!=path: raise ValueError("noncanonical cache key")
            found.append((key,path.stat()))
        found.sort(key=lambda item:item[1].st_mtime)
        for key,info in found:
            self._entries[key]=info.st_size
            self._bytes+=info.st_size
        while self._bytes>self.budget_bytes:
            self._evict(next(iter(self._entries)))
