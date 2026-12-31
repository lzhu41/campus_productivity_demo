"""Generations of a library on disk: what is published, who reads it, what may be removed.

<name>/CURRENT names the published generation and PENDING the checkpoint of an unfinished build;
each generation below gens/ is written once. A library of the older layout (no CURRENT, a
manifest.json in its root) is read as the generation "legacy". All of this is coordinated in
memory: one page server process per libraries directory.
"""
import errno
import json
import logging
import os
import re
import secrets
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from ingest import InputError

GEN = re.compile(r"\d{10,16}-[0-9a-f]{8}")
LEGACY = "legacy"
LEGACY_PARTS = ("manifest.json", "cache", "thumbs", "index")
STALE_PENDING = 7*86400
SYNC_RETRY = 30
log = logging.getLogger("library")


class Conflict(InputError):
    """The request does not fit what the server is doing (HTTP 409)."""


class Gone(InputError):
    """A generation that has been reclaimed (HTTP 410)."""


class Fatal(Exception):
    """The build cannot go on: what it would publish could be incomplete."""


def read_json(path):
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def folder(root, gen):
    return root if gen == LEGACY else root/"gens"/gen


def manifest_of(root, gen):
    return read_json(folder(root, gen)/"manifest.json")


def pointer(root, name):
    """What CURRENT or PENDING names; None without the file, "" when it cannot be read."""
    try:
        return (root/name).read_text("ascii").strip()
    except (FileNotFoundError, NotADirectoryError):
        return None
    except (OSError, ValueError):
        return ""


def status(root):
    """(published, generation, pending): published is current, legacy, never or broken."""
    current = pointer(root, "CURRENT")
    if current is not None:
        ok = GEN.fullmatch(current) and manifest_of(root, current) is not None
        published, gen = ("current", current) if ok else ("broken", None)
    elif (root/"manifest.json").exists():
        ok = manifest_of(root, LEGACY) is not None
        published, gen = ("legacy", LEGACY) if ok else ("broken", None)
    else:
        published, gen = "never", None
    pending = pointer(root, "PENDING")
    if not (pending and GEN.fullmatch(pending) and (root/"gens"/pending).is_dir()):
        pending = None
    return published, gen, pending


def fsync_file(path):
    fd = os.open(path, os.O_RDWR if os.name == "nt" else os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_dir(path):
    if os.name != "nt":
        fsync_file(path)


def sync_generation(base, root, gen):
    """Make everything a generation publishes durable, hard links included.
    Returns the files that could not be; a directory that cannot be raises."""
    target, seen, bad = folder(root, gen), set(), []
    for current, _, files in os.walk(target):
        for name in files:
            path = Path(current, name)
            try:
                info = path.stat()
                if (info.st_dev, info.st_ino) not in seen:
                    seen.add((info.st_dev, info.st_ino))
                    fsync_file(path)
            except OSError:
                bad.append(path)
    if not bad:
        for path in [*(target/part for part in ("cache", "thumbs", "index")), target, target.parent, root, base]:
            if path.is_dir():
                fsync_dir(path)
    return bad


def adopt(source, target, names):
    """Take the files of one cache entry into a new generation, the last name last.
    Shared files are never rewritten in place. False: unreadable, to be computed anew."""
    made = []
    try:
        for name in names:
            temp = target/f"{name}.tmp-{secrets.token_hex(4)}"
            made.append(temp)
            try:
                os.link(source/name, temp)
            except OSError as exc:
                if exc.errno == errno.EIO:
                    raise
                if exc.errno == errno.ENOSPC:
                    raise Fatal("磁盘空间不足 / No space left") from exc
                try:
                    shutil.copyfile(source/name, temp)
                except OSError as broken:
                    raise Fatal("复制缓存失败 / Cache copy failed: "+str(broken)[:200]) from broken
        for index, name in enumerate(names):
            os.replace(made[index], target/name)
            made[index] = target/name
    except (OSError, Fatal) as exc:
        for path in made:
            path.unlink(missing_ok=True)
        if isinstance(exc, Fatal):
            raise
        return False
    return True


class Store:
    """The one place that knows who reads and who writes each library of this process."""

    def __init__(self):
        self.lock = threading.RLock()
        self.refs = {}  # {(root, generation): readers}
        self.building = {}  # {root: the generation being written}
        self.deleting = set()
        self.unsynced = {}  # {root: generations a pointer may or may not name after a crash}
        self.suspect = {}  # {root: entries whose files could not be made durable}

    def distrusted(self, root):
        """Entries that must be computed anew: what they share with a generation is in doubt."""
        with self.lock:
            saved = read_json(root/"RECOMPUTE") or {}
            return self.suspect.get(root, set()) | set(saved.get("entries", ()))

    def distrust(self, root, idents):
        with self.lock:
            entries = self.distrusted(root) | set(idents)
            self.suspect[root] = entries
            try:
                (root/"RECOMPUTE").write_text(json.dumps(dict(entries=sorted(entries))), "utf-8")
            except OSError as exc:  # still known until a restart
                log.warning("library %s: %s", root.name, exc)

    def trust(self, root):
        with self.lock:
            self.suspect.pop(root, None)
            (root/"RECOMPUTE").unlink(missing_ok=True)

    def hold(self, root, gen):
        with self.lock:
            self.refs[root, gen] = self.refs.get((root, gen), 0)+1

    def release(self, root, gen):
        with self.lock:
            self.refs[root, gen] -= 1
            if not self.refs[root, gen]:
                del self.refs[root, gen]
        self.cleanup(root)

    @contextmanager
    def read(self, root, gen=None):
        """Keep one published generation (the current one by default) while it is read."""
        with self.lock:
            if root in self.deleting:
                raise InputError("资料库正在删除 / Library is being deleted")
            published, current, pending = status(root)
            if gen is None:
                if published == "broken":
                    raise InputError("资料库损坏 / Library broken")
                if published == "never":
                    raise InputError("资料库不存在 / Library not found")
                gen = current
            elif (not (gen == LEGACY or GEN.fullmatch(gen))
                  or gen != current and gen in (pending, self.building.get(root))
                  or manifest_of(root, gen) is None):
                raise Gone("结果已过期，请重新检索 / Results expired, search again")
            self.hold(root, gen)
        try:
            yield gen
        finally:
            self.release(root, gen)

    def begin(self, root):
        """A new, empty generation to build into."""
        with self.lock:
            if root in self.deleting:
                raise Conflict("资料库正在删除 / Library is being deleted")
            (root/"gens").mkdir(parents=True, exist_ok=True)
            while True:
                gen = f"{int(time.time()*1000)}-{secrets.token_hex(4)}"
                try:
                    (root/"gens"/gen).mkdir()
                    break
                except FileExistsError:
                    pass
            self.building[root] = gen
        return gen

    def end(self, root):
        with self.lock:
            self.building.pop(root, None)
        self.cleanup(root)

    def protected(self, root):
        published, current, pending = status(root)
        keep = {current, pending, self.building.get(root), *self.unsynced.get(root, ())}
        keep.update(gen for (path, gen), count in self.refs.items() if path == root and count)
        if published == "current":
            keep.add(manifest_of(root, current).get("previous_published_gen"))
        return keep

    def cleanup(self, root):
        """Remove the generations nothing needs: renamed away under the lock, deleted outside it."""
        trash = []
        try:
            with self.lock:
                if root in self.deleting or not root.is_dir():
                    return
                published, _, pending = status(root)
                if published == "broken":
                    return
                keep, gens = self.protected(root), root/"gens"
                for path in list(gens.iterdir()) if gens.is_dir() else []:
                    if path.name.startswith(".retiring-"):
                        trash.append(path)
                    elif path.name not in keep:
                        retired = gens/f".retiring-{path.name}"
                        path.rename(retired)
                        trash.append(retired)
                parts = [root/part for part in LEGACY_PARTS if (root/part).exists()]
                if published == "current" and LEGACY not in keep and parts:
                    retired = gens/f".retiring-legacy-{secrets.token_hex(4)}"
                    retired.mkdir()
                    for part in parts:  # manifest.json first: the rest is then no library
                        part.rename(retired/part.name)
                    trash.append(retired)
            for path in trash:
                shutil.rmtree(path, ignore_errors=True)
            with self.lock:
                if (root.is_dir() and root not in self.building and status(root)[0] == "never"
                        and not status(root)[2] and not any(path == root for path, _ in self.refs)):
                    for name in ("PENDING", "RECOMPUTE"):
                        (root/name).unlink(missing_ok=True)
                    for path in (root/"gens", root):
                        if path.is_dir() and not any(path.iterdir()):
                            path.rmdir()
        except OSError as exc:  # tried again the next time
            log.warning("library cleanup of %s: %s", root.name, exc)

    def point(self, root, name, gen):
        """Write CURRENT or PENDING. False: replaced, but not known to survive a power cut."""
        old = pointer(root, name)
        temp = root/f"{name}.tmp-{secrets.token_hex(4)}"
        try:
            temp.write_text(gen+"\n", "ascii")
            fsync_file(temp)
            os.replace(temp, root/name)
        except OSError:
            temp.unlink(missing_ok=True)
            raise
        try:
            fsync_dir(root)
        except OSError as exc:
            log.warning("%s of %s may not be durable: %s", name, root.name, exc)
            with self.lock:
                first = root not in self.unsynced
                before = {old} if old else {LEGACY} if name == "CURRENT" else set()
                self.unsynced.setdefault(root, set()).update(before | {gen})
            if first:
                threading.Thread(target=self.resync, args=(root,), daemon=True).start()
            return False
        return True

    def resync(self, root):
        while True:
            time.sleep(SYNC_RETRY)
            with self.lock:
                covered = set(self.unsynced.get(root, ()))
            if not covered or not root.is_dir():
                break
            try:
                fsync_dir(root)
            except OSError:
                continue
            with self.lock:
                self.unsynced.get(root, set()).difference_update(covered)
                if not self.unsynced.get(root):
                    break
        with self.lock:
            self.unsynced.pop(root, None)
        self.cleanup(root)

    def drop_pending(self, root):
        (root/"PENDING").unlink(missing_ok=True)
        try:
            fsync_dir(root)
        except OSError:
            pass  # a checkpoint that comes back is removed or resumed like any other

    def busy(self, root):
        return root in self.building or any(path == root for path, _ in self.refs)

    def remove(self, roots):
        """Delete whole libraries: all of them, or none when one is in use."""
        with self.lock:
            if any(self.busy(root) or root in self.deleting for root in roots):
                raise Conflict("资料库正被读取，请稍后再试 / Busy")
            self.deleting.update(roots)
        try:
            for root in roots:
                shutil.rmtree(root)
        finally:
            with self.lock:
                self.deleting.difference_update(roots)
                for root in roots:
                    self.unsynced.pop(root, None)
                    self.suspect.pop(root, None)

    def startup(self, base):
        """After a restart: settle the pointers, expire old checkpoints, remove leftovers."""
        for root in list(base.iterdir()) if base.is_dir() else []:
            if not root.is_dir() or root.is_symlink():
                continue
            try:
                fsync_dir(root)
                published, _, pending = status(root)
                if published == "broken":
                    log.warning("library %s is broken; it can only be deleted", root.name)
                    continue
                if pending and time.time()-(root/"PENDING").stat().st_mtime > STALE_PENDING:
                    if published == "never":
                        self.remove([root])
                        continue
                    self.drop_pending(root)
                self.cleanup(root)
            except OSError as exc:
                log.warning("library %s: %s", root.name, exc)


STORE = Store()
