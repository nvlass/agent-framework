"""Sandboxed file tools for the assistant's work directory.

All paths are resolved relative to ``work_dir`` and validated to prevent
path traversal. Absolute paths and ``../``-escapes are rejected.

Errors are raised, not returned as text, so a failed call is reported as a
failure. Every overwrite or edit keeps the previous version under ``.backups/``.
"""

import shutil
from datetime import datetime
from pathlib import Path

_MAX_READ_CHARS = 20_000
_MAX_SEARCH_BYTES = 2_000_000
_MAX_MATCHES = 50
_MAX_MATCH_CHARS = 200
_BACKUP_DIR = ".backups"
_KEEP_BACKUPS = 5


class FileTools:
    def __init__(self, work_dir: Path, max_read_chars: int = _MAX_READ_CHARS) -> None:
        self._max_read = max_read_chars
        self._root = Path(work_dir).expanduser().resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def work_dir(self) -> Path:
        return self._root

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def write_file(self, path: str, content: str, append: bool = False) -> str:
        target = self._writable(path)
        if target.is_dir():
            raise ValueError(f"Is a directory: {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if append:
            with target.open("a", encoding="utf-8", newline="") as f:
                f.write(content)
            return f"Appended to {path} ({len(content):,} chars)"
        if not target.exists():
            self._write(target, content)
            return f"Written {path} ({len(content):,} chars)"
        old_size = target.stat().st_size
        self._backup(target)
        self._write(target, content)
        return (f"Overwrote {path}: was {old_size:,} bytes, now "
                f"{target.stat().st_size:,}. restore_file brings the old version back.")

    def edit_file(self, path: str, old_text: str, new_text: str,
                  replace_all: bool = False) -> str:
        target = self._writable(path)
        text = self._read_exact(target, path)
        if not old_text:
            raise ValueError("old_text is empty. To add text at the end, use write_file with append=true.")
        if old_text == new_text:
            raise ValueError("old_text and new_text are identical; nothing to change.")
        if old_text not in text and "\r\n" in text:
            old_text = old_text.replace("\r\n", "\n").replace("\n", "\r\n")
            new_text = new_text.replace("\r\n", "\n").replace("\n", "\r\n")
        count = text.count(old_text)
        if count == 0:
            raise ValueError(
                f"old_text not found in {path}. It must match exactly, including "
                "spaces and line breaks. Use search_files or read_file to copy the current text.")
        if count > 1 and not replace_all:
            raise ValueError(
                f"old_text appears {count} times in {path}. Include more surrounding "
                "text to pick one, or set replace_all=true.")
        self._backup(target)
        self._write(target, text.replace(old_text, new_text))
        line = text[:text.index(old_text)].count("\n") + 1
        return (f"Edited {path}: replaced {count} occurrence{'s' if count > 1 else ''}, "
                f"first at line {line}. restore_file undoes it.")

    def read_file(self, path: str, start_line: int = 1, max_lines: int = 0) -> str:
        target = self._existing_file(path)
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        total = len(lines)
        start = max(int(start_line), 1)
        if start > max(total, 1):
            raise ValueError(f"{path} has only {total} lines (asked to start at {start}).")

        wanted = lines[start - 1:]
        if int(max_lines) > 0:
            wanted = wanted[:int(max_lines)]
        shown, size = [], 0
        for line in wanted:
            if size + len(line) > self._max_read:
                break
            shown.append(line)
            size += len(line)

        if not shown and wanted:
            return (wanted[0][:self._max_read]
                    + f"\n\n[Line {start} of {total} is {len(wanted[0]):,} chars; only the first "
                      f"{self._max_read:,} are shown. Don't rewrite this file from what you see.]")
        text = "".join(shown)
        end = start + len(shown) - 1
        if start > 1 or end < total:
            text += f"\n\n[Lines {start}-{end} of {total}."
            if end < total:
                text += f" NOT the whole file: continue with start_line={end + 1}. Change it with edit_file."
            text += "]"
        return text

    def search_files(self, query: str, path: str = ".") -> str:
        if not query:
            raise ValueError("query is empty")
        target = self._safe_resolve(path)
        if not target.exists():
            raise ValueError(f"Not found: {path}")
        needle = query.casefold()
        matches: list[str] = []
        skipped = 0
        for file in [target] if target.is_file() else sorted(target.rglob("*")):
            if not self._searchable(file):
                continue
            data = file.read_bytes() if file.stat().st_size <= _MAX_SEARCH_BYTES else None
            if data is None or b"\0" in data:
                skipped += 1
                continue
            rel = file.relative_to(self._root)
            for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
                if needle in line.casefold():
                    if len(matches) == _MAX_MATCHES:
                        return "\n".join(matches) + (
                            f"\n\n[Stopped at {_MAX_MATCHES} matches; there are more. "
                            "Use a more specific query or a narrower path.]")
                    matches.append(f"{rel}:{number}: {line.strip()[:_MAX_MATCH_CHARS]}")
        note = f"\n\n[{skipped} binary or very large file(s) not searched.]" if skipped else ""
        return ("\n".join(matches) or f"No matches for {query!r} in {path}.") + note

    def restore_file(self, path: str) -> str:
        target = self._writable(path)
        backups = self._backups(target)
        if not backups:
            raise ValueError(f"No earlier version of {path} is kept.")
        content = backups[-1].read_bytes()
        if target.exists():
            self._backup(target)
        backups[-1].unlink(missing_ok=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return (f"Restored the previous version of {path} ({len(content):,} bytes). "
                "Restoring again switches back.")

    def list_files(self, path: str = ".") -> str:
        target = self._safe_resolve(path)
        if not target.exists():
            raise ValueError(f"Directory not found: {path}")
        if not target.is_dir():
            raise ValueError(f"Not a directory: {path}")
        entries = [e for e in sorted(target.iterdir()) if e != self._root / _BACKUP_DIR]
        if not entries:
            return f"Empty directory: {path}"
        lines = []
        for e in entries:
            rel = e.relative_to(self._root)
            if e.is_dir():
                lines.append(f"  {rel}/")
            else:
                size = e.stat().st_size
                lines.append(f"  {rel}  ({size:,} bytes)")
        return f"Work directory ({self._root}):\n" + "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _safe_resolve(self, path: str) -> Path:
        if Path(path).is_absolute():
            raise ValueError(f"Absolute paths not allowed: {path!r}")
        target = (self._root / path).resolve()
        if not target.is_relative_to(self._root):
            raise ValueError(f"Path escapes work directory: {path!r}")
        return target

    def _writable(self, path: str) -> Path:
        target = self._safe_resolve(path)
        if target.is_relative_to(self._root / _BACKUP_DIR):
            raise ValueError(f"{_BACKUP_DIR} is managed automatically; use restore_file.")
        return target

    def _existing_file(self, path: str) -> Path:
        target = self._safe_resolve(path)
        if not target.exists():
            raise ValueError(f"File not found: {path}")
        if not target.is_file():
            raise ValueError(f"Not a file: {path}")
        return target

    def _read_exact(self, target: Path, path: str) -> str:
        self._existing_file(path)
        try:
            with target.open(encoding="utf-8", newline="") as f:
                return f.read()
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path} is not UTF-8 text, so it can't be edited safely.") from exc

    @staticmethod
    def _write(target: Path, content: str) -> None:
        with target.open("w", encoding="utf-8", newline="") as f:
            f.write(content)

    def _searchable(self, file: Path) -> bool:
        return (file.is_file()
                and file.resolve().is_relative_to(self._root)
                and not file.is_relative_to(self._root / _BACKUP_DIR))

    def _backups(self, target: Path) -> list[Path]:
        folder = self._root / _BACKUP_DIR / target.relative_to(self._root)
        return sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []

    def _backup(self, target: Path) -> None:
        folder = self._root / _BACKUP_DIR / target.relative_to(self._root)
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(target, folder / datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        for old in self._backups(target)[:-_KEEP_BACKUPS]:
            old.unlink()
