"""Read and search the pinned CANN SDK reference mounted for a rollout."""
from functools import lru_cache
from fnmatch import fnmatchcase
from pathlib import Path
from dataclasses import dataclass
from itertools import islice
import subprocess


MOUNT = ".claude/skills/ascendc-docs-search/references/asc-devkit"
IMPLEMENTATION_ALIAS = ".claude/skills/ascendc-docs-search/references/sdk-implementation"
ALIASES = (MOUNT, "/opt/asc-devkit", "$ASC_DEVKIT_DIR", "${ASC_DEVKIT_DIR}")
TREES = ("docs/api", "include", "examples", "impl")
SUFFIXES = {".md", ".h", ".hpp", ".cpp", ".c", ".cc", ".asc", ".py", ".txt"}


def logical_path(name):
    """Return None for paths outside the SDK, and canonicalize the old docs layout."""
    if name == IMPLEMENTATION_ALIAS or name.startswith(IMPLEMENTATION_ALIAS + "/"):
        return "impl" + name[len(IMPLEMENTATION_ALIAS):]
    for alias in ALIASES:
        if name == alias or name.startswith(alias + "/"):
            path = name[len(alias):].removeprefix("/")
            if path == "docs/zh/api" or path.startswith("docs/zh/api/"):
                path = "docs/api" + path[len("docs/zh/api"):]
            return path
    return None


def valid(path):
    return not path.startswith("/") and not any(
        part.startswith(".") for part in path.split("/") if part
    )


@lru_cache(maxsize=4)
def entries(root):
    if not root.is_dir():
        return ()
    paths = []
    for tree in TREES:
        for p in sorted((root / tree).rglob("*")):
            rel = p.relative_to(root).as_posix()
            if (valid(rel) and p.suffix.lower() in SUFFIXES and p.is_file()
                    and not p.is_symlink() and p.resolve().is_relative_to(root)):
                paths.append(rel)
    return tuple(paths)


def read_text_page(file, page=None, *, legacy_limit=24000):
    with file.open(encoding="utf-8", errors="replace") as src:
        if page is None:
            return src.read(legacy_limit)
        offset,limit=page.get("offset",1),page.get("limit",2000)
        if type(offset) is not int or not 0<=offset<=2**53-1 or type(limit) is not int or not 1<=limit<=2**53-1:
            return "Use a nonnegative Read offset and a positive line limit."
        first=max(1,offset)
        lines=[]
        size=0
        for index,line in enumerate(islice(src,first-1,first-1+limit),start=first):
            row=f"{index}\t"+line.rstrip("\r\n")
            if size+len(row)>24000:
                if not lines:
                    return row[:24000]+"\n[Line truncated at the observation limit.]"
                return "\n".join([*lines,f"Read output exceeds the observation limit at line {index}; request a smaller page."])
            lines.append(row)
            size+=len(row)+1
        return "\n".join(lines)


def read(stage, path, page=None):
    root = (stage / MOUNT).resolve()
    if not valid(path):
        return "Choose a published SDK reference path."
    if path in ("", "docs", "docs/zh"):
        return {"": "docs/api/\ninclude/\nexamples/\nimpl/", "docs": "api/", "docs/zh": "api/"}[path]
    if not any(path == tree or path.startswith(tree + "/") for tree in TREES):
        return "Choose docs/api/, include/, examples/ or impl/."
    file = (root / path).resolve()
    if not file.is_relative_to(root):
        return "Choose a published SDK reference path."
    if file.is_dir():
        return "\n".join(sorted(p.name for p in file.iterdir() if not p.name.startswith("."))[:170])
    if path.startswith("docs/api/") and path.lower().endswith(".md") and not file.is_file():
        matches = [name for name in entries(root) if name.startswith("docs/api/")
                   and Path(name).name.casefold() == file.name.casefold()]
        if len(matches) != 1:
            return "\n".join("/opt/asc-devkit/" + n for n in matches[:40]) or "No matching SDK page."
        file = root / matches[0]
    if file.is_file() and file.suffix.lower() in SUFFIXES:
        return read_text_page(file,page)
    return "No matching SDK reference."


def run_rg(command, *, cwd=None):
    def invoke(args):
        return subprocess.run(args, cwd=cwd, capture_output=True, text=True, errors="replace", timeout=12)

    result = invoke(command)
    if result.returncode == 2 and "regex parse error" in result.stderr:
        # Older GELU traces supplied unescaped literals such as "Mul(".
        return invoke([command[0], "--fixed-strings", *command[1:]])
    return result


@dataclass(frozen=True)
class GrepOptions:
    mode: str = "legacy"
    limit: int = 40
    context: int = 0
    ignore_case: bool = True
    line_numbers: bool = True

    @classmethod
    def from_tool(cls, args):
        mode = args.get("output_mode", "legacy")
        if mode not in ("legacy", "content", "files_with_matches"):
            raise ValueError("Choose content or files_with_matches.")
        limit, context = args.get("head_limit", 40), args.get("-C", 0)
        if type(limit) is not int or not 1 <= limit <= 160 or type(context) is not int or not 0 <= context <= 12:
            raise ValueError("Use head_limit 1–160 and context -C 0–12.")
        case, numbers = args.get("-i", mode == "legacy"), args.get("-n", True)
        if not isinstance(case, bool) or not isinstance(numbers, bool):
            raise ValueError("Use booleans for -i and -n.")
        return cls(mode, limit, context, case, numbers)

    def flags(self, legacy_matches):
        flags = ["--ignore-case"] if self.ignore_case else []
        if self.mode == "files_with_matches":
            return flags + ["--files-with-matches"]
        flags += ["--with-filename", "--max-columns", "300", "--max-columns-preview",
                  "--max-count", str(legacy_matches if self.mode == "legacy" else self.limit)]
        if self.line_numbers:
            flags.append("--line-number")
        if self.context:
            flags += ["--context", str(self.context), "--no-context-separator"]
        return flags


def search(stage, kind, pattern, scope="", grep=None):
    if not isinstance(pattern, str) or not 0 < len(pattern) <= 256 or not isinstance(scope, str):
        return "Supply a search pattern of 1 to 256 characters."
    rooted = False
    if kind == "Glob" and not scope:
        relative = logical_path(pattern)
        if relative is not None:
            pattern = relative
            rooted = True
    prefix = logical_path(scope)
    if prefix is None:
        prefix = scope.removeprefix("./")
    if not valid(prefix) or (kind == "Glob" and (not valid(pattern) or not pattern.strip("/"))):
        return "Choose a published SDK reference path."
    root = (stage / MOUNT).resolve()
    prefix = prefix.rstrip("/")
    paths = [n for n in entries(root) if not prefix or n == prefix or n.startswith(prefix + "/")]
    if kind == "Grep":
        grep = grep or GrepOptions()
        results = []
        for offset in range(0, len(paths), 128):
            command = ["rg", "--no-config", "--sort", "path", *grep.flags(legacy_matches=1),
                       "--", pattern, *paths[offset:offset + 128]]
            try:
                result = run_rg(command, cwd=root)
            except (OSError, subprocess.TimeoutExpired):
                return "Search unavailable. Use Read on the parent directory."
            if result.returncode not in (0, 1):
                return "Search failed. Check the expression and its directory."
            results.extend("/opt/asc-devkit/" + line[:650] for line in result.stdout.splitlines())
            if len(results) >= grep.limit:
                break
        return "\n".join(results[:grep.limit]) or "No matching SDK reference."
    results = []
    for n in paths:
        local = n.removeprefix(prefix + "/") if prefix else n
        if kind == "Glob" and matches_glob(local, pattern, rooted):
            results.append("/opt/asc-devkit/" + n)
        if len(results) >= 40:
            break
    return "\n".join(results) or "No matching SDK reference."


def matches_glob(path, pattern, rooted):
    """Match a published path, including recursive ** components on Python 3.11."""
    if "/" not in pattern and not rooted:
        return fnmatchcase(path.rsplit("/", 1)[-1], pattern)
    parts, fields = path.split("/"), pattern.split("/")
    @lru_cache(maxsize=None)
    def match(i, j):
        if j == len(fields):
            return i == len(parts)
        if fields[j] == "**":
            return match(i, j + 1) or (i < len(parts) and match(i + 1, j))
        return i < len(parts) and fnmatchcase(parts[i], fields[j]) and match(i + 1, j + 1)
    return match(0, 0)
