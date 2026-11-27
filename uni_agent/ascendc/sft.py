"""Stream downloaded KernelGen SFT/agent files into JSONL; never relabel them as online RL."""
import argparse
import hashlib
import json
from pathlib import Path

from .dataset import sft_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--format", required=True, choices=["alpaca", "agent"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    temporary = args.output.with_name(args.output.name + ".partial")
    total, sources = 0, []
    with temporary.open("x") as stream:
        for path in args.inputs:
            count = 0
            for row in sft_records(path, args.format):
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
            sha = hashlib.sha256()
            with path.open("rb") as original:
                for block in iter(lambda: original.read(1024*1024), b""):
                    sha.update(block)
            sources.append({"path": str(path), "sha256": sha.hexdigest(), "rows": count})
            total += count
    if not total:
        raise ValueError("Empty SFT export")
    temporary.rename(args.output)
    manifest = {"format": args.format, "online_rl": False, "rows": total, "sources": sources}
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"rows": total, "format": args.format, "online_rl": False}))


if __name__ == "__main__":
    main()
