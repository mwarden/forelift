"""Console commands. The builder never imports the OpenAI client."""

import argparse
import logging
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pydantic import ValidationError

from .imaging import EXTENSIONS
from .settings import Settings, atomic_text, configured_keys, ensure_private, resolve_key


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def execute(parser, action):
    def fail(message):
        for key in configured_keys():
            message = message.replace(key, "[redacted]")
        parser.exit(2, f"{parser.prog}: error: {message}\n")

    try:
        action()
    except ValidationError as error:
        issues = []
        for issue in error.errors(include_input=False, include_url=False, include_context=False)[
            :8
        ]:
            where = ".".join(map(str, issue["loc"])) or "document"
            issues.append(f"{where}: {issue['type']}")
        fail("Invalid settings, inventory or corrections.\n" + "\n".join(issues))
    except OSError as error:
        fail(f"File or server error: {error.strerror or type(error).__name__}")
    except (ValueError, RuntimeError) as error:
        fail(str(error))
    except KeyboardInterrupt:
        parser.exit(130, "Stopped.\n")


def identify_equipment():
    parser = argparse.ArgumentParser(
        description="Forelift · Identify gym equipment and write equipment.json."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate settings and list files without API calls"
    )
    parser.add_argument("--limit", type=positive, metavar="N", help="Use only the first N photos")
    parser.add_argument(
        "--concurrency", type=positive, metavar="N", help="Override CONCURRENCY (1–32)"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Save the existing inventory and compare a new run on the same photos",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--force", action="store_true", help="Bypass every cache")
    mode.add_argument(
        "--audit-only", action="store_true", help="Refresh audits and reuse other valid checkpoints"
    )
    args = parser.parse_args()

    def run():
        cfg = Settings.load()
        concurrency = args.concurrency or cfg.concurrency
        if concurrency > 32:
            raise ValueError("Concurrency must be between 1 and 32.")
        if not cfg.photos_dir.is_dir():
            raise ValueError("PHOTOS_DIR must be an existing directory.")
        paths = sorted(
            (
                p
                for p in cfg.photos_dir.iterdir()
                if not p.is_symlink()
                and p.is_file()
                and p.suffix.lower() in EXTENSIONS
                and not p.name.startswith(".")
            ),
            key=lambda p: (p.name.casefold(), p.name),
        )[: args.limit]
        secrets = configured_keys()
        ensure_private(cfg.model_dump_json() + "\n".join(str(p) for p in paths), secrets)
        print(f"{len(paths)} photos · {cfg.openai_model} · {cfg.units} · concurrency {concurrency}")
        if args.dry_run:
            for path in paths:
                print(path.name)
            print("Dry run complete. No API requests.")
            return
        if not paths:
            raise ValueError("No supported photos found in PHOTOS_DIR.")
        for logger in ("openai", "httpx", "httpx2", "httpcore", "httpcore2"):
            logging.getLogger(logger).setLevel(logging.CRITICAL)
        from . import benchmark, identify

        key = resolve_key()
        ensure_private(cfg.model_dump_json() + "\n".join(str(p) for p in paths), [key])
        baseline = benchmark.snapshot(paths, [key, *secrets]) if args.benchmark else None
        result = identify.run(
            paths,
            model=cfg.openai_model,
            units=cfg.units,
            concurrency=concurrency,
            api_key=key,
            force=args.force,
            audit_only=args.audit_only,
        )
        output = result.model_dump_json(indent=2) + "\n"
        ensure_private(output, [key, *secrets])
        atomic_text(Path("equipment.json"), output)
        flagged = sum(item.verify_in_person for item in result.items)
        print(
            f"equipment.json · {len(result.photos)} photos · {len(result.items)} items · {flagged} to verify"
        )
        if baseline:
            print(benchmark.comparison(baseline, result))

    execute(parser, run)


def build_app():
    parser = argparse.ArgumentParser(
        description="Forelift · Build dist/ and equipment-summary.md offline."
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Build the included synthetic demo instead of local inventory",
    )
    parser.add_argument("--serve", action="store_true", help="Preview the built site on localhost")
    parser.add_argument(
        "--port", type=positive, default=8000, help="Local preview port (default 8000)"
    )
    args = parser.parse_args()

    def run():
        from .builder import build

        if args.port > 65535:
            raise ValueError("Choose a port from 1 to 65535.")
        build(Settings() if args.sample else Settings.load(), sample=args.sample)
        if args.serve:
            handler = partial(SimpleHTTPRequestHandler, directory=str(Path("dist").resolve()))
            with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
                print(f"Preview at http://127.0.0.1:{args.port}/ (Ctrl+C to stop)", flush=True)
                server.serve_forever()

    execute(parser, run)
