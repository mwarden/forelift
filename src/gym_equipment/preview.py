"""Serve the existing static guide using only the standard library."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_PREVIEW_PORT = 8000


def preview_port(value):
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("choose a port from 1 to 65535")
    return port


def serve_dist(port):
    directory = Path("dist").resolve()
    if not (directory / "index.html").is_file():
        raise ValueError("No dist/index.html. Run build_app first.")

    handler = partial(SimpleHTTPRequestHandler, directory=str(directory))
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        print(f"Preview at http://localhost:{server.server_port}/ (Ctrl+C to stop)", flush=True)
        server.serve_forever()


def serve_app(prog=None):
    parser = argparse.ArgumentParser(
        prog=prog, description="Forelift · Preview the existing dist/ site."
    )
    parser.add_argument(
        "--port",
        type=preview_port,
        default=DEFAULT_PREVIEW_PORT,
        help="Local preview port (default %(default)s)",
    )
    args = parser.parse_args()

    try:
        serve_dist(args.port)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Stopped.\n")


if __name__ == "__main__":
    serve_app(prog="serve")
