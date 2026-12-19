"""Command-line entry point for Deferred Cube Lab."""

from __future__ import annotations

import sys


def main() -> int:
    """Launch the deferred cube experiment."""
    try:
        from .app import DeferredCubeDemo

        DeferredCubeDemo().run()
    except KeyboardInterrupt:
        print("\n[Deferred] Interrupted; shutting down.")
        return 130
    except Exception as error:
        print(f"[Deferred] Could not start: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
