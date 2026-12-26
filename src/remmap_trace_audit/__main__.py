"""Allow running via python -m remmap_trace_audit."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
