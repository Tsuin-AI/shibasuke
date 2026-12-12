"""Local-dev launcher for the twin backend (LOCAL DEV ONLY).

Boots ``main.app`` on the loopback interface with optional conveniences for
running the backend alongside a local frontend.

The process cwd MUST be the ``tsuin_server2`` directory: ``main`` calls
``load_env(".env")`` and relies on ``sys.path`` containing the cwd.

Environment flags:
    TWIN_LOCAL_NO_BOTS=1:       Launch no Discord bots (UI-only). Default
        behaviour starts bots normally when tokens are configured.
    TWIN_LOCAL_NOAUTH=1:        Drop TWIN_SHARED_SECRET so the X-Twin-Secret
        header is no longer required. This DISABLES request authentication;
        never use it on a backend reachable off the loopback interface.
    TWIN_LOCAL_NO_SCHEDULERS=1: Remove the training and cron scheduler
        startup hooks. Default keeps both.
    TWIN_HOST: Bind address (default 127.0.0.1).
    TWIN_PORT: Bind port (default 8000).

Usage:
    cd tsuin_server2 && python serve_local.py
"""
import os
import sys

sys.path.insert(0, os.getcwd())

# Order is load-bearing: main does `from twin.discord_bots import
# discover_tokens` at import time and binds whatever the attribute points to
# then, so the patch must land BEFORE `import main`.
if os.environ.get("TWIN_LOCAL_NO_BOTS") == "1":
    import twin.discord_bots as _bots

    _bots.discover_tokens = lambda: {}
    print("serve_local: TWIN_LOCAL_NO_BOTS=1 -> no Discord bots will launch",
          file=sys.stderr)

import main  # noqa: E402  (loads the model and the .env file)

# Popped AFTER `import main`: load_env may (re)populate the variable, and
# capture.config.get_shared_secret() reads the environment live per request.
if os.environ.get("TWIN_LOCAL_NOAUTH") == "1":
    os.environ.pop("TWIN_SHARED_SECRET", None)
    print("serve_local: *** TWIN_LOCAL_NOAUTH=1 -> request authentication is "
          "DISABLED (X-Twin-Secret not required). Local dev only. ***",
          file=sys.stderr)

if os.environ.get("TWIN_LOCAL_NO_SCHEDULERS") == "1":
    _drop = {"_launch_training_scheduler", "_launch_cron_scheduler"}
    main.app.router.on_startup[:] = [
        fn for fn in main.app.router.on_startup
        if getattr(fn, "__name__", "") not in _drop
    ]
    print("serve_local: TWIN_LOCAL_NO_SCHEDULERS=1 -> training/cron schedulers "
          "disabled", file=sys.stderr)

import uvicorn  # noqa: E402

if __name__ == "__main__":
    uvicorn.run(
        main.app,
        host=os.environ.get("TWIN_HOST", "127.0.0.1"),
        port=int(os.environ.get("TWIN_PORT", "8000")),
    )
