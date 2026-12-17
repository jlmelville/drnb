import os


def plugin_environment() -> dict[str, str]:
    """Give embedder and neighbor runners their own uv environment and backend."""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["DRNB_LOG_PLAIN"] = "1"
    # An absolute uv project override would sync plugins into the host environment.
    env.pop("VIRTUAL_ENV", None)
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    env.pop("MPLBACKEND", None)
    return env
