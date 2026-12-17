"""Load Maia-2 only when someone actually asks for the playable ghost."""
__all__ = ["Ghost"]


def __getattr__(name):
    if name == "Ghost":
        from .player import Ghost
        return Ghost
    raise AttributeError(name)
