"""Compatibility entry point; implementation lives in :mod:`aidc.grid.native`."""
from aidc.grid import native as _implementation
from aidc.grid.native import *  # noqa: F401,F403 - preserve historical imports


def __getattr__(name):
    return getattr(_implementation, name)


if __name__ == "__main__":
    _implementation.main()
