"""Compatibility entry point for :mod:`aidc.grid.time_varying`."""
from aidc.grid import time_varying as _implementation
from aidc.grid.time_varying import *  # noqa: F401,F403 - historical imports


def __getattr__(name):
    return getattr(_implementation, name)


if __name__ == "__main__":
    _implementation.main()
