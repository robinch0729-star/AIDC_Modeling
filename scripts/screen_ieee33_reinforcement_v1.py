"""Compatibility entry point for :mod:`aidc.grid.reinforcement`."""
from aidc.grid import reinforcement as _implementation
from aidc.grid.reinforcement import *  # noqa: F401,F403 - historical imports


def __getattr__(name):
    return getattr(_implementation, name)


if __name__ == "__main__":
    _implementation.main()
