#!/usr/bin/env python3
"""
TODO: ONE OF YOU GOONS WRITE SOME SHIT
"""
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"


def plot_vs_size(csv_path, out_path):
    """
    x = message size (log2 axis) 
    y = completion time
    """
    raise NotImplementedError


def plot_vs_ranks(csv_path, out_path):
    """
    x = number of ranks
    y = completion time
    """
    raise NotImplementedError


def main():
    raise NotImplementedError


if __name__ == "__main__":
    main()