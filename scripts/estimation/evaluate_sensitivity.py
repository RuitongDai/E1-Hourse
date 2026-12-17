"""Sweep the fixed policy mass independently of the simulated physical load."""

from .evaluate_closed_loop import main

if __name__ == "__main__":
    main(sensitivity=True)
