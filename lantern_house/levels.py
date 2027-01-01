"""The three levels: two in the starter shop, then the last in the full restaurant."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Level:
    name: str
    kana: str
    shop: str           # "small" or "full"
    guests: int         # how many come through the door
    goal: int           # coins needed to pass
    every: float        # seconds between arrivals
    patience: float     # seconds a guest waits for food before leaving


LEVELS = (
    Level("Quiet Evening", "静かな夜", "small", guests=8, goal=60, every=10.0, patience=60.0),
    Level("Busy Evening", "忙しい夜", "small", guests=10, goal=80, every=6.0, patience=40.0),
    Level("Festival Night", "祭りの夜", "full", guests=24, goal=200, every=4.0, patience=35.0),
)
