"""Train one or both PickMimic hands on the recorded desk clips.

  svm pick-train --hand both --iterations 2000
"""

from __future__ import annotations

import tyro

from supervisualmimic.pick.train import TrainPickCfg, train


def main(argv: list[str] | None = None) -> None:
  cfg = tyro.cli(TrainPickCfg, args=argv)
  train(cfg)
