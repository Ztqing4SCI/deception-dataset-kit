"""Central dataset registry mapping dataset names to download/convert/split handlers."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass

from datasets import bagoflies, mu3d, reallife
from datasets.boxoflies import (
    convert as boxoflies_convert,
    download as boxoflies_download,
    split as boxoflies_split,
)
from datasets.dolos import (
    convert as dolos_convert,
    download as dolos_download,
    split as dolos_split,
)


ArgBuilder = Callable[[argparse.ArgumentParser], None]
CommandRunner = Callable[[argparse.Namespace], int]


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    display_name: str
    add_convert_args: ArgBuilder
    run_convert: CommandRunner
    add_split_args: ArgBuilder
    run_split: CommandRunner
    add_download_args: ArgBuilder | None = None
    run_download: CommandRunner | None = None


DATASETS: dict[str, DatasetSpec] = {
    "reallife": DatasetSpec(
        name="reallife",
        display_name="Real-life Trial",
        add_convert_args=reallife.add_convert_args,
        run_convert=reallife.run_convert,
        add_split_args=reallife.add_split_args,
        run_split=reallife.run_split,
    ),
    "dolos": DatasetSpec(
        name="dolos",
        display_name="DOLOS",
        add_download_args=dolos_download.add_download_args,
        run_download=dolos_download.run_download,
        add_convert_args=dolos_convert.add_convert_args,
        run_convert=dolos_convert.run_convert,
        add_split_args=dolos_split.add_split_args,
        run_split=dolos_split.run_split,
    ),
    "mu3d": DatasetSpec(
        name="mu3d",
        display_name="MU3D",
        add_convert_args=mu3d.add_convert_args,
        run_convert=mu3d.run_convert,
        add_split_args=mu3d.add_split_args,
        run_split=mu3d.run_split,
    ),
    "boxoflies": DatasetSpec(
        name="boxoflies",
        display_name="Box of Lies",
        add_download_args=boxoflies_download.add_download_args,
        run_download=boxoflies_download.run_download,
        add_convert_args=boxoflies_convert.add_convert_args,
        run_convert=boxoflies_convert.run_convert,
        add_split_args=boxoflies_split.add_split_args,
        run_split=boxoflies_split.run_split,
    ),
    "bagoflies": DatasetSpec(
        name="bagoflies",
        display_name="Bag-of-Lies",
        add_convert_args=bagoflies.add_convert_args,
        run_convert=bagoflies.run_convert,
        add_split_args=bagoflies.add_split_args,
        run_split=bagoflies.run_split,
    ),
}
