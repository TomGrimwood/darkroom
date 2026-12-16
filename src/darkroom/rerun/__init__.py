"""A capture folder as one Rerun recording, laid out to be looked at (`darkroom[rerun]`).

    import darkroom.rerun
    darkroom.rerun.write("<capture>", "<capture>/capture.rrd")

`capture` reads the folder (`darkroom.format`) and hands it to `record`, which knows nothing of
where its data came from and lays the recording out (`layout`): cameras as AV1 video (`video`),
lidars as a map building up or each scan live, every sensor where it is (`where`, `onto`).
"""

from .capture import add_imu_noise, write

__all__ = ["add_imu_noise", "write"]
