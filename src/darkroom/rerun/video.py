"""A camera's frames as AV1 (or H.264), for a Rerun `VideoStream`: encoded once, kept beside the
frames.

AV1 is what Rerun decodes as it plays on its own, in the viewer; H.264 it hands to FFmpeg (5.1
or newer, on the PATH), in a process of its own (`kind="h264"`). A frame a sample, a keyframe
every second to seek to, no B-frames. The GPU's encoder (NVENC)
is used where it opens, about three times SVT-AV1's speed; SVT-AV1 otherwise. The frames
(JPEGs, PNGs: anything FFmpeg reads) are decoded a few at once ahead of the encoder, each made
ready for it where it is decoded (`yuv420p`, its range made video's), so the encoder's thread
only encodes: made ready on it, a 12 MP frame took 59.5 ms, 17 frames a second at most.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import cast

import numpy as np

#: SVT-AV1's quickest preset without artefacts, and its quality (lower is better, 0 to 63).
CODEC, PRESET, QUALITY = "libsvtav1", 8, 30
#: NVENC: no B-frames (Rerun wants a frame a sample, in order), its constant-quality scale, and
#: a picture in 32 tiles (8 across, 4 down): Rerun's viewer decodes a frame at a time, a tile a
#: thread, and NVENC's own 2 tiles left a 12 MP camera at 28 frames a second, short of its 30
#: (it buffered); 32 decode at 110, the file no bigger.
GPU_CODEC = "av1_nvenc"
GPU_OPTIONS = {"preset": "p4", "rc": "vbr", "cq": "28", "tile-columns": "8", "tile-rows": "4"}
#: The same tiles from SVT-AV1 (its counts are powers of two: 2^3 across, 2^2 down).
SVT_TILES = "tile-columns=3:tile-rows=2"
#: Frames decoded this many at once, at most this many ahead of the encoder (8 decoded a 12 MP
#: JPEG straight to the encoder's form at 119 frames a second).
DECODERS, AHEAD = 8, 48
#: Told how far an encoding has got: (step, share done, 0 to 1).
Progress = Callable[[str, float | None], object]
#: Seconds between tellings of how far an encoding has got.
TELL_EVERY = 0.5
#: The file an encoding is kept in, beside the frames (`KEPT_AS` for another kind).
KEPT = "video.av1.npz"
KEPT_AS = {"av1": KEPT, "h264": "video.h264.npz"}
#: H.264: the GPU's encoder, else x264; their quality (lower is better).
H264_GPU, H264_CPU = "h264_nvenc", "libx264"
H264_GPU_OPTIONS = {"preset": "p4", "rc": "vbr", "cq": "23"}
H264_CPU_OPTIONS = {"preset": "veryfast", "crf": "21"}


def codec(kind: str = "av1") -> str:
    """The encoder to use for `kind` ("av1", "h264"): the GPU's if it opens, else the CPU's."""
    import av

    gpu, cpu = (GPU_CODEC, CODEC) if kind == "av1" else (H264_GPU, H264_CPU)
    try:
        context = av.CodecContext.create(gpu, "w")
        context.width, context.height, context.pix_fmt = 256, 256, "yuv420p"
        context.time_base = Fraction(1, 15)
        context.open()
        return gpu
    except Exception:
        return cpu


def encode(
    frames: Sequence[Path],
    rate: float,
    using: str | None = None,
    on_done: Callable[[float], object] | None = None,
) -> tuple[list[bytes], list[bool]]:
    """`frames` as AV1 at `rate` frames a second: a sample each, and whether each is a
    keyframe. With `using` (default: `codec()`); falls back to SVT-AV1 when NVENC refuses.
    `on_done` is told the share encoded (0 to 1) every `TELL_EVERY` seconds."""
    import av

    using = using or codec()
    if using in (GPU_CODEC, H264_GPU):
        try:
            return _encode(frames, rate, using, on_done)
        except av.error.FFmpegError:  # frames it will not take (too small, say): on the CPU
            return _encode(frames, rate, CODEC if using == GPU_CODEC else H264_CPU, on_done)
    return _encode(frames, rate, using, on_done)


def ready(path: Path):
    """Frame file `path` decoded and made ready for the encoder: `yuv420p`, its range made
    video's (a JPEG's YUV is full range: taken as video's as it is, its contrast comes out
    stretched)."""
    import av

    with av.open(str(path)) as image:
        frame = next(image.decode(video=0))
    return frame.reformat(format="yuv420p", src_color_range="JPEG", dst_color_range="MPEG")


def _encode(
    frames: Sequence[Path],
    rate: float,
    using: str,
    on_done: Callable[[float], object] | None = None,
) -> tuple[list[bytes], list[bool]]:
    import av

    # SVT-AV1 says what it is configured with on every encoder it opens: errors only.
    os.environ.setdefault("SVT_LOG", "1")
    # H.264 as Annex B (start codes in each sample), as Rerun wants it.
    container = av.open(os.devnull, "w", format="h264" if "264" in using else "ivf")
    stream = cast(
        "av.video.stream.VideoStream",
        container.add_stream(using, rate=Fraction(rate).limit_denominator(1000)),
    )
    packets: list[tuple[int, bytes, bool]] = []

    def kept(encoded) -> None:
        packets.extend((p.pts or 0, bytes(p), p.is_keyframe) for p in encoded)

    pool = ThreadPoolExecutor(DECODERS)
    told = time.monotonic()
    try:
        ahead: deque = deque(pool.submit(ready, p) for p in frames[:AHEAD])
        for index in range(len(frames)):
            frame = ahead.popleft().result()
            if index + AHEAD < len(frames):
                ahead.append(pool.submit(ready, frames[index + AHEAD]))
            if on_done and time.monotonic() - told >= TELL_EVERY:
                told = time.monotonic()
                on_done(index / len(frames))
            if index == 0:
                cc = stream.codec_context
                cc.width, cc.height, cc.pix_fmt = frame.width, frame.height, "yuv420p"
                cc.gop_size = max(round(rate), 1)
                if using == GPU_CODEC:
                    cc.max_b_frames = 0
                    cc.options = dict(GPU_OPTIONS)
                elif using == H264_GPU:
                    stream.codec_context.max_b_frames = 0
                    stream.codec_context.options = dict(H264_GPU_OPTIONS)
                elif using == H264_CPU:
                    stream.codec_context.max_b_frames = 0
                    stream.codec_context.options = {**H264_CPU_OPTIONS, "bf": "0"}
                else:
                    stream.codec_context.options = {
                        "preset": str(PRESET),
                        "crf": str(QUALITY),
                        "svtav1-params": SVT_TILES,
                    }
            # A decoded JPEG says it is a keyframe, which the encoder would keep every frame as.
            frame.pict_type = av.video.frame.PictureType.NONE
            frame.pts = index
            kept(stream.encode(frame))
        kept(stream.encode(None))
    finally:
        pool.shutdown(cancel_futures=True)
    container.close()
    packets.sort(key=lambda packet: packet[0])
    return [sample for _, sample, _ in packets], [key for _, _, key in packets]


def _stamp(frames: Sequence[Path], rate: float, using: str) -> str:
    """What an encoding was made from and how: the frames' names, sizes and times, the codec."""
    h = hashlib.sha256()
    for p in frames:
        s = p.stat()
        h.update(f"{p.name}:{s.st_size}:{s.st_mtime_ns};".encode())
    return json.dumps(
        [
            using,
            PRESET,
            QUALITY,
            GPU_OPTIONS,
            SVT_TILES,
            H264_GPU_OPTIONS,
            rate,
            len(frames),
            h.hexdigest(),
        ]
    )


def video(
    frames: Sequence[Path],
    rate: float,
    keep: Path | None = None,
    kind: str = "av1",
    keep_in: Path | None = None,
    on_done: Callable[[float], object] | None = None,
) -> tuple[list[bytes], list[bool]]:
    """`encode` as `kind` ("av1", "h264"), kept and used again while the frames and the codec
    are as they were: in `keep`; else in folder `keep_in`, named by what it was made from (the
    same frames in two places, hard links say, found there and encoded once); else as
    `KEPT_AS[kind]` beside the first frame. Where it cannot be kept, it is made each time.
    `on_done` is told the share encoded as it goes."""
    frames = list(frames)
    if not frames:
        return [], []
    using = codec(kind)
    stamp = _stamp(frames, rate, using)
    if keep is not None:
        kept = keep
    elif keep_in is not None:
        made_from = hashlib.sha256(stamp.encode()).hexdigest()[:16]
        kept = keep_in / f"{made_from}.{KEPT_AS[kind]}"
        with contextlib.suppress(OSError):
            keep_in.mkdir(parents=True, exist_ok=True)
    else:
        kept = frames[0].parent / KEPT_AS[kind]
    if kept.is_file():
        try:
            with np.load(kept) as found:
                if str(found["how"]) == stamp:
                    ends = np.cumsum(found["sizes"])
                    data = found["data"].tobytes()
                    samples = [data[a:b] for a, b in zip(ends - found["sizes"], ends, strict=True)]
                    return samples, found["keys"].tolist()
        except (OSError, ValueError, KeyError):
            pass
    samples, keys = encode(frames, rate, using, on_done)
    with contextlib.suppress(OSError):  # a read-only folder: made again next time
        np.savez(
            kept,
            data=np.frombuffer(b"".join(samples), np.uint8),
            sizes=[len(s) for s in samples],
            keys=keys,
            how=stamp,
        )
    return samples, keys
