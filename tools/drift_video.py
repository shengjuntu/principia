"""Render episode 4 as a silent, portrait H.264 clip from the actual FE fields.

Run from the repository root. Optional dependencies: Pillow, FFmpeg and a CJK font.
"""

import itertools
import math
import subprocess
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from principia.drift import Actuation, drift_config, inverse, responses
from principia.physics.elasticity import Model, prepare
from principia.physics.thermal import Thermal

FPS = 24
DURATION = 24
SIZE = (1080, 1920)
INK = "#102838"
MINT = "#7BE7C6"
MUTED = "#A8C2CE"
WHITE = "#F6FAF9"
AMBER = "#FFBC71"
PAL = np.array(
    [
        [33, 69, 142],
        [28, 132, 188],
        [23, 183, 173],
        [182, 219, 129],
        [254, 200, 76],
        [243, 112, 44],
        [180, 48, 44],
    ],
    dtype=float,
)


# Each keyframe controls the fraction of total power at the lower heater.
# Numerical fields come from linear superposition, including intermediate frames.
def sequence(t, best):
    keys = [
        (0, 0),
        (0.7, 0),
        (2.3, 1),
        (3, 1),
        (4, 0),
        (7, 0),
        (10, 1),
        (13, 1),
        (14, 0.5),
        (15, 0.5),
        (17.2, best),
        (24, best),
    ]
    for (a, start), (b, end) in itertools.pairwise(keys):
        if t <= b:
            r = 0.5 - 0.5 * math.cos(math.pi * (t - a) / (b - a))
            return start + (end - start) * r
    return best


def captions(t):
    for end, one, two, short in [
        (4, "力一直向下，", "板却能往上抬？", "只改加热的位置"),
        (7, "上方加热", "板的上部伸得更长", "热弯曲让右端更低"),
        (10, "把热移到下方", "总功率保持 12 W", "盯住竖向位移的零线"),
        (13, "下方伸得更长", "右端越过了原高度", "向下的 20 N 还在"),
        (17.2, "上下各分多少，", "能回到原来的高度？", "调整两片加热器的功率"),
        (20.3, "竖向位移归零", "一切都回原位了吗？", "再看看横向的变化"),
        (24.1, "高度回来了，", "水平位置却变了", "同一块板，两个测量方向"),
    ]:
        if t < end:
            return one, two, short


def make_renderer(font_file, font_index):
    cfg = drift_config()
    m = Model(**cfg["model"])
    spec = Thermal(**cfg["thermal"])
    b = responses(prepare(m), spec, Actuation(**cfg["actuation"]))
    p = spec.power_w
    best = inverse(b.tip, p, 0)["best_fraction"]
    data = b.rise.reshape(m.ny + 1, m.nx + 1, 2)
    temps = ((data[1:, :-1] + data[:-1, :-1] + data[1:, 1:] + data[:-1, 1:]) / 4)[::-1]

    @lru_cache(maxsize=24)
    def font(n):
        return ImageFont.truetype(str(font_file), n, index=font_index)

    @lru_cache(maxsize=64)
    def frame(f, one, two, short, last):
        im = Image.new("RGB", SIZE, INK)
        d = ImageDraw.Draw(im)

        def txt(x, y, text, n, color=WHITE, align="lm"):
            face = font(n)
            if d.textlength(text, font=face) > 945:
                raise ValueError(f"caption exceeds safe width: {text}")
            d.text((x, y), text, color, font=face, anchor=align)

        def line(x, y, xx, yy, color, w=3):
            d.line((x, y, xx, yy), fill=color, width=w)

        def signed(v):
            return "0.000" if abs(v) < 0.0005 else f"{v:+.3f}".replace("-", "−")

        txt(68, 107, "PRINCIPIA   /   04", 35, MINT)
        txt(1002, 107, "热弹性实验", 34, MUTED, "rm")
        line(68, 162, 1004, 162, "#355160")
        txt(63, 254, one, 79)
        txt(63, 367, two, 79, MINT)
        txt(69, 478, "左端固定 25°C     /     右端向下受力 20 N", 39, MUTED)
        wt = np.array([p * (1 - f), p * f])
        tip = b.tip @ np.r_[1, wt]
        a = np.clip((temps @ wt) / 10, 0, len(PAL) - 1.001)
        i = a.astype(int)
        pixels = (PAL[i] + (a - i)[..., None] * (PAL[i + 1] - PAL[i])).astype(np.uint8)
        x, y, w, h = 88, 558, 678, 339
        im.paste(
            Image.fromarray(pixels).resize((w, h), Image.Resampling.BILINEAR), (x, y)
        )
        line(x, y, x, y + h, WHITE, 6)
        for j in range(0, h - 10, 18):
            line(x - 20, y + j + 13, x, y + j, MUTED, 3)
        for upper, watts in zip([True, False], wt):
            top = y if upper else y + h - 56
            color = AMBER if watts > 1e-8 else MUTED
            d.rectangle((x + w + 3, top, x + w + 16, top + 56), color)
            txt(812, top + 27, f"{watts:.2f} W", 39, color)
        cx = x + w + 8
        cy = y + h // 2
        line(cx, cy - 53, cx, cy + 35, WHITE, 6)
        d.polygon([(cx - 14, cy + 31), (cx + 14, cy + 31), (cx, cy + 58)], fill=WHITE)
        txt(810, cy, "20 N", 40)
        txt(90, 954, "25°C", 30, MUTED)
        for j in range(450):
            r = j * 5.999 / 450
            rgb = PAL[int(r)] + (r - int(r)) * (PAL[int(r) + 1] - PAL[int(r)])
            line(200 + j, 947, 200 + j, 961, tuple(rgb.astype(int)), 1)
        txt(675, 954, "85°C", 30, MUTED)
        d.rounded_rectangle((62, 1022, 1004, 1458), radius=29, fill="#183849")
        txt(99, 1090, "竖向位移", 39)
        txt(
            950,
            1090,
            signed(tip[1]) + " μm",
            61,
            MINT if tip[1] >= -0.0005 else AMBER,
            "rm",
        )

        def mark(val):
            return 132 + round((val + 7) * 781 / 9)

        for v in range(-7, 3):
            xx = mark(v)
            line(xx, 1182, xx, 1224 if v else 1250, MUTED if v else WHITE, 3)
            if v in (-7, -5, -3, 0, 2):
                txt(
                    xx,
                    1284,
                    str(v).replace("-", "−"),
                    29,
                    WHITE if not v else MUTED,
                    "mm",
                )
        line(mark(-7), 1204, mark(2), 1204, "#618294", 4)
        line(mark(0), 1204, mark(tip[1]), 1204, AMBER if tip[1] < -0.0005 else MINT, 12)
        xx = mark(tip[1])
        d.ellipse((xx - 17, 1187, xx + 17, 1221), fill=WHITE)
        line(103, 1332, 954, 1332, "#395766")
        if last:
            txt(98, 1391, "向右移动", 38)
            txt(950, 1391, f"{tip[0]:.2f} μm", 55, MINT, "rm")
        else:
            txt(98, 1391, "下方功率占比", 37, MUTED)
            txt(950, 1391, f"{100 * f:.2f}%", 49, WHITE, "rm")
        txt(532, 1546, short, 45, MINT, "mm")
        txt(532, 1664, "二维仿真   /   各帧表示不同稳态工况", 32, MUTED, "mm")
        txt(532, 1735, "github.com/shengjuntu/principia", 33, MUTED, "mm")
        return im

    def render(t):
        return frame(sequence(t, best), *captions(t), t >= 20.3)

    return render


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--font",
        type=Path,
        required=True,
        help="Path to a Chinese TTF, OTF or TTC font",
    )
    parser.add_argument("--index", type=int, default=0, help="font face index in TTC")
    parser.add_argument("--out", type=Path, default=Path("out/principia-drift.mp4"))
    args = parser.parse_args()
    render = make_renderer(args.font, args.index)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1080x1920",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "3",
        "-crf",
        "18",
        "-preset",
        "veryfast",
        "-movflags",
        "+faststart",
        str(args.out),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for i in range(DURATION * FPS):
            proc.stdin.write(render(i / FPS).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise SystemExit("FFmpeg could not write the demonstration")
    print(args.out)


if __name__ == "__main__":
    main()
