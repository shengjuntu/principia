"""Episode 5. Draw conservative streamlines on the computed speed field."""

from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from principia.visualization.streams import channel_data
from tools.portrait import write_video

INK = "#0c2334"
MINT = "#80ead0"
WHITE = "#f5fafc"
DIM = "#b0cbd6"
WARM = "#ffbd78"
PAL = np.array(
    [
        [16, 40, 63],
        [16, 94, 136],
        [10, 159, 157],
        [120, 211, 172],
        [255, 221, 132],
        [250, 145, 75],
    ],
    float,
)


def raster(speed):
    z = np.clip(speed * (5 / 6), 0, 4.999999)
    lo = z.astype(int)
    return Image.fromarray(
        (PAL[lo] + (PAL[lo + 1] - PAL[lo]) * (z - lo)[..., None]).astype(np.uint8)
    )


def renderer(root, font, index):
    data = channel_data(root)

    @lru_cache(maxsize=32)
    def face(size):
        return ImageFont.truetype(str(font), size, index=index)

    @lru_cache(maxsize=12)
    def background(length, n, title, sub, conclusion, why, show):
        im = Image.new("RGB", (1080, 1920), INK)
        pen = ImageDraw.Draw(im)

        def txt(x, y, v, k, col=WHITE, anchor="lm"):
            if pen.textlength(v, font=face(k)) > 950:
                raise ValueError("caption exceeds safe width: " + v)
            pen.text((x, y), v, col, font=face(k), anchor=anchor)

        txt(70, 92, "PRINCIPIA    /    05", 36, MINT)
        txt(1002, 92, "低速流动实验", 35, DIM, "rm")
        pen.line((68, 150, 1004, 150), "#385261", 3)
        txt(63, 233, title, 73)
        txt(63, 327, sub, 73, MINT)
        a, b = (data[f"{length}-{n}-{s}"] for s in ("parallel", "joined"))
        nx = a["model"]["nx"]
        width = a["model"]["width_mm"]
        delta = 100 * (1 - b["power_nw"] / a["power_nw"])
        txt(66, 433, f"长 {width:.2f} mm    /    流体占比 1/3    /    1 μL/s", 37, DIM)
        paths = []
        for i, d in enumerate([a, b]):
            y = 565 + 445 * i
            w = round(338 * width)
            x = (1080 - w) // 2
            txt(70, y - 55, ["A    平行直通", "B    中间汇合"][i], 43)
            txt(
                992,
                y - 55,
                (f"{d['power_nw']:.2f} nW" if show else "？"),
                47,
                [WHITE, MINT][i],
                "rm",
            )
            speed = np.array(d["speed"]).reshape(n, nx)[::-1]
            im.paste(raster(speed).resize((w, 338), Image.Resampling.BILINEAR), (x, y))
            pen.rectangle((x, y, x + w, y + 338), outline="#587386", width=2)
            for j in [1, 4]:
                for xx, col in [(x - 10, MINT), (x + w + 2, WARM)]:
                    pen.rectangle(
                        (xx, y + j * 338 / 6, xx + 8, y + (j + 1) * 338 / 6), fill=col
                    )
            for j, curve in enumerate(d["lines"]):
                yy, ts = np.array(curve).T
                points = np.column_stack(
                    [np.linspace(x, x + w, len(yy)), y + 338 * (1 - yy)]
                )
                paths.append((ts, points, j))
                pen.line(list(map(tuple, points)), fill="#c8edf3", width=1)
        txt(68, 1406, "0", 30, DIM)
        im.paste(raster(np.linspace(0, 6, 325)[None, :]).resize((325, 13)), (105, 1400))
        txt(448, 1406, "6 mm/s", 30, DIM)
        txt(996, 1406, f"网格   {nx} × {n}", 31, DIM, "rm")
        pen.rounded_rectangle((58, 1480, 1012, 1706), radius=28, fill="#19394a")
        sentence = conclusion or (
            "汇合后泵功" + ("降低" if delta > 0 else "增加") + f" {abs(delta):.1f}%"
        )
        txt(535, 1548, sentence, 56, MINT if delta >= 0 else WARM, "mm")
        txt(535, 1643, why, 39, WHITE, "mm")
        txt(
            535, 1772, "二维稳态仿真   /   流线示踪慢放   /   不计泵效率", 30, DIM, "mm"
        )
        txt(535, 1830, "github.com/shengjuntu/principia", 31, DIM, "mm")
        return im, paths

    def frame(t):
        for end, key, n, title, sub, caption, why in [
            (
                3,
                "long",
                48,
                "直着走，还是绕个弯？",
                "哪条路更省泵功？",
                "先猜 A 还是 B",
                "两边的总流量和流道面积预算相同",
            ),
            (
                7,
                "long",
                48,
                "泵送同样多的液体，",
                "汇合方案更省力。",
                "",
                "中段加宽，抵消了绕行的代价",
            ),
            (
                12,
                "long",
                24,
                "换成粗网格，",
                "汇合仍然更省。",
                "",
                "接下来保持每个网格的尺寸不变",
            ),
            (
                16,
                "short",
                24,
                "把长度缩短，",
                "结果反过来了。",
                "",
                "这次平行方案的泵功更低",
            ),
            (
                20,
                "short",
                48,
                "加密网格再优化，",
                "排名又变了。",
                "",
                "短通道的结论对网格很敏感",
            ),
            (
                24,
                "long",
                48,
                "再看长通道，",
                "三次结果方向一致。",
                "泵功降低约 32% 到 40%",
                "三档网格都支持这个趋势",
            ),
        ]:
            if t < end:
                break
        im, paths = background(key, n, title, sub, caption, why, t >= 3)
        im = im.copy()
        pen = ImageDraw.Draw(im)
        for ts, points, i in paths:
            for sec in np.arange((t * 0.24 + 0.061 * i) % 0.235, ts[-1], 0.235):
                x, y = (np.interp(sec, ts, v) for v in points.T)
                pen.ellipse(
                    (x - 6, y - 6, x + 6, y + 6), fill=WHITE, outline="#15465b", width=2
                )
        return im

    return frame


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=Path("out/channels"),
        help="output from principia channels --mesh",
    )
    p.add_argument("--font", type=Path, required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("out/principia-channels.mp4"))
    args = p.parse_args()
    write_video(args.out, renderer(args.root, args.font, args.index), 24)


if __name__ == "__main__":
    main()
