"""Optional portrait video writer shared by the engineering demonstrations."""

import subprocess


def write_video(out, render, duration, fps=24):
    """Render 1080 x 1920 RGB frames without an intermediate image sequence."""
    out.parent.mkdir(parents=True, exist_ok=True)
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
        str(fps),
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
        str(out),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for i in range(duration * fps):
            proc.stdin.write(render(i / fps).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise SystemExit("FFmpeg could not write the demonstration")
    print(out)
