"""README animation, left half: the hybrid network (classical net -> qubits on the Bloch sphere -> classical net -> loss
landscape), rendered from plots/hqpinn_network.html into a GIF that GitHub plays inside <img> (it runs no JavaScript).

    .venv/bin/python plots/anim_network.py      ->  plots/hqpinn_network.gif

Needs google-chrome (headless) and ffmpeg. The HTML is the source: open it in a browser for the interactive version.
"""
import base64
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE, OUT = HERE / "hqpinn_network.html", HERE / "hqpinn_network.gif"
W, H, FPS = 880, 495, 20                      # 16:9, about twice the width it is shown at in the README
CROP = "crop=880:426:0:30"                    # drop the empty bands above and below the drawing

RENDER = """<!DOCTYPE html><html><head><meta charset="utf-8">{fonts}</head><body><pre id="out"></pre>
<script>{core}</script><script>
const anim = createHQNN({{makeCanvas: (w, h) => {{ const c = document.createElement('canvas'); c.width = w; c.height = h; return c; }}}});
const cv = document.createElement('canvas'); cv.width = {W}; cv.height = {H};
const ctx = cv.getContext('2d'), n = Math.round(anim.T * {FPS}), out = [];
const fonts = ['500 31px Inter', '600 27px Inter', '21px "STIX Two Text"', 'italic 21px "STIX Two Text"'];
Promise.race([Promise.all(fonts.map(f => document.fonts.load(f))), new Promise(r => setTimeout(r, 3000))]).then(() => {{
  for (let i = 0; i < n; i++) {{
    ctx.setTransform({W} / anim.W, 0, 0, {H} / anim.H, 0, 0);
    anim.draw(ctx, i * anim.T / n);
    out.push(cv.toDataURL('image/png'));
  }}
  document.getElementById('out').textContent = out.join('\\n');
}});
</script></body></html>"""


def main():
    html = SOURCE.read_text(encoding="utf-8")
    core = re.search(r"<script>(.*?function createHQNN.*?)</script>", html, re.S).group(1)
    fonts = "".join(re.findall(r'<link href="https://fonts[^>]*>', html))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        page = tmp / "render.html"
        page.write_text(RENDER.format(fonts=fonts, core=core, W=W, H=H, FPS=FPS), encoding="utf-8")
        dom = subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--virtual-time-budget=20000",
                              "--dump-dom", page.as_uri()], capture_output=True, text=True, check=True).stdout
        frames = re.findall(r"data:image/png;base64,([A-Za-z0-9+/=]+)", dom)
        if not frames:
            raise RuntimeError("chrome returned no frames")
        for i, b64 in enumerate(frames):
            (tmp / f"f{i:04d}.png").write_bytes(base64.b64decode(b64))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(tmp / "f%04d.png"),
                        "-vf", f"{CROP},split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=sierra2_4a",
                        "-loop", "0", str(OUT)], check=True)
    print(f"saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(frames)} frames at {FPS} fps)")


if __name__ == "__main__":
    main()
