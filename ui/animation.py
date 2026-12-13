"""A self-contained HTML player for denoising frames (no reruns, no extra packages)."""
from __future__ import annotations

import json

_TEMPLATE = """
<div style="font-family:sans-serif;background:#fff;color:#222;padding:8px;border-radius:6px">
  <div style="display:flex;gap:24px">
    <figure style="margin:0;text-align:center">
      <img id="x" width="196" height="196" style="image-rendering:pixelated" alt="noisy state x_t">
      <figcaption>noisy state x<sub>t</sub></figcaption></figure>
    <figure style="margin:0;text-align:center">
      <img id="x0" width="196" height="196" style="image-rendering:pixelated" alt="predicted clean image">
      <figcaption>predicted clean x&#770;<sub>0</sub></figcaption></figure>
  </div>
  <div style="margin-top:8px;display:flex;gap:12px;align-items:center">
    <button id="play" type="button">Pause</button>
    <input id="pos" type="range" min="0" value="0" style="width:260px" aria-label="frame">
    <span id="label"></span>
  </div>
</div>
<script>
const frames = __FRAMES__;
const el = (id) => document.getElementById(id);
let i = 0, timer = null;
el("pos").max = frames.length - 1;
function show(k) {
  i = k;
  el("x").src = "data:image/png;base64," + frames[k].x;
  el("x0").src = "data:image/png;base64," + frames[k].x0;
  el("pos").value = k;
  el("label").textContent = "frame " + (k + 1) + "/" + frames.length +
    (frames[k].t === "final" ? " (final)" : " (t = " + frames[k].t + ")");
}
function stop() { clearInterval(timer); timer = null; el("play").textContent = "Play"; }
function start() {
  if (i === frames.length - 1) show(0);
  el("play").textContent = "Pause";
  timer = setInterval(() => { if (i < frames.length - 1) show(i + 1); else stop(); }, 450);
}
el("play").onclick = () => (timer ? stop() : start());
el("pos").oninput = (e) => { stop(); show(Number(e.target.value)); };
show(0); start();
</script>
"""


def animation_html(frames: list) -> str:
    """``frames`` must already have passed ``api_client.check_trajectory``."""
    data = [{"t": f["timestep"], "x": f["x_t_png"], "x0": f["x0_pred_png"]} for f in frames]
    return _TEMPLATE.replace("__FRAMES__", json.dumps(data))
