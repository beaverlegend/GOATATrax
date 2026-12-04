// Score timeline: graphs the GOATA score for every frame under the video.
//   - thin grey line  = the raw per-frame score (it's jumpy: each frame is
//                       judged on its own as the legs move through a step)
//   - accent line     = the same score averaged over half a second, easier to read
//   - dashed line     = the pass mark
//   - red bands       = flagged moments (score stayed under the pass mark)
//   - white line      = where the video is right now
// Click (or drag) anywhere on it to jump the video there.

function createTimeline(player, data) {
  const wrap = document.getElementById("timeline");
  const canvas = document.getElementById("timeline-canvas");
  const tooltip = document.getElementById("timeline-tooltip");
  const ctx = canvas.getContext("2d");
  const frames = data.frames;
  const fps = data.video.fps;
  const duration = data.video.duration;
  document.getElementById("legend-pass").textContent = data.pass_score;

  // Read colours from the CSS design tokens, so the graph matches the page
  const css = getComputedStyle(document.documentElement);
  const color = (name) => css.getPropertyValue(name).trim();

  // Raw score per frame (null = no score on that frame)
  const raw = frames.map((f) => f.overall);

  // Smoothed score: average of the scored frames within +/- 0.25 s.
  const half = Math.round(fps * 0.25);
  const smooth = raw.map((_, i) => {
    let sum = 0, count = 0;
    for (let j = Math.max(0, i - half); j <= Math.min(raw.length - 1, i + half); j++) {
      if (raw[j] !== null) { sum += raw[j]; count++; }
    }
    return count ? sum / count : null;
  });

  const PAD = { top: 8, bottom: 20, left: 28, right: 8 }; // room for axis labels
  let width = 0, height = 0, currentTime = 0;

  // Frame number <-> x position, score <-> y position
  const xOf = (time) => PAD.left + (time / duration) * (width - PAD.left - PAD.right);
  const yOf = (score) => PAD.top + (1 - score / 100) * (height - PAD.top - PAD.bottom);
  const timeOf = (x) => Math.max(0, Math.min(duration, ((x - PAD.left) / (width - PAD.left - PAD.right)) * duration));

  function resize() {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    width = rect.width;
    height = rect.height;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw();
  }

  // Draw a list of per-frame values as a line, with gaps where it's null
  function plot(values, strokeStyle, lineWidth) {
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = lineWidth;
    ctx.lineJoin = "round";
    ctx.beginPath();
    let drawing = false;
    values.forEach((v, i) => {
      if (v === null) { drawing = false; return; }
      const x = xOf(i / fps), y = yOf(v);
      if (drawing) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      drawing = true;
    });
    ctx.stroke();
  }

  function draw() {
    ctx.clearRect(0, 0, width, height);
    ctx.font = '10px "Geist Mono", ui-monospace, monospace';
    ctx.textBaseline = "middle";

    // Flagged stretches: soft red bands behind everything
    ctx.fillStyle = "rgba(255, 97, 102, 0.12)";
    for (const f of data.flags) {
      ctx.fillRect(xOf(f.start), PAD.top, Math.max(1, xOf(f.end) - xOf(f.start)), height - PAD.top - PAD.bottom);
    }

    // Horizontal grid at 0 / 50 / 100, with labels
    ctx.fillStyle = color("--subtle");
    ctx.strokeStyle = color("--border");
    ctx.lineWidth = 1;
    for (const s of [0, 50, 100]) {
      ctx.beginPath();
      ctx.moveTo(PAD.left, Math.round(yOf(s)) + 0.5);
      ctx.lineTo(width - PAD.right, Math.round(yOf(s)) + 0.5);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(String(s), PAD.left - 6, yOf(s));
    }

    // Time labels along the bottom, every few seconds
    const step = duration > 40 ? 10 : duration > 15 ? 5 : 2;
    ctx.textAlign = "center";
    for (let t = 0; t <= duration; t += step) {
      ctx.fillText(`${t}s`, xOf(t), height - PAD.bottom / 2);
    }

    // Pass mark: dashed line
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = color("--muted");
    ctx.beginPath();
    ctx.moveTo(PAD.left, yOf(data.pass_score));
    ctx.lineTo(width - PAD.right, yOf(data.pass_score));
    ctx.stroke();
    ctx.setLineDash([]);

    // The scores
    plot(raw, "rgba(255, 255, 255, 0.18)", 1);
    plot(smooth, color("--accent"), 1.5);

    // Playhead: where the video is now
    const x = Math.round(xOf(currentTime)) + 0.5;
    ctx.strokeStyle = color("--text");
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, PAD.top);
    ctx.lineTo(x, height - PAD.bottom);
    ctx.stroke();
  }

  // ------------------------------------------------------------------
  // Mouse: hover shows time + score, click/drag seeks the video
  // ------------------------------------------------------------------
  function localX(event) {
    return event.clientX - canvas.getBoundingClientRect().left;
  }

  let dragging = false;
  canvas.addEventListener("pointerdown", (event) => {
    dragging = true;
    canvas.setPointerCapture(event.pointerId);
    player.seek(timeOf(localX(event)));
  });
  canvas.addEventListener("pointerup", () => { dragging = false; });
  canvas.addEventListener("pointermove", (event) => {
    const x = localX(event);
    const time = timeOf(x);
    if (dragging) player.seek(time);
    const score = raw[player.frameAt(time)];
    tooltip.hidden = false;
    tooltip.textContent = `${player.formatTime(time)} · ${score === null ? "no score" : score}`;
    tooltip.style.left = `${Math.max(40, Math.min(width - 40, x))}px`;
  });
  canvas.addEventListener("pointerleave", () => { tooltip.hidden = true; });

  player.onFrame((time) => { currentTime = time; draw(); });
  new ResizeObserver(resize).observe(canvas);
  resize();
}
