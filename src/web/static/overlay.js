// Skeleton overlay: draws the tracker's skeleton and GOATA measurements on
// a <canvas> laid over the video.
//
// It draws exactly what the desktop tracker (src/pose/tracker.py) draws:
// same points, lines, colours and labels. No maths happens here: which
// points to join, the bow angle, the heel/IABH values and which way is
// "outward" all come from the backend's JSON, for whichever pose model
// (MediaPipe or YOLO) is set in config.py.

// Same colours as tracker.py (which writes them as BGR; these are RGB)
const COLORS = {
  skeleton: "rgb(255, 255, 255)",  // white lines
  lowerBody: "rgb(0, 200, 255)",   // teal dots: GOATA lower body
  head: "rgb(255, 255, 0)",        // yellow dots: head control
  bowLine: "rgb(255, 255, 0)",     // yellow: straight up from the ankle
  bow: "rgb(255, 0, 255)",         // magenta: the shin (ankle -> knee)
  heel: "rgb(0, 255, 255)",        // cyan: heel height vs the ankle
  iabh: "rgb(255, 165, 0)",        // orange: ankle height above the toe
  skip: "rgb(150, 150, 150)",      // grey: "n/a (bent)"
};

function createOverlay(player, data) {
  const canvas = document.getElementById("overlay");
  const ctx = canvas.getContext("2d");
  const button = document.getElementById("btn-overlay");
  const skeleton = data.skeleton;
  const videoW = data.video.width;
  const videoH = data.video.height;

  let visible = true;
  let showMeasurements = true;
  let currentFrame = 0;

  // -------------------------------------------------------------------
  // Where is the picture inside the player?
  // The video uses object-fit: contain, so a tall clip in a wide player
  // has black bars left and right. We work out the picture's real
  // position and size, and turn 0-1 landmark fractions into pixels in it.
  // -------------------------------------------------------------------
  let box = { x: 0, y: 0, w: 1, h: 1 };

  function resize() {
    const rect = canvas.getBoundingClientRect();
    // Draw at the screen's real pixel density so lines stay sharp on
    // high-DPI laptop screens (devicePixelRatio is 1.5 or 2 on many).
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); // from now on, draw in CSS pixels

    const scale = Math.min(rect.width / videoW, rect.height / videoH);
    box = {
      w: videoW * scale,
      h: videoH * scale,
      x: (rect.width - videoW * scale) / 2,
      y: (rect.height - videoH * scale) / 2,
    };
    draw(currentFrame);
  }

  const toPx = (kp) => [box.x + kp[0] * box.w, box.y + kp[1] * box.h];

  // -------------------------------------------------------------------
  // Drawing helpers
  // -------------------------------------------------------------------
  function line(a, b, color, width) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
  }

  function arrow(from, to, color) {
    line(from, to, color, 2);
    // Small arrowhead at "to", pointing along the line
    const angle = Math.atan2(to[1] - from[1], to[0] - from[0]);
    const size = 6;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(to[0], to[1]);
    ctx.lineTo(to[0] - size * Math.cos(angle - 0.5), to[1] - size * Math.sin(angle - 0.5));
    ctx.lineTo(to[0] - size * Math.cos(angle + 0.5), to[1] - size * Math.sin(angle + 0.5));
    ctx.fill();
  }

  function dot(p, color) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(p[0], p[1], 4, 0, Math.PI * 2);
    ctx.fill();
  }

  // Coloured text on a small dark box, so it reads on any background.
  // (x, y) is the text's left edge and vertical middle.
  function label(text, x, y, color, font) {
    ctx.font = font;
    ctx.textBaseline = "middle";
    const width = ctx.measureText(text).width;
    ctx.fillStyle = "rgba(0, 0, 0, 0.65)";
    ctx.beginPath();
    ctx.roundRect(x - 4, y - 9, width + 8, 18, 4);
    ctx.fill();
    ctx.fillStyle = color;
    ctx.fillText(text, x, y);
  }

  const signed = (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}`;
  const MONO = '12px "Geist Mono", ui-monospace, monospace';

  // -------------------------------------------------------------------
  // Draw one frame
  // -------------------------------------------------------------------
  function draw(frameIndex) {
    currentFrame = frameIndex;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const frame = data.frames[frameIndex];
    if (!visible || !frame || !frame.kp) return; // no athlete found on this frame

    const kp = frame.kp;
    const seen = (i) => kp[i][2] >= skeleton.min_confidence; // skip points the model isn't sure about

    // 1. Skeleton lines first, so the dots sit on top
    for (const [a, b] of skeleton.connections) {
      if (seen(a) && seen(b)) line(toPx(kp[a]), toPx(kp[b]), COLORS.skeleton, 2);
    }
    // 2. Dots: teal for the lower body, yellow for head control
    for (const i of skeleton.lower_body) if (seen(i)) dot(toPx(kp[i]), COLORS.lowerBody);
    for (const i of skeleton.head) if (seen(i)) dot(toPx(kp[i]), COLORS.head);

    // 3. Measurements and L/R labels, per leg
    for (const side of ["left", "right"]) {
      const leg = frame.legs[side];
      const idx = skeleton.legs[side];          // e.g. {hip: 23, knee: 25, ...}
      const p = (name) => toPx(kp[idx[name]]);  // that point in screen pixels
      const hip = p("hip"), knee = p("knee"), ankle = p("ankle");
      const labels = [];                        // [text, color, y] to place below

      if (showMeasurements) {
        // BOW LOAD: yellow = straight up from the ankle, magenta = the shin
        if (leg.bow_deg === null) {
          labels.push(["bow n/a (bent)", COLORS.skip, knee[1]]);
        } else {
          line(ankle, [ankle[0], knee[1]], COLORS.bowLine, 2);
          line(ankle, knee, COLORS.bow, 3);
          labels.push([`bow ${signed(leg.bow_deg)} deg`, COLORS.bow, knee[1]]);
        }
        // HEEL FLICK: arrow from the ankle's height to the heel
        if (leg.heel_pct !== null) {
          const heel = p("heel");
          arrow([heel[0], ankle[1]], heel, COLORS.heel);
          labels.push([`heel ${signed(leg.heel_pct)}%`, COLORS.heel, heel[1]]);
        }
        // IABH: straight down from the ankle to the toe's height, with a tick
        if (leg.iabh_pct !== null) {
          const toe = p("toe");
          line(ankle, [ankle[0], toe[1]], COLORS.iabh, 2);
          line([ankle[0] - 8, toe[1]], [ankle[0] + 8, toe[1]], COLORS.iabh, 2);
          labels.push([`iabh ${signed(leg.iabh_pct)}%`, COLORS.iabh, ankle[1]]);
        }

        // The heel and IABH labels sit at almost the same height, so push
        // labels apart until they're at least 20 px from each other.
        labels.sort((a, b) => a[2] - b[2]);
        for (let i = 1; i < labels.length; i++) {
          labels[i][2] = Math.max(labels[i][2], labels[i - 1][2] + 20);
        }
        // Put each leg's labels on its OUTER side so the two legs don't overlap
        ctx.font = MONO;
        for (const [text, color, y] of labels) {
          const width = ctx.measureText(text).width;
          const x = leg.outward < 0 ? knee[0] - width - 15 : knee[0] + 15;
          label(text, x, y, color, MONO);
        }
      }

      // Which leg the model thinks is which (athlete's left / right)
      label(side[0].toUpperCase(), hip[0] - 4, hip[1] - 16, COLORS.skeleton,
            '600 12px "Geist", system-ui, sans-serif');
    }
  }

  // -------------------------------------------------------------------
  // Wiring: redraw on every new video frame, and when the player resizes
  // (window resize, fullscreen). ResizeObserver tells us about both.
  // -------------------------------------------------------------------
  player.onFrame((_time, frame) => draw(frame));
  new ResizeObserver(resize).observe(canvas);
  resize();

  function toggleVisible() {
    visible = !visible;
    button.classList.toggle("active", visible);
    draw(currentFrame);
  }
  function toggleMeasurements() {
    showMeasurements = !showMeasurements;
    draw(currentFrame);
  }

  button.addEventListener("click", (event) => {
    event.stopPropagation();
    toggleVisible();
    button.blur();
  });
  player.addShortcut("o", toggleVisible);
  player.addShortcut("m", toggleMeasurements);
}
