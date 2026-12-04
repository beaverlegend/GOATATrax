// Video player with custom controls (YouTube-style).
//
// Usage:
//   const player = createPlayer({ fps: 30, frameCount: 537 });
//   player.onFrame((time, frame) => { ... });   // runs for EVERY frame shown
//   player.seek(12.5);
//
// The important idea: onFrame() listeners are called whenever a new video
// frame actually appears on screen (while playing, after a seek, after a
// frame step). The overlay, side panel and timeline all hang off this, so
// they always match the picture.

function createPlayer({ fps, frameCount }) {
  const $ = (id) => document.getElementById(id);
  const root = $("player");
  const video = $("video");
  const seekBar = $("seek");
  const SPEEDS = [0.25, 0.5, 1];

  const frameListeners = [];
  let duration = 0;
  let scrubbing = false;
  let wasPlayingBeforeScrub = false;

  // ---------------------------------------------------------------------
  // Time <-> frame number.
  // The video has a FIXED frame rate (the backend converted it), so frame
  // i is on screen from i/fps until (i+1)/fps. The tiny + 0.001 absorbs
  // rounding errors like 12.9999 that should be 13.
  // ---------------------------------------------------------------------
  function frameAt(time) {
    return Math.max(0, Math.min(frameCount - 1, Math.floor(time * fps + 0.001)));
  }

  function formatTime(seconds) {
    // 83.456 -> "1:23.45"
    const m = Math.floor(seconds / 60);
    const s = seconds - m * 60;
    return `${m}:${s.toFixed(2).padStart(5, "0")}`;
  }

  // ---------------------------------------------------------------------
  // The frame "tick".
  // requestVideoFrameCallback asks the browser: "call me when the next
  // frame is shown, and tell me that frame's exact timestamp". It has to
  // be re-registered every time, so the callback registers itself again.
  // Browsers without it fall back to requestAnimationFrame (~60x a
  // second), reading video.currentTime instead.
  // ---------------------------------------------------------------------
  let lastFrame = -1;
  function emitFrame(time) {
    updateUI(time);
    const frame = frameAt(time);
    lastFrame = frame;
    frameListeners.forEach((listener) => listener(time, frame));
  }

  if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
    const onVideoFrame = (_now, metadata) => {
      emitFrame(metadata.mediaTime);
      video.requestVideoFrameCallback(onVideoFrame);
    };
    video.requestVideoFrameCallback(onVideoFrame);
  } else {
    const loop = () => {
      if (frameAt(video.currentTime) !== lastFrame) emitFrame(video.currentTime);
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }
  // Seeking while paused: make sure listeners hear about it even if the
  // browser doesn't fire a video-frame callback for it.
  video.addEventListener("seeked", () => emitFrame(video.currentTime));

  // ---------------------------------------------------------------------
  // Controls
  // ---------------------------------------------------------------------
  function togglePlay() {
    if (video.paused || video.ended) video.play();
    else video.pause();
  }

  function seek(time) {
    video.currentTime = Math.max(0, Math.min(duration, time));
    updateUI(video.currentTime); // move the seek bar now, not when the frame arrives
  }

  // Step from the frame that is actually ON SCREEN (lastFrame), not from
  // video.currentTime: right after pausing, currentTime can lag a fraction
  // behind the picture. If you press the key again before the last step's
  // frame has appeared, keep counting from where that step was going.
  let pendingFrame = null;
  function stepFrame(delta) {
    video.pause();
    const base = video.seeking && pendingFrame !== null ? pendingFrame : lastFrame;
    const target = Math.max(0, Math.min(frameCount - 1, base + delta));
    pendingFrame = target;
    // Aim for the MIDDLE of the frame, so rounding can't land us on its neighbour
    seek((target + 0.5) / fps);
  }

  function setSpeed(speed) {
    video.playbackRate = speed;
    $("btn-speed").textContent = `${speed}×`;
    document.querySelectorAll("#speed-menu button").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.speed) === speed);
    });
  }

  function changeSpeed(direction) {
    const i = SPEEDS.indexOf(video.playbackRate);
    const next = SPEEDS[Math.max(0, Math.min(SPEEDS.length - 1, (i === -1 ? 2 : i) + direction))];
    setSpeed(next);
  }

  function toggleFullscreen() {
    // Full-screen the whole player (not just the <video>), so our controls
    // and the overlay come along.
    if (document.fullscreenElement) document.exitFullscreen();
    else root.requestFullscreen();
  }

  // ---------------------------------------------------------------------
  // Drawing the controls
  // ---------------------------------------------------------------------
  function updateUI(time) {
    if (!duration) return;
    const fraction = time / duration;
    if (!scrubbing) {
      $("seek-played").style.width = `${fraction * 100}%`;
      $("seek-thumb").style.left = `${fraction * 100}%`;
    }
    $("time-current").textContent = formatTime(time);
  }

  function updateBuffered() {
    // How much of the video the browser has downloaded so far
    if (!duration || !video.buffered.length) return;
    const end = video.buffered.end(video.buffered.length - 1);
    $("seek-buffered").style.width = `${(end / duration) * 100}%`;
  }

  video.addEventListener("loadedmetadata", () => {
    duration = video.duration;
    $("time-total").textContent = formatTime(duration);
    emitFrame(0);
  });
  video.addEventListener("progress", updateBuffered);
  video.addEventListener("play", () => root.classList.add("playing"));
  video.addEventListener("pause", () => root.classList.remove("playing"));
  video.addEventListener("ended", () => root.classList.remove("playing"));
  document.addEventListener("fullscreenchange", () => {
    root.classList.toggle("fullscreen", document.fullscreenElement === root);
  });

  // ---------------------------------------------------------------------
  // Seek bar: click or drag anywhere on it.
  // setPointerCapture keeps sending us mouse moves even if the pointer
  // drifts off the bar while dragging.
  // ---------------------------------------------------------------------
  function timeFromPointer(event) {
    const rect = seekBar.getBoundingClientRect();
    const fraction = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    return fraction * duration;
  }

  function showScrubPosition(time) {
    const pct = `${(time / duration) * 100}%`;
    $("seek-played").style.width = pct;
    $("seek-thumb").style.left = pct;
  }

  seekBar.addEventListener("pointerdown", (event) => {
    if (!duration) return;
    scrubbing = true;
    wasPlayingBeforeScrub = !video.paused;
    video.pause(); // pause while dragging, like YouTube
    seekBar.setPointerCapture(event.pointerId);
    root.classList.add("scrubbing");
    const time = timeFromPointer(event);
    showScrubPosition(time);
    video.currentTime = time;
  });

  seekBar.addEventListener("pointermove", (event) => {
    if (!duration) return;
    const time = timeFromPointer(event);
    // Hover tooltip with the time under the pointer
    const tooltip = $("seek-tooltip");
    tooltip.hidden = false;
    tooltip.textContent = formatTime(time);
    tooltip.style.left = `${(time / duration) * 100}%`;
    if (scrubbing) {
      showScrubPosition(time);
      video.currentTime = time;
    }
  });

  seekBar.addEventListener("pointerup", () => {
    if (!scrubbing) return;
    scrubbing = false;
    root.classList.remove("scrubbing");
    if (wasPlayingBeforeScrub) video.play();
  });
  seekBar.addEventListener("pointerleave", () => {
    if (!scrubbing) $("seek-tooltip").hidden = true;
  });

  // ---------------------------------------------------------------------
  // Buttons. After a click we blur() the button, so pressing Space later
  // doesn't "click" it again on top of our own Space shortcut.
  // ---------------------------------------------------------------------
  function onClick(id, handler) {
    $(id).addEventListener("click", (event) => {
      event.stopPropagation(); // don't let it reach the video's click handler
      handler(event);
      event.currentTarget.blur();
    });
  }
  onClick("btn-play", togglePlay);
  onClick("btn-back", () => stepFrame(-1));
  onClick("btn-forward", () => stepFrame(1));
  onClick("btn-fullscreen", toggleFullscreen);
  onClick("btn-speed", () => { $("speed-menu").hidden = !$("speed-menu").hidden; });
  document.querySelectorAll("#speed-menu button").forEach((button) => {
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      setSpeed(Number(button.dataset.speed));
      $("speed-menu").hidden = true;
      button.blur();
    });
  });
  document.addEventListener("click", () => { $("speed-menu").hidden = true; });

  // Click the picture to play/pause; double-click for full screen (like YouTube)
  video.addEventListener("click", togglePlay);
  video.addEventListener("dblclick", toggleFullscreen);
  // Stop clicks on the control bar's empty space from reaching the video
  root.querySelector(".controls").addEventListener("click", (e) => e.stopPropagation());

  // ---------------------------------------------------------------------
  // Hide the controls while playing if the mouse sits still for 2.5 s
  // ---------------------------------------------------------------------
  let idleTimer;
  function wake() {
    root.classList.remove("idle");
    clearTimeout(idleTimer);
    idleTimer = setTimeout(() => root.classList.add("idle"), 2500);
  }
  root.addEventListener("mousemove", wake);
  root.addEventListener("mouseleave", () => root.classList.add("idle"));
  video.addEventListener("pause", wake);

  // Shortcuts added by other parts of the page (e.g. the overlay's "o" and "m")
  const extraShortcuts = {};

  // ---------------------------------------------------------------------
  // Keyboard shortcuts (YouTube's). event.key is the character typed, so
  // Shift+, arrives as "<" and Shift+. as ">".
  // ---------------------------------------------------------------------
  document.addEventListener("keydown", (event) => {
    if (event.target.closest("input, textarea, select") || event.ctrlKey || event.metaKey || event.altKey) return;
    const key = event.key;
    const actions = {
      " ": togglePlay,
      k: togglePlay,
      ",": () => stepFrame(-1),
      ".": () => stepFrame(1),
      ArrowLeft: () => seek(video.currentTime - 5),
      ArrowRight: () => seek(video.currentTime + 5),
      j: () => seek(video.currentTime - 10),
      l: () => seek(video.currentTime + 10),
      "<": () => changeSpeed(-1),
      ">": () => changeSpeed(1),
      f: toggleFullscreen,
      Home: () => seek(0),
      End: () => seek(duration),
    };
    let action = actions[key] || actions[key.toLowerCase()] || extraShortcuts[key.toLowerCase()];
    if (!action && /^[0-9]$/.test(key)) action = () => seek((Number(key) / 10) * duration);
    if (!action) return;
    event.preventDefault(); // e.g. stop Space and arrows from scrolling the page
    action();
    wake();
  });

  return {
    video,
    onFrame: (listener) => frameListeners.push(listener),
    addShortcut: (key, handler) => { extraShortcuts[key] = handler; },
    seek,
    frameAt,
    formatTime,
  };
}
