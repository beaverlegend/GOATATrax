// Results page: load the per-frame data, then wire up the player, the
// skeleton overlay, the score timeline, the side panel and the flags.

async function main() {
  const res = await fetch(`/api/results/${JOB_ID}`);
  const data = await res.json();

  if (data.clip_name) {
    document.getElementById("clip-title").textContent = data.clip_name;
    document.title = `${data.clip_name} · ${data.app_name}`;
  }

  const player = createPlayer({ fps: data.video.fps, frameCount: data.video.frame_count });
  player.video.src = `/media/${JOB_ID}/video.mp4`;
  createOverlay(player, data);
  createTimeline(player, data);
  const updatePanel = createScorePanel(player, data);
  const updateFlags = createFlagList(player, data);

  player.onFrame((time, frame) => {
    updatePanel(time, frame);
    updateFlags(time);
  });
}

// ---------------------------------------------------------------------
// Side panel: the scores for the frame on screen right now
// ---------------------------------------------------------------------
function createScorePanel(player, data) {
  const $ = (id) => document.getElementById(id);

  // One table row per check: label, left leg, right leg
  const rows = {};
  for (const check of data.checks) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<th>${check.label}</th><td class="mono"></td><td class="mono"></td>`;
    $("score-rows").appendChild(tr);
    rows[check.id] = { left: tr.children[1], right: tr.children[2] };
  }

  // Show one score cell: the number, red if it fails, "n/a" (with the
  // reason on hover) if it couldn't be scored on this frame.
  function setCell(cell, result) {
    if (!result || result.score === null) {
      cell.textContent = "n/a";
      cell.className = "mono na";
      cell.title = result ? reasonText(result.reason) : "No pose on this frame";
    } else {
      cell.textContent = result.score;
      cell.className = `mono ${result.pass ? "" : "fail"}`;
      cell.title = result.pass ? "Pass" : "Fail";
    }
  }

  function reasonText(reason) {
    if (reason === "no foot pts") return "This pose model has no heel/toe points yet";
    if (reason === "leg bent") return "Leg is bent (swinging), so it isn't judged";
    return reason;
  }

  function setScore(cell, value) {
    cell.textContent = value === null || value === undefined ? "–" : value;
    cell.classList.toggle("fail", value !== null && value !== undefined && value < data.pass_score);
  }

  return function update(time, frameIndex) {
    $("side-time").textContent = player.formatTime(time);
    $("side-frame").textContent = frameIndex + 1;
    const frame = data.frames[frameIndex];

    if (!frame || !frame.kp) {
      setScore($("overall-score"), null);
      $("overall-view").textContent = "No athlete found on this frame";
      for (const id in rows) { setCell(rows[id].left, null); setCell(rows[id].right, null); }
      setScore($("composite-left"), null);
      setScore($("composite-right"), null);
      return;
    }

    setScore($("overall-score"), frame.overall);
    $("overall-view").textContent = frame.view === "side"
      ? "Side view: don't trust these numbers"
      : `${frame.view[0].toUpperCase()}${frame.view.slice(1)} view`;  // "back" -> "Back view"
    for (const id in rows) {
      setCell(rows[id].left, frame.legs.left.checks[id]);
      setCell(rows[id].right, frame.legs.right.checks[id]);
    }
    setScore($("composite-left"), frame.legs.left.composite);
    setScore($("composite-right"), frame.legs.right.composite);
  };
}

// ---------------------------------------------------------------------
// Flagged moments: click one to jump to it. The one the video is inside
// right now is highlighted.
// ---------------------------------------------------------------------
function createFlagList(player, data) {
  const list = document.getElementById("flag-list");
  document.getElementById("flag-count").textContent = data.flags.length;
  document.getElementById("flag-help").textContent = data.flags.length
    ? `Where the GOATA score stayed under ${data.pass_score}. Click to jump there.`
    : `The GOATA score never stayed under ${data.pass_score}. Nothing to flag.`;

  const items = data.flags.map((flag) => {
    const li = document.createElement("li");
    li.innerHTML = `
      <button class="flag">
        <span class="mono">${player.formatTime(flag.start)} – ${player.formatTime(flag.end)}</span>
        <span class="mono muted">avg ${flag.avg} · low ${flag.lowest}</span>
      </button>`;
    li.querySelector("button").addEventListener("click", (event) => {
      player.video.pause();
      player.seek(flag.start + 0.001);
      event.currentTarget.blur();
    });
    list.appendChild(li);
    return li;
  });

  return function update(time) {
    data.flags.forEach((flag, i) => {
      items[i].classList.toggle("active", time >= flag.start && time < flag.end);
    });
  };
}

main();
