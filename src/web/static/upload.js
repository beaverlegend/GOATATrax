// Upload page: send the file, then poll the server until processing is done.

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const progress = document.getElementById("progress");
const label = document.getElementById("progress-label");
const value = document.getElementById("progress-value");
const bar = document.getElementById("progress-bar");
const fileName = document.getElementById("progress-file");
const errorBox = document.getElementById("error");

// What each server state is called on screen
const STAGES = {
  queued: "Waiting to start",
  converting: "Converting video",
  analyzing: "Tracking and scoring frames",
  done: "Done",
};

function showProgress(text, fraction) {
  progress.hidden = false;
  label.textContent = text;
  value.textContent = fraction == null ? "" : `${Math.round(fraction * 100)}%`;
  bar.style.width = `${(fraction ?? 0) * 100}%`;
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
  progress.hidden = true;
  dropzone.classList.remove("busy");
}

// Drag and drop: highlight the box while a file hovers over it
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault(); // without this the browser would just open the file
  dropzone.classList.add("dragging");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragging"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragging");
  if (e.dataTransfer.files.length) start(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) start(fileInput.files[0]);
});

function start(file) {
  if (dropzone.classList.contains("busy")) return; // one clip at a time
  dropzone.classList.add("busy");
  errorBox.hidden = true;
  fileName.textContent = file.name;

  // XMLHttpRequest (instead of fetch) because it can report upload progress
  const form = new FormData();
  form.append("video", file);
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/upload");
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) showProgress("Uploading", e.loaded / e.total);
  };
  xhr.onload = () => {
    let reply = {};
    try { reply = JSON.parse(xhr.responseText); } catch { /* not JSON */ }
    if (xhr.status !== 200) return showError(reply.error || "Upload failed.");
    poll(reply.job_id);
  };
  xhr.onerror = () => showError("Couldn't reach the server. Is it still running?");
  xhr.send(form);
}

// Ask the server how the job is going every half second
async function poll(jobId) {
  try {
    const res = await fetch(`/api/jobs/${jobId}`);
    const job = await res.json();
    if (job.state === "error") return showError(job.error);
    if (job.state === "done") {
      showProgress(STAGES.done, 1);
      window.location.href = `/results/${jobId}`;
      return;
    }
    // Converting has no percentage, so only show one while analysing
    showProgress(STAGES[job.state] || job.state, job.state === "analyzing" ? job.progress : null);
  } catch {
    return showError("Lost connection to the server.");
  }
  setTimeout(() => poll(jobId), 500);
}
