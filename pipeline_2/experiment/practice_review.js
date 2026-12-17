function continuePracticeReview() {
  const last = records.at(-1);
  if (!last || last.full_slot) return false;
  if (last.status === "interrupted") {
    $("feedback").textContent = "The tab became hidden during a solve. Download these responses before starting the after-practice assessment.";
    $("next").hidden = true;
    $("download").hidden = false;
    return true;
  }

  const exercise = trials[records.length - 1];
  const solution = solutions[exercise.id];
  showBoard(exercise.fen);
  $("board").classList.remove("covered");
  for (const cell of $("board").children) {
    const {square} = cell.dataset;
    cell.classList.toggle("marked", square === solution.first.slice(0, 2) || square === solution.first.slice(2, 4));
  }
  $("progress").textContent = "Position " + records.length + " of " + trials.length;
  $("side").textContent = "Review the solution";
  $("feedback").textContent = "Solution: " + solution.line;
  $("next").textContent = records.length === trials.length ? "Finish study" : "Continue";
  $("next").hidden = false;
  $("next").disabled = true;

  const required = practiceSlotMs - last.elapsed_ms;
  let reviewed = last.reviewed_ms ?? 0;
  let visibleSince = document.hidden ? null : performance.now();
  const save = () => {
    last.reviewed_ms = Math.floor(reviewed);
    try { localStorage.setItem(storageKey, JSON.stringify(records)); } catch {}
  };
  const update = () => {
    const visible = !document.hidden && visibleSince !== null;
    const segment = visible ? performance.now() - visibleSince : 0;
    const remaining = Math.max(0, required - reviewed - segment);
    $("clock").textContent = visible ? Math.ceil(remaining / 1000) + " s" : "Review paused";
    $("bar").value = remaining / practiceSlotMs;
    if (remaining === 0) {
      clearInterval(timer);
      document.removeEventListener("visibilitychange", syncVisibility);
      window.removeEventListener("pagehide", syncVisibility);
      window.removeEventListener("pageshow", syncVisibility);
      reviewed = required;
      last.full_slot = true;
      save();
      $("clock").textContent = "Review complete";
      $("next").disabled = false;
    }
  };
  const syncVisibility = event => {
    if (document.hidden || event.type === "pagehide") {
      if (visibleSince !== null) {
        const end = event.timeStamp || performance.now();
        reviewed = Math.min(required, reviewed + Math.max(0, end - visibleSince));
        visibleSince = null;
        save();
      }
    } else if (visibleSince === null) {
      visibleSince = performance.now();
    }
    update();
  };
  const timer = setInterval(update, 100);
  document.addEventListener("visibilitychange", syncVisibility);
  window.addEventListener("pagehide", syncVisibility);
  window.addEventListener("pageshow", syncVisibility);
  update();
  return true;
}
