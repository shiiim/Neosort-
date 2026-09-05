// ─── Stream refresh helper ──────────────────────────────────────────────
function refreshStream(imgId) {
  const img = document.getElementById(imgId);
  if (img) {
    img.src = '/video_feed?t=' + Date.now();
  }
}


