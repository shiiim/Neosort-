// ─── Stream refresh helper ──────────────────────────────────────────────
function refreshStream(imgId) {
  const img = document.getElementById(imgId);
  if (img) {
    img.src = '';
    setTimeout(() => { img.src = '/video_feed'; }, 50);
  }
}


