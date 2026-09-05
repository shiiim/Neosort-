// ─── Classify from server camera ────────────────────────────────────────
document.getElementById('btn-classify').addEventListener('click', async () => {
  try {
    const frameRes = await fetch('/api/capture_server_frame', { method: 'POST' });
    if (!frameRes.ok) {
      const err = await frameRes.json();
      throw new Error(err.detail || 'Could not get camera frame');
    }
    const frameData = await frameRes.json();
    await classifyImage(frameData.image);
    refreshStream('video-classify');
  } catch (e) {
    document.getElementById('classify-empty').style.display = 'block';
    document.getElementById('classify-empty').textContent = e.message;
    document.getElementById('classify-readout').style.display = 'none';
  }
});

// ─── Classify from uploaded file ────────────────────────────────────────
document.getElementById('classify-file-upload').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const dataUrl = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
  await classifyImage(dataUrl);
  e.target.value = '';
  refreshStream('video-classify');
});



async function classifyImage(image) {
  // Show snapshot immediately
  const snapshotWrap = document.getElementById('snapshot-wrap');
  const snapshotImg = document.getElementById('classify-snapshot');
  snapshotImg.src = image;
  snapshotWrap.style.display = 'block';

  try {
    const res = await fetch('/api/classify', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Classification failed');

    document.getElementById('classify-empty').style.display = 'none';
    const readout = document.getElementById('classify-readout');
    readout.style.display = 'block';

    const labelEl = document.getElementById('classify-label');
    labelEl.textContent = data.label;
    labelEl.className = 'label ' + (data.is_unknown ? 'unknown' : 'known');

    document.getElementById('classify-gauge').style.width = (data.confidence * 100).toFixed(0) + '%';
    document.getElementById('classify-conf').textContent = (data.confidence * 100).toFixed(0) + '%';
  } catch (e) {
    document.getElementById('classify-empty').style.display = 'block';
    document.getElementById('classify-empty').textContent = e.message;
    document.getElementById('classify-readout').style.display = 'none';
  }
}
