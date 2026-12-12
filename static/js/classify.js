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
    const text = await res.text();
    let data;
    try {
      data = JSON.parse(text);
    } catch (_) {
      throw new Error(text || `Classification failed (HTTP ${res.status})`);
    }
    if (!res.ok) throw new Error(data.detail || 'Classification failed');

    document.getElementById('classify-empty').style.display = 'none';
    const readout = document.getElementById('classify-readout');
    readout.style.display = 'block';

    const src = document.getElementById('classify-source');
    if (src) {
      src.textContent = `CHECKED BY: Manual Check · ${new Date().toLocaleTimeString()}`;
    }

    const labelEl = document.getElementById('classify-label');
    labelEl.textContent = data.label;
    labelEl.className = 'label ' + (data.is_unknown ? 'unknown' : 'known');

    document.getElementById('classify-gauge').style.width = (data.confidence * 100).toFixed(0) + '%';
    document.getElementById('classify-conf').textContent = (data.confidence * 100).toFixed(0) + '%';

    // Show bin assignment
    let binEl = document.getElementById('classify-bin');
    if (!binEl) {
      binEl = document.createElement('div');
      binEl.id = 'classify-bin';
      binEl.className = 'classify-bin-badge';
      document.getElementById('classify-readout').appendChild(binEl);
    }
    if (data.bin_id && data.bin_id > 0) {
      binEl.textContent = `→ BIN ${data.bin_id}`;
      binEl.className = 'classify-bin-badge assigned';
    } else {
      binEl.textContent = data.is_unknown ? '→ REJECT (BIN 0)' : '→ NOT ASSIGNED';
      binEl.className = 'classify-bin-badge unassigned';
    }
  } catch (e) {
    document.getElementById('classify-empty').style.display = 'block';
    document.getElementById('classify-empty').textContent = e.message;
    document.getElementById('classify-readout').style.display = 'none';
  }
}
