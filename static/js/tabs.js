// ─── Tabs & Refresh Stream listener ──────────────────────────────────────
document.getElementById('btn-refresh-stream').addEventListener('click', () => {
  refreshStream('video-capture');
});

document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('panel-' + btn.dataset.tab).classList.add('active');
    if (btn.dataset.tab === 'capture') refreshStream('video-capture');
    if (btn.dataset.tab === 'classify') refreshStream('video-classify');
  });
});


