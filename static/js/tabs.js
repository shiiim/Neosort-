function updateTabStreams(activeTab) {
  const classifyImg = document.getElementById('video-classify');
  const captureImg  = document.getElementById('video-capture');

  if (activeTab === 'classify') {
    if (classifyImg && !classifyImg.src.includes('/video_feed')) {
      classifyImg.src = '/video_feed';
    }
    if (captureImg) {
      captureImg.src = '';
    }
  } else if (activeTab === 'capture') {
    if (captureImg && !captureImg.src.includes('/video_feed')) {
      captureImg.src = '/video_feed';
    }
    if (classifyImg) {
      classifyImg.src = '';
    }
  } else {
    if (classifyImg) classifyImg.src = '';
    if (captureImg)  captureImg.src = '';
  }
}

const refreshBtn = document.getElementById('btn-refresh-stream');
if (refreshBtn) {
  refreshBtn.addEventListener('click', () => {
    const captureImg = document.getElementById('video-capture');
    if (captureImg) {
      captureImg.src = '';
      setTimeout(() => { captureImg.src = '/video_feed'; }, 50);
    }
  });
}

document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    const panel = document.getElementById('panel-' + btn.dataset.tab);
    if (panel) panel.classList.add('active');
    updateTabStreams(btn.dataset.tab);
  });
});


