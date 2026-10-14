// ─── Status polling & category table ────────────────────────────────────
async function refreshStatus() {
  try {
    const res = await fetch('/api/status');
    const data = await res.json();
    const led = document.getElementById('led-model');
    const ledText = document.getElementById('led-model-text');
    led.classList.toggle('on', data.model_loaded);
    ledText.textContent = data.model_loaded
      ? `MODEL: TRAINED (${data.categories_trained.length} CATEGORIES)`
      : 'MODEL: NOT TRAINED';
    renderCategoryTable(data.dataset_categories);

    const datalist = document.getElementById('category-suggestions');
    datalist.innerHTML = Object.keys(data.dataset_categories).map(c => `<option value="${c}">`).join('');
  } catch (e) { /* ignore */ }
}
refreshStatus();
setInterval(refreshStatus, 4000);

const CAT_PREVIEW_LIMIT = 5;

function renderCategoryTable(counts) {
  const wrap = document.getElementById('category-table-wrap');
  const entries = Object.entries(counts);
  if (entries.length === 0) {
    wrap.innerHTML = '<div class="empty-state">No categories captured yet.</div>';
    return;
  }

  // Preserve expanded state across refreshes
  const wasExpanded = wrap.dataset.expanded === 'true';
  const showAll = wasExpanded || entries.length <= CAT_PREVIEW_LIMIT;
  const visible = showAll ? entries : entries.slice(-CAT_PREVIEW_LIMIT);   // most recent N

  const tableRows = visible.map(([name, count]) => `
    <tr>
      <td>${name}</td>
      <td class="num">${count}</td>
      <td style="text-align:right;"><button class="delete-btn" data-category="${name}">✕</button></td>
    </tr>
  `).join('');

  const seeAllBtn = entries.length > CAT_PREVIEW_LIMIT
    ? `<button class="ghost see-all-btn" style="margin-top:8px;width:100%;">
         ${showAll ? `▲ Collapse (showing all ${entries.length})` : `▼ See All (${entries.length} categories)`}
       </button>`
    : '';

  wrap.innerHTML = `
    <table>
      <thead><tr><th>Category</th><th class="num">Images</th><th></th></tr></thead>
      <tbody>${tableRows}</tbody>
    </table>
    ${seeAllBtn}
  `;
  wrap.dataset.expanded = showAll ? 'true' : 'false';

  wrap.querySelectorAll('.delete-btn').forEach(btn => {
    btn.addEventListener('click', async () => {
      const cat = btn.dataset.category;
      if (!confirm(`Delete category "${cat}" and all its images?`)) return;
      try {
        const res = await fetch(`/api/categories/${encodeURIComponent(cat)}`, { method: 'DELETE' });
        if (!res.ok) {
          const err = await res.json();
          throw new Error(err.detail || 'Delete failed');
        }
        refreshStatus();
      } catch (e) {
        alert('Delete error: ' + e.message);
      }
    });
  });

  const seeAllBtnEl = wrap.querySelector('.see-all-btn');
  if (seeAllBtnEl) {
    seeAllBtnEl.addEventListener('click', () => {
      wrap.dataset.expanded = wrap.dataset.expanded === 'true' ? 'false' : 'true';
      // Re-render with same data immediately (no network call needed)
      renderCategoryTable(counts);
    });
  }
}

// ─── Capture from server camera ─────────────────────────────────────────
document.getElementById('btn-capture').addEventListener('click', async () => {
  const category = document.getElementById('capture-category').value.trim();
  const log = document.getElementById('capture-log');
  if (!category) { log.textContent = 'Enter a category name first.'; log.className = 'log err'; return; }

  try {
    const frameRes = await fetch('/api/capture_server_frame', { method: 'POST' });
    if (!frameRes.ok) {
      const err = await frameRes.json();
      throw new Error(err.detail || 'Could not get camera frame');
    }
    const frameData = await frameRes.json();
    const image = frameData.image;

    const res = await fetch('/api/capture', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ category, image })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Capture failed');
    log.textContent = `Saved. ${category}: ${data.count} image(s) total.`;
    log.className = 'log ok';
    refreshStatus();
    refreshStream('video-capture');
  } catch (e) {
    log.textContent = e.message;
    log.className = 'log err';
  }
});


// ─── File preview & upload ──────────────────────────────────────────────
const fileInput = document.getElementById('file-upload');
const previewGrid = document.getElementById('preview-grid');
const selectedFiles = [];

fileInput.addEventListener('change', () => {
  previewGrid.innerHTML = '';
  selectedFiles.length = 0;
  for (const file of fileInput.files) {
    selectedFiles.push(file);
    const item = document.createElement('div');
    item.className = 'preview-item';
    const img = document.createElement('img');
    img.src = URL.createObjectURL(file);
    const removeBtn = document.createElement('button');
    removeBtn.className = 'remove-preview';
    removeBtn.textContent = '×';
    removeBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      const idx = selectedFiles.indexOf(file);
      if (idx > -1) selectedFiles.splice(idx, 1);
      item.remove();
      if (selectedFiles.length === 0) fileInput.value = '';
    });
    item.appendChild(img);
    item.appendChild(removeBtn);
    previewGrid.appendChild(item);
  }
  refreshStream('video-capture');
});

document.getElementById('btn-upload').addEventListener('click', async () => {
  const category = document.getElementById('capture-category').value.trim();
  const log = document.getElementById('upload-log');
  if (!category) { log.textContent = 'Enter a category name first.'; log.className = 'log err'; return; }
  if (selectedFiles.length === 0) { log.textContent = 'Select at least one image.'; log.className = 'log err'; return; }

  log.textContent = `Uploading 0/${selectedFiles.length}...`;
  log.className = 'log';

  for (let i = 0; i < selectedFiles.length; i++) {
    try {
      const file = selectedFiles[i];
      const dataUrl = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = reject;
        reader.readAsDataURL(file);
      });
      const res = await fetch('/api/capture', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ category, image: dataUrl })
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Upload failed');
      log.textContent = `Uploaded ${i+1}/${selectedFiles.length} (${data.count} total for ${category})`;
      log.className = 'log ok';
      refreshStatus();
    } catch (e) {
      log.textContent = `Error on file ${i+1}: ${e.message}`;
      log.className = 'log err';
      break;
    }
  }

  previewGrid.innerHTML = '';
  selectedFiles.length = 0;
  fileInput.value = '';
  refreshStream('video-capture');
});
