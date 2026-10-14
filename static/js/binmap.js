// ─── Bin Map UI ──────────────────────────────────────────────────────────────
// State
let _binMapState = { map: {}, num_bins: 5 };
let _allCategories = {};   // { category: imageCount } from /api/status

// ─── Load current state from server ──────────────────────────────────────────
async function loadBinMap() {
  try {
    const [binRes, statusRes] = await Promise.all([
      fetch('/api/bin_map'),
      fetch('/api/status')
    ]);
    const binData = await binRes.json();
    const statusData = await statusRes.json();

    _binMapState = binData;
    _allCategories = statusData.dataset_categories || {};

    document.getElementById('bin-count-input').value = _binMapState.num_bins;
    renderBinAssignmentTable();
  } catch (e) {
    console.warn('Failed to load bin map:', e);
  }
}

// ─── Render the assignment table ──────────────────────────────────────────────
function renderBinAssignmentTable() {
  const wrap = document.getElementById('bin-assignment-wrap');
  const categories = Object.keys(_allCategories);
  const numBins = parseInt(document.getElementById('bin-count-input').value) || _binMapState.num_bins;

  // Build bin option elements for a given current selection
  function binOptions(currentBin) {
    return Array.from({ length: numBins }, (_, i) => i + 1)
      .map(n => `<option value="${n}" ${currentBin === n ? 'selected' : ''}>Bin ${n}</option>`)
      .join('');
  }

  // ── Fixed Bin 0 row for Unknown objects (always at top, non-editable) ───────
  const unknownRow = `
    <tr class="bin-row-unknown">
      <td><span class="unknown-badge">Unknown</span></td>
      <td class="num">—</td>
      <td>
        <span class="bin-fixed-badge">Bin 0 · Reject</span>
      </td>
    </tr>
  `;

  // ── Category rows with dropdowns ─────────────────────────────────────────────
  const categoryRows = categories.length === 0
    ? `<tr><td colspan="3" style="text-align:center;padding:16px;">
         <span style="color:var(--text-dim);font-size:13px;">No categories yet — go to 01 · CAPTURE first.</span>
       </td></tr>`
    : categories.map(cat => {
        const currentBin = _binMapState.map[cat] || '';   // int or ''
        return `
          <tr>
            <td>${cat}</td>
            <td class="num">${_allCategories[cat]}</td>
            <td>
              <select class="bin-select" data-category="${cat}">
                <option value="" ${currentBin === '' ? 'selected' : ''}>— unassigned —</option>
                ${binOptions(currentBin)}
              </select>
            </td>
          </tr>
        `;
      }).join('');

  wrap.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Category</th>
          <th class="num">Images</th>
          <th>Assigned Bin</th>
        </tr>
      </thead>
      <tbody>
        ${unknownRow}
        ${categoryRows}
      </tbody>
    </table>
  `;
}

// ─── Apply new bin count ──────────────────────────────────────────────────────
document.getElementById('btn-apply-bins').addEventListener('click', () => {
  renderBinAssignmentTable();
});

// ─── Save bin map ─────────────────────────────────────────────────────────────
document.getElementById('btn-save-bin-map').addEventListener('click', async () => {
  const log = document.getElementById('bin-map-log');
  const numBins = parseInt(document.getElementById('bin-count-input').value);

  if (isNaN(numBins) || numBins < 1) {
    log.textContent = 'Number of bins must be at least 1.';
    log.className = 'log err';
    return;
  }

  // Collect all dropdown values (skip unassigned ones)
  const mapping = {};
  document.querySelectorAll('.bin-select').forEach(sel => {
    const cat = sel.dataset.category;
    const val = sel.value;
    if (val !== '') mapping[cat] = parseInt(val);
  });

  try {
    const res = await fetch('/api/bin_map', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mapping, num_bins: numBins })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Save failed');

    _binMapState = { map: mapping, num_bins: numBins };
    const assigned = Object.keys(mapping).length;
    const unassigned = Object.keys(_allCategories).length - assigned;
    log.textContent = `Saved — ${assigned} assigned, ${unassigned} unassigned, Unknown → Bin 0.`;
    log.className = 'log ok';
  } catch (e) {
    log.textContent = 'Error: ' + e.message;
    log.className = 'log err';
  }
});

// ─── Reload when Bins tab becomes active ─────────────────────────────────────
document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    if (btn.dataset.tab === 'bins') loadBinMap();
  });
});

// Initial load
loadBinMap();
