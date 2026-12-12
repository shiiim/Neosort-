// ─── NeoSort ARM Control Dashboard ──────────────────────────────────────────
//
// 1. Polls /api/arm/status every 2 s to keep LEDs and header stats live.
// 2. Polls /api/arm/last_classification every 700 ms to render the Inference
//    Telemetry card whenever the ARM (not the user) triggers a classification.
// 3. Start / Stop buttons POST to /api/arm/start and /api/arm/stop.
//

const ARM_POLL_INTERVAL_MS  = 2000;
const AUTO_POLL_INTERVAL_MS = 700;

// ─── LED / log helpers ────────────────────────────────────────────────────────

function setLed(ledId, textId, on, label) {
  const led  = document.getElementById(ledId);
  const text = document.getElementById(textId);
  if (!led || !text) return;
  led.classList.toggle('on',  on);
  led.classList.toggle('off', !on);
  text.textContent = label;
}

function setLog(id, msg, isError = false) {
  const el = document.getElementById(id);
  if (!el) return;
  el.textContent = msg;
  el.style.color = isError ? '#f55' : '';
}

function appendLog(id, msg, isError = false) {
  const el = document.getElementById(id);
  if (!el) return;
  const t = new Date().toLocaleTimeString();
  const line = `[${t}] ${msg}`;
  el.textContent = line + "\n" + (el.textContent || "");
  el.style.color = isError ? '#f55' : '';
  // Keep it short
  const lines = el.textContent.split("\n");
  if (lines.length > 40) el.textContent = lines.slice(0, 40).join("\n");
}

// ─── Poll /api/arm/status (LEDs + header stats) ───────────────────────────────

let _lastBrokerConnected = null;
let _lastArmConnected    = null;

async function pollArmStatus() {
  try {
    const res  = await fetch('/api/arm/status');
    if (!res.ok) throw new Error('Status unavailable');
    const data = await res.json();

    const brokerConnected = Boolean(data.broker_connected);
    const armConnected    = brokerConnected && Boolean(data.arm_connected);
    const running         = brokerConnected && Boolean(data.arm_running);

    setLed(
      'led-broker', 'led-broker-text',
      armConnected,
      armConnected ? 'ARM: CONNECTED' : 'ARM: DISCONNECTED'
    );

    setLed(
      'led-arm', 'led-arm-text',
      running,
      running ? 'SORTING: ACTIVE' : 'SORTING: STOPPED'
    );

    const lastResult = document.getElementById('arm-last-result');
    const total      = document.getElementById('arm-total');
    if (lastResult) lastResult.textContent = data.last_result_sent || '—';
    if (total)      total.textContent      = data.total_classified ?? 0;

    if (!brokerConnected) {
      setLog('arm-control-log', `⚠ ${data.error || 'MQTT broker is not connected.'}`, true);
    } else if (_lastBrokerConnected === false || (_lastArmConnected === false && armConnected)) {
      setLog('arm-control-log', armConnected ? '✓ Robotic arm is connected' : 'Waiting for robotic arm to connect …');
    } else if (data.error) {
      setLog('arm-control-log', `⚠ ${data.error}`, true);
    }

    _lastBrokerConnected = brokerConnected;
    _lastArmConnected    = armConnected;
  } catch (_) {
    setLed('led-broker', 'led-broker-text', false, 'ARM: DISCONNECTED');
    setLed('led-arm', 'led-arm-text', false, 'SORTING: STOPPED');
  }
}

// ─── Render an auto-classification into the Inference Telemetry card ──────────

function renderAutoClassification(c) {
  // Empty state → hide; readout → show
  const empty = document.getElementById('classify-empty');
  const readout = document.getElementById('classify-readout');
  if (empty) empty.style.display = 'none';
  if (readout) readout.style.display = 'block';

  // Source badge
  const src = document.getElementById('classify-source');
  if (src) {
    const t = new Date((c.timestamp || 0) * 1000).toLocaleTimeString();
    src.textContent = `CHECKED BY: Robotic Arm · ${t}`;
  }

  // Label
  const labelEl = document.getElementById('classify-label');
  if (labelEl) {
    labelEl.textContent = c.is_unknown ? 'Unknown' : c.label;
    labelEl.className = 'label ' + (c.is_unknown ? 'unknown' : 'known');
  }

  // Confidence gauge (matches classify.js formatting)
  const pct = (Number(c.confidence || 0) * 100).toFixed(0);
  const gauge = document.getElementById('classify-gauge');
  if (gauge) gauge.style.width = pct + '%';
  const confEl = document.getElementById('classify-conf');
  if (confEl) confEl.textContent = pct + '%';

  // Bin badge — mirrors classify.js identically
  let binEl = document.getElementById('classify-bin');
  if (!binEl && readout) {
    binEl = document.createElement('div');
    binEl.id = 'classify-bin';
    binEl.className = 'classify-bin-badge';
    readout.appendChild(binEl);
  }
  if (binEl) {
    if (c.bin_id && c.bin_id > 0) {
      binEl.textContent = `→ BIN ${c.bin_id}`;
      binEl.className = 'classify-bin-badge assigned';
    } else {
      binEl.textContent = c.is_unknown ? '→ REJECT (BIN 0)' : '→ NOT ASSIGNED';
      binEl.className = 'classify-bin-badge unassigned';
    }
  }

  // Snapshot
  if (c.image) {
    const wrap = document.getElementById('snapshot-wrap');
    const img  = document.getElementById('classify-snapshot');
    if (wrap) wrap.style.display = 'block';
    if (img)  img.src = c.image;
  }

  // Also drop a line in the arm-control log
  appendLog('arm-control-log',
    `Sent '${c.letter}' — ${c.is_unknown ? 'Unknown item' : c.label} (bin=${c.bin_id}, ${pct}% match)`);
}

// ─── Poll /api/arm/last_classification ────────────────────────────────────────

let _lastAutoSeq = 0;
let _lastAutoTs  = 0;

async function pollLastClassification() {
  try {
    const res = await fetch('/api/arm/last_classification');
    if (!res.ok) return;
    const c = await res.json();
    if (!c || !c.timestamp) return;         // nothing classified yet
    if (c.seq ? c.seq <= _lastAutoSeq : c.timestamp <= _lastAutoTs) return;
    _lastAutoSeq = c.seq || _lastAutoSeq;
    _lastAutoTs  = c.timestamp;
    renderAutoClassification(c);
  } catch (_) { /* ignore */ }
}

// ─── Start button ─────────────────────────────────────────────────────────────

document.getElementById('btn-arm-start')?.addEventListener('click', async () => {
  setLog('arm-control-log', 'Starting arm …');
  try {
    const res  = await fetch('/api/arm/start', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Could not start arm');
    setLog('arm-control-log', '✓ Arm started — automatic sorting is active');
    pollArmStatus();
  } catch (e) {
    setLog('arm-control-log', `✗ ${e.message}`, true);
  }
});

// ─── Stop button ──────────────────────────────────────────────────────────────

document.getElementById('btn-arm-stop')?.addEventListener('click', async () => {
  setLog('arm-control-log', 'Stopping arm …');
  try {
    const res  = await fetch('/api/arm/stop', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Could not stop arm');
    setLog('arm-control-log', '✓ Arm stopping after current item');
    pollArmStatus();
  } catch (e) {
    setLog('arm-control-log', `✗ ${e.message}`, true);
  }
});

// ─── Kick off polling ─────────────────────────────────────────────────────────

pollArmStatus();
pollLastClassification();
setInterval(pollArmStatus,           ARM_POLL_INTERVAL_MS);
setInterval(pollLastClassification,  AUTO_POLL_INTERVAL_MS);