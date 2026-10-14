// ─── NeoSort ARM Control Dashboard ──────────────────────────────────────────
//
// Polls /api/arm/status every 2 s to keep the LED indicators and stats live.
// Start / Stop buttons POST to /api/arm/start and /api/arm/stop.
//

const ARM_POLL_INTERVAL_MS = 2000;

// ─── LED helpers ─────────────────────────────────────────────────────────────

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

// ─── Status polling ───────────────────────────────────────────────────────────

async function pollArmStatus() {
  try {
    const res  = await fetch('/api/arm/status');
    if (!res.ok) return;
    const data = await res.json();

    // Broker LED
    setLed(
      'led-broker', 'led-broker-text',
      data.broker_connected,
      data.broker_connected ? 'BROKER: CONNECTED' : 'BROKER: DISCONNECTED'
    );

    // Arm running LED
    setLed(
      'led-arm', 'led-arm-text',
      data.arm_running,
      data.arm_running ? 'ARM: RUNNING' : 'ARM: STOPPED'
    );

    // Stats
    const lastResult = document.getElementById('arm-last-result');
    const total      = document.getElementById('arm-total');
    if (lastResult) lastResult.textContent = data.last_result_sent || '—';
    if (total)      total.textContent      = data.total_classified ?? 0;

    // Show any bridge-level error
    if (data.error) {
      setLog('arm-control-log', `⚠ ${data.error}`, true);
    }
  } catch (_) {
    // Network error — leave LEDs as-is until next poll
  }
}

// ─── Start button ─────────────────────────────────────────────────────────────

document.getElementById('btn-arm-start')?.addEventListener('click', async () => {
  setLog('arm-control-log', 'Sending Start …');
  try {
    const res  = await fetch('/api/arm/start', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Failed to send Start');
    setLog('arm-control-log', '✓ Start sent — arm is now running');
    pollArmStatus();   // refresh LEDs immediately
  } catch (e) {
    setLog('arm-control-log', `✗ ${e.message}`, true);
  }
});

// ─── Stop button ──────────────────────────────────────────────────────────────

document.getElementById('btn-arm-stop')?.addEventListener('click', async () => {
  setLog('arm-control-log', 'Sending Stop …');
  try {
    const res  = await fetch('/api/arm/stop', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Failed to send Stop');
    setLog('arm-control-log', '✓ Stop sent — arm will halt after current move');
    pollArmStatus();   // refresh LEDs immediately
  } catch (e) {
    setLog('arm-control-log', `✗ ${e.message}`, true);
  }
});

// ─── Kick off polling ─────────────────────────────────────────────────────────

pollArmStatus();
setInterval(pollArmStatus, ARM_POLL_INTERVAL_MS);
