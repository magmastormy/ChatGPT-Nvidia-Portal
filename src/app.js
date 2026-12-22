const statusText = document.getElementById('statusText');
const modelInput = document.getElementById('modelInput');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const errorBanner = document.getElementById('errorBanner');
const logContainer = document.getElementById('logContainer');
const modelList = document.getElementById('modelList');
const refreshModelsBtn = document.getElementById('refreshModelsBtn');
const defaultBtn = document.getElementById('defaultBtn');
const statusDot = document.querySelector('.status-dot');
const urlChip = document.getElementById('urlChip');
const logHint = document.getElementById('logHint');
const fastModeToggle = document.getElementById('fastModeToggle');
const tomlBanner = document.getElementById('tomlBanner');
const tomlPillBtn = document.getElementById('tomlPillBtn');
const tomlPillText = document.getElementById('tomlPillText');
const restoreOpenaiBtn = document.getElementById('restoreOpenaiBtn');
const filterAllBtn = document.getElementById('filterAllBtn');
const filterErrBtn = document.getElementById('filterErrBtn');
const errCountBadge = document.getElementById('errCountBadge');
const clearViewBtn = document.getElementById('clearViewBtn');

const BASE_URL = 'http://127.0.0.1:5800';
const tauriInvoke =
  window.__TAURI__ && window.__TAURI__.core && window.__TAURI__.core.invoke
    ? window.__TAURI__.core.invoke.bind(window.__TAURI__.core)
    : null;

let filterMode = 'all'; // 'all' | 'errors'
let clearedCount = 0;
let lastRenderedLogs = [];
let lastLogSignature = '';
let openaiOverrideActive = false;

function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.hidden = false;
}

function hideError() {
  errorBanner.hidden = true;
}

function formatTime(unixSecs) {
  const d = new Date(Number(unixSecs) * 1000);
  return d.toLocaleTimeString([], { hour12: false });
}

function formatDuration(ms) {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${ms}ms`;
}

function isErrorEntry(entry) {
  return Boolean(entry.error) || (entry.status >= 400);
}

function buildLogElement(entry) {
  const div = document.createElement('div');
  const errFlag = isErrorEntry(entry);
  div.className = errFlag ? 'log-entry is-error' : 'log-entry';

  const ts = entry.timestamp ? formatTime(entry.timestamp) : '';
  const path = entry.path || '';
  const status = entry.status || 0;
  const error = entry.error || '';
  const dur = entry.duration_ms > 0 ? formatDuration(entry.duration_ms) : '';
  const model = entry.model || '';
  const meta = [dur, model].filter(Boolean).join(' · ');

  const row = document.createElement('div');
  row.className = 'log-row';

  const tsSpan = document.createElement('span');
  tsSpan.className = 'ts';
  tsSpan.textContent = `[${ts}]`;

  const pathSpan = document.createElement('span');
  pathSpan.className = 'path';
  pathSpan.textContent = path;

  const statusSpan = document.createElement('span');
  if (error) {
    statusSpan.className = 'status err';
    statusSpan.textContent = status > 0 ? `${status} ERR` : 'ERROR';
  } else if (status >= 200 && status < 300) {
    statusSpan.className = 'status ok';
    statusSpan.textContent = String(status);
  } else if (status > 0) {
    statusSpan.className = 'status err';
    statusSpan.textContent = String(status);
  } else {
    statusSpan.className = 'status pending';
    statusSpan.textContent = '···';
  }

  row.appendChild(tsSpan);
  row.appendChild(pathSpan);
  row.appendChild(statusSpan);

  if (meta) {
    const metaSpan = document.createElement('span');
    metaSpan.className = 'meta';
    metaSpan.title = model;
    metaSpan.textContent = meta;
    row.appendChild(metaSpan);
  }

  div.appendChild(row);

  if (error) {
    const errBox = document.createElement('div');
    errBox.className = 'log-error-box';

    const errText = document.createElement('div');
    errText.className = 'error';
    errText.textContent = error;

    const copyBtn = document.createElement('button');
    copyBtn.className = 'copy-err-btn';
    copyBtn.textContent = 'Copy';
    copyBtn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(error);
        copyBtn.textContent = 'Copied';
        setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1200);
      } catch (_) {
        // ignore clipboard failure
      }
    });

    errBox.appendChild(errText);
    errBox.appendChild(copyBtn);
    div.appendChild(errBox);
  }

  return div;
}

function renderLogs(logs) {
  const visible = logs.slice(clearedCount);
  const errorEntries = visible.filter(isErrorEntry);

  if (errorEntries.length > 0) {
    errCountBadge.textContent = String(errorEntries.length);
    errCountBadge.hidden = false;
  } else {
    errCountBadge.hidden = true;
  }

  const filtered = filterMode === 'errors' ? errorEntries : visible;
  logHint.textContent = visible.length > 0 ? `${visible.length} entries` : '';

  const prevScrollTop = logContainer.scrollTop;
  logContainer.innerHTML = '';

  if (filtered.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'log-empty';
    empty.textContent =
      filterMode === 'errors'
        ? 'No errors recorded.'
        : 'Waiting for requests on http://127.0.0.1:5800/v1';
    logContainer.appendChild(empty);
    return;
  }

  const frag = document.createDocumentFragment();
  for (let i = filtered.length - 1; i >= 0; i--) {
    frag.appendChild(buildLogElement(filtered[i]));
  }
  logContainer.appendChild(frag);
  logContainer.scrollTop = prevScrollTop;
}

function stoppedUI() {
  statusText.textContent = 'Stopped';
  statusText.className = 'status-text stopped';
  statusDot.className = 'status-dot';
  startBtn.disabled = false;
  stopBtn.disabled = true;
}

function updateUI(status) {
  if (status.running) {
    statusText.textContent = 'Running';
    statusText.className = 'status-text running';
    statusDot.className = 'status-dot running';
    startBtn.disabled = true;
    stopBtn.disabled = false;
  } else {
    stoppedUI();
  }

  if (!status.api_key_configured) {
    showError('NVIDIA_API_KEY is not set. Set the environment variable and restart the app.');
  } else {
    hideError();
  }
}

function updateTomlUI(active) {
  openaiOverrideActive = Boolean(active);
  tomlBanner.hidden = !openaiOverrideActive;
  if (openaiOverrideActive) {
    tomlPillBtn.classList.add('active');
    tomlPillText.textContent = 'toml: Nvidia';
  } else {
    tomlPillBtn.classList.remove('active');
    tomlPillText.textContent = 'toml: OpenAI';
  }
}

async function fetchTomlOverride() {
  if (!tauriInvoke) return;
  try {
    const active = await tauriInvoke('get_openai_override_cmd');
    updateTomlUI(active);
  } catch (_) {
    // ignore
  }
}

async function toggleTomlOverride(nextEnabled) {
  if (!tauriInvoke) return;
  try {
    const active = await tauriInvoke('set_openai_override_cmd', { enabled: nextEnabled });
    updateTomlUI(active);
    hideError();
  } catch (e) {
    showError(typeof e === 'string' ? e : 'Failed to update .codex/config.toml');
  }
}

async function fetchStatus() {
  try {
    if (tauriInvoke) {
      const [running, apiKeyConfigured, model] = await Promise.all([
        tauriInvoke('get_status_cmd'),
        tauriInvoke('api_key_configured_cmd'),
        tauriInvoke('get_model_cmd'),
      ]);
      updateUI({ running, api_key_configured: apiKeyConfigured });
      if (document.activeElement !== modelInput) {
        modelInput.value = model;
      }
    } else {
      const res = await fetch(`${BASE_URL}/_gateway/status`);
      if (res.ok) {
        const status = await res.json();
        updateUI(status);
        if (document.activeElement !== modelInput) {
          modelInput.value = status.model;
        }
      } else {
        stoppedUI();
      }
    }
  } catch (_) {
    stoppedUI();
  }
}

async function fetchLogs() {
  try {
    let logs;
    if (tauriInvoke) {
      logs = await tauriInvoke('get_logs_cmd');
    } else {
      const res = await fetch(`${BASE_URL}/_gateway/logs`);
      if (!res.ok) return;
      logs = await res.json();
    }
    if (logs.length < clearedCount) {
      clearedCount = 0;
    }
    const signature = `${filterMode}|${clearedCount}|` + logs
      .map((e) => `${e.timestamp}|${e.path}|${e.status}|${e.duration_ms}|${e.error || ''}`)
      .join(';');
    if (signature !== lastLogSignature) {
      lastLogSignature = signature;
      lastRenderedLogs = logs;
      renderLogs(logs);
    }
  } catch (_) {
    // ignore
  }
}

async function setModel() {
  const model = modelInput.value.trim();
  if (!model) return;
  try {
    if (tauriInvoke) {
      await tauriInvoke('set_model_cmd', { model });
    } else {
      const res = await fetch(`${BASE_URL}/_gateway/model`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model }),
      });
      if (!res.ok) {
        showError('Failed to set model');
        return;
      }
    }
    hideError();
  } catch (e) {
    showError(typeof e === 'string' ? e : 'Failed to set model');
  }
}

async function stopServer() {
  try {
    if (tauriInvoke) {
      await tauriInvoke('stop_server_cmd');
    }
    hideError();
  } catch (e) {
    showError(typeof e === 'string' ? e : 'Failed to stop server');
  }
  fetchStatus();
}

async function startServer() {
  if (!tauriInvoke) {
    fetchStatus();
    return;
  }
  try {
    await tauriInvoke('start_server_cmd');
    hideError();
  } catch (e) {
    showError(typeof e === 'string' ? e : 'Failed to start server');
  }
  fetchStatus();
}

async function loadModels() {
  if (!tauriInvoke) return;
  refreshModelsBtn.disabled = true;
  try {
    const models = await tauriInvoke('list_models_cmd');
    modelList.innerHTML = '';
    for (const m of models) {
      const opt = document.createElement('option');
      opt.value = m;
      modelList.appendChild(opt);
    }
  } catch (_) {
    // List is a convenience; free-text entry still works.
  } finally {
    refreshModelsBtn.disabled = false;
  }
}

async function saveDefaultModel() {
  const model = modelInput.value.trim();
  if (!model) {
    showError('Enter a model ID first');
    return;
  }
  try {
    if (tauriInvoke) {
      await tauriInvoke('set_default_model_cmd', { model });
    } else {
      await fetch(`${BASE_URL}/_gateway/model`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model }),
      });
    }
    defaultBtn.textContent = 'Saved';
    setTimeout(() => { defaultBtn.textContent = 'Set default'; }, 1500);
    hideError();
  } catch (e) {
    showError(typeof e === 'string' ? e : 'Failed to save default model');
  }
}

async function copyEndpoint() {
  const text = `http://${urlChip.textContent.trim()}`;
  try {
    await navigator.clipboard.writeText(text);
    urlChip.textContent = 'copied';
    setTimeout(() => { urlChip.textContent = '127.0.0.1:5800/v1'; }, 1200);
  } catch (_) {
    const range = document.createRange();
    range.selectNodeContents(urlChip);
    const sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(range);
  }
}

async function setFastMode(enabled) {
  try {
    if (tauriInvoke) {
      await tauriInvoke('set_fast_mode_cmd', { enabled });
    }
    hideError();
  } catch (e) {
    showError(typeof e === 'string' ? e : 'Failed to set fast mode');
    fastModeToggle.checked = !enabled;
  }
}

async function loadFastMode() {
  if (!tauriInvoke) return;
  try {
    fastModeToggle.checked = await tauriInvoke('get_fast_mode_cmd');
  } catch (_) {
    // keep default (checked)
  }
}

function setFilterMode(mode) {
  filterMode = mode;
  filterAllBtn.classList.toggle('active', mode === 'all');
  filterErrBtn.classList.toggle('active', mode === 'errors');
  filterAllBtn.setAttribute('aria-selected', String(mode === 'all'));
  filterErrBtn.setAttribute('aria-selected', String(mode === 'errors'));
  lastLogSignature = '';
  renderLogs(lastRenderedLogs);
}

urlChip.addEventListener('click', copyEndpoint);
fastModeToggle.addEventListener('change', () => setFastMode(fastModeToggle.checked));
startBtn.addEventListener('click', startServer);
stopBtn.addEventListener('click', stopServer);
refreshModelsBtn.addEventListener('click', loadModels);
defaultBtn.addEventListener('click', saveDefaultModel);
modelInput.addEventListener('change', setModel);
modelInput.addEventListener('blur', setModel);
tomlPillBtn.addEventListener('click', () => toggleTomlOverride(!openaiOverrideActive));
restoreOpenaiBtn.addEventListener('click', () => toggleTomlOverride(false));
filterAllBtn.addEventListener('click', () => setFilterMode('all'));
filterErrBtn.addEventListener('click', () => setFilterMode('errors'));
clearViewBtn.addEventListener('click', () => {
  clearedCount = lastRenderedLogs.length;
  lastLogSignature = '';
  renderLogs(lastRenderedLogs);
});

// Initial load
loadModels();
loadFastMode();
fetchTomlOverride();
fetchStatus();
fetchLogs();
setInterval(() => {
  fetchStatus();
  fetchLogs();
  fetchTomlOverride();
}, 700);
