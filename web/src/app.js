import { MODA_MODEL_KEY } from './moda_contract.mjs';
import { isFreshThumbnailCache, buildVersionedPreviewUrl } from './result_thumbnail_cache.mjs';
import { formatApiErrorDetail } from './api_error.mjs';
import { createModelEmbeddings } from './embedding_payload.mjs';
import {
  getTelegramScanModelPolicy,
  shouldPreserveExistingEnrichment,
  getTelegramScanPageLimit,
  getTelegramScanProgressPercent,
} from './telegram_scan_policy.mjs';
import { AnalysisCancelledError, throwIfCancelled } from './analysis_cancel.mjs';
import {
  getReferenceAnalysisTargets,
  isReferenceAnalysisActive,
  isStaleReferenceAnalysis,
} from './reference_analysis_state.mjs';

// Model runtimes are split into lazy chunks. The mobile control client never
// imports ONNX Runtime or Transformers.js; only the laptop host asks for these.
const lazyModules = new Map();

function loadLazyModule(key, loader) {
  if (!lazyModules.has(key)) {
    const promise = loader().catch((error) => {
      lazyModules.delete(key);
      throw error;
    });
    lazyModules.set(key, promise);
  }
  return lazyModules.get(key);
}

const fashionClipModule = () => loadLazyModule(
  'fashionclip',
  () => import('./inference_fashionclip.js'),
);
const modaModule = () => loadLazyModule(
  'moda',
  () => import('./inference_moda.js'),
);
const safetyModule = () => loadLazyModule(
  'safety',
  () => import('./inference_image_safety.js'),
);
const analysisModule = () => loadLazyModule(
  'analysis',
  () => import('./image_analysis.js'),
);


const telegramRuntimeModule = () => loadLazyModule(
  'telegram-runtime',
  async () => {
    const [client, sessions, transport] = await Promise.all([
      import('teleproto'),
      import('teleproto/sessions'),
      import('./telegram_transport.js'),
    ]);
    return {
      TelegramClient: client.TelegramClient,
      StringSession: sessions.StringSession,
      DiagnosticWebSocketTransport: transport.DiagnosticWebSocketTransport,
    };
  },
);
const qrCodeModule = () => loadLazyModule('qr-code', () => import('qrcode'));

async function embedFashionImage(...args) {
  return (await fashionClipModule()).embedFashionImage(...args);
}
async function getFashionClipRuntimeStatus(...args) {
  return (await fashionClipModule()).getFashionClipRuntimeStatus(...args);
}
async function releaseFashionClip(...args) {
  return (await fashionClipModule()).releaseFashionClip(...args);
}
async function checkModaModel(...args) {
  return (await modaModule()).checkModaModel(...args);
}
async function embedModaImage(...args) {
  return (await modaModule()).embedModaImage(...args);
}
async function getModaRuntimeStatus(...args) {
  return (await modaModule()).getModaRuntimeStatus(...args);
}
async function hasModaBundle(...args) {
  return (await modaModule()).hasModaBundle(...args);
}
async function importModaBundle(...args) {
  return (await modaModule()).importModaBundle(...args);
}
async function importModaBundleFromUrls(...args) {
  return (await modaModule()).importModaBundleFromUrls(...args);
}
async function releaseModaModel(...args) {
  return (await modaModule()).releaseModaModel(...args);
}
async function analyzeImageSafety(...args) {
  return (await safetyModule()).analyzeImageSafety(...args);
}
async function getImageSafetyRuntimeStatus(...args) {
  return (await safetyModule()).getImageSafetyRuntimeStatus(...args);
}
async function checkImageSafetyModel(...args) {
  return (await safetyModule()).checkImageSafetyModel(...args);
}
async function hasImageSafetyBundle(...args) {
  return (await safetyModule()).hasImageSafetyBundle(...args);
}
async function loadImageSafetyModel(...args) {
  return (await safetyModule()).loadImageSafetyModel(...args);
}
async function releaseImageSafetyModel(...args) {
  return (await safetyModule()).releaseImageSafetyModel(...args);
}
async function analyzeFashionImage(...args) {
  return (await analysisModule()).analyzeFashionImage(...args);
}
async function getAnalysisRuntimeStatus(...args) {
  return (await analysisModule()).getAnalysisRuntimeStatus(...args);
}
async function getAnalysisResourceStatus(...args) {
  return (await analysisModule()).getAnalysisResourceStatus(...args);
}
async function releaseAnalysisModels(...args) {
  return (await analysisModule()).releaseAnalysisModels(...args);
}
import { decryptVault, encryptVault, localStore } from './local_store.js';
import { bytesToBase64Url, describeTelegramError, formatQrExpiry } from './telegram_diagnostics.mjs';
import {
  FASHIONCLIP_MANIFEST_PATH,
  FASHIONCLIP_MODEL_CACHE,
  FASHIONCLIP_MODEL_PATH,
  createLegacyFashionClipManifest,
  createPinnedFashionClipManifest,
  resolveFashionClipArtifact,
  pinnedFashionClipUrl,
  readCachedFashionClipManifest,
  validateFashionClipManifest,
  writeCachedFashionClipManifest,
} from './fashionclip_versioning.mjs';


const $ = (id) => document.getElementById(id);
const state = {
  client: null,
  apiId: null,
  apiHash: null,
  telegramUser: null,
  dialogs: [],
  selectedChats: new Set(),
  references: [],
  referenceAnalysisRunning: false,
  referenceAnalysisStopRequested: false,
  referenceAnalysisAutoPaused: false,
  activeReferenceAnalysisId: null,
  results: [],
  reviewCandidates: [],
  reviewSessionPayload: null,
  reviewSessionId: null,
  reviewPoolSha256: null,
  blindReviewMode: false,
  blindReferenceObjectUrl: null,
  blindReviewOrder: [],
  blindReviewedCandidateIds: new Set(),
  searchDiagnostics: null,
  activeJobId: null,
  pauseRequested: false,
  currentMode: 'same_outfit',
  comparisonMode: false,
  modaAvailable: false,
  modaReady: false,
  modelStartupCheckRunning: false,
  safetyAvailable: false,
  safetyReady: false,
  hostToken: null,
  hostTimersStarted: false,
  hostStopping: false,
  hostPollInFlight: false,
  workerBusy: false,
  hostHeartbeatTimer: null,
  hostPollTimer: null,
  hostStatusTimer: null,
  referencePollBusy: false,
  editingReferenceId: null,
};

function notify(message, type = '') {
  const box = $('notice');
  if (box) {
    box.textContent = message;
    box.className = `notice ${type}`.trim();
    box.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  } else {
    console[type === 'error' ? 'error' : 'log'](message);
  }
}

function setConnection(online, label) {
  const pill = $('connection-state');
  pill.classList.toggle('online', Boolean(online));
  pill.classList.toggle('offline', !online);
  pill.querySelector('b').textContent = label;
}

async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  let body = options.body;
  if (body && typeof body !== 'string' && !(body instanceof FormData)) {
    body = JSON.stringify(body);
    headers['Content-Type'] = 'application/json';
  }
  if (state.hostToken) headers['X-Host-Token'] = state.hostToken;
  const response = await fetch(path, {
    credentials: 'same-origin',
    cache: 'no-store',
    ...options,
    headers,
    body,
  });
  let data = {};
  try { data = await response.json(); } catch { /* non-JSON response */ }
  if (!response.ok) {
    const detail = formatApiErrorDetail(data?.detail ?? data?.message);
    throw new Error(detail || ('HTTP ' + response.status));
  }
  return data;
}

function busy(button, value, text = 'جارٍ التنفيذ…') {
  if (!button) return;
  if (value) {
    button.dataset.previousText = button.textContent;
    button.textContent = text;
    button.disabled = true;
  } else {
    button.textContent = button.dataset.previousText || button.textContent;
    button.disabled = false;
  }
}

function askUser(title, message, label, type = 'password') {
  return new Promise((resolve) => {
    const dialog = $('input-dialog');
    const form = dialog.querySelector('form');
    const input = $('dialog-input');
    $('dialog-title').textContent = title;
    $('dialog-message').textContent = message;
    $('dialog-label').textContent = label;
    input.type = type;
    input.value = '';
    const onClose = () => {
      dialog.removeEventListener('close', onClose);
      resolve(dialog.returnValue === 'confirm' ? input.value : null);
    };
    dialog.addEventListener('close', onClose, { once: true });
    form.onsubmit = (event) => {
      event.preventDefault();
      if (!input.value.trim()) return;
      dialog.close('confirm');
    };
    $('dialog-cancel').onclick = (event) => {
      event.preventDefault();
      dialog.close('cancel');
    };
    $('dialog-confirm').onclick = (event) => {
      event.preventDefault();
      if (input.value.trim()) dialog.close('confirm');
    };
    dialog.showModal();
    input.focus();
  });
}


function createLaptopHostToken() {
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  return Array.from(bytes, (value) => value.toString(16).padStart(2, '0')).join('');
}

async function hostApi(path, options = {}) {
  if (!state.hostToken) throw new Error('اللابتوب غير مسجل كجهاز معالجة.');
  return api(path, {
    ...options,
    headers: { ...(options.headers || {}), 'X-Host-Token': state.hostToken },
  });
}

async function refreshHostStatus() {
  const pill = $('host-state');
  if (!pill) return;
  try {
    const result = await api('/api/host/status');
    const online = Boolean(result.online);
    pill.classList.toggle('online', online);
    pill.classList.toggle('offline', !online);
    pill.querySelector('b').textContent = online
      ? 'اللابتوب متصل وجاهز'
      : (result.registered ? 'اللابتوب غير متصل' : 'لم يتم تسجيل اللابتوب');
  } catch (error) {
    pill.classList.remove('online');
    pill.classList.add('offline');
    pill.querySelector('b').textContent = 'تعذر فحص اللابتوب';
  }
}

async function processPendingReferenceAnalyses() {
  if (state.referenceAnalysisRunning || state.referenceAnalysisAutoPaused || state.referencePollBusy || isMobileAnalysisDevice()) return;
  state.referencePollBusy = true;
  try {
    const result = await api('/api/references');
    const items = result.items || [];
    for (const item of items.filter(isStaleReferenceAnalysis)) {
      try {
        await api('/api/references/' + encodeURIComponent(item.id) + '/analysis', {
          method: 'PATCH', body: { status: 'pending', error: null },
        });
        item.analysis_status = 'pending';
        item.analysis_error = null;
      } catch (error) {
        console.warn('Could not requeue stale reference analysis', item.id, error);
      }
    }
    if (!items.some((item) => item.analysis_status === 'pending')) return;
    state.references = items.map((item) => ({ ...item, analysis: null, embedding: null }));
    renderReferences();
    await analyzeReferences(null, true);
  } finally {
    state.referencePollBusy = false;
  }
}

async function pollLaptopQueue() {
  if (!state.hostToken || state.workerBusy || state.referenceAnalysisRunning
      || state.referencePollBusy || state.modelStartupCheckRunning || state.hostStopping
      || state.hostPollInFlight) return;
  state.hostPollInFlight = true;
  try {
    await processPendingReferenceAnalyses();
    if (state.hostStopping) return;
    if (!state.client || !(await state.client.checkAuthorization().catch(() => false))) return;
    const response = await hostApi('/api/host/next-job');
    if (!response.job) return;
    const jobId = response.job.id;
    state.activeJobId = jobId;
    await localStore.putState('active-job', jobId);
    state.modaReady = state.modaAvailable ? await checkModaModel() : false;
    state.safetyReady = state.safetyAvailable ? await checkImageSafetyModel() : false;
    if (state.modaAvailable && !state.modaReady) {
      notify('تعذر تحميل MODA من التخزين المحلي؛ سيتم تنفيذ المهمة باستخدام FashionCLIP فقط.', 'error');
    }
    notify('استلم اللابتوب مهمة جديدة من الهاتف وبدأ تنفيذها.', 'success');
    await scanJob(jobId);
  } catch (error) {
    console.warn('Laptop processing queue poll failed', error);
  } finally {
    state.hostPollInFlight = false;
  }
}

async function startLaptopHost() {
  if (isMobileAnalysisDevice() || state.hostTimersStarted) return;
  let token = await localStore.getState('processing-host-token');
  if (typeof token !== 'string' || token.length < 40) token = createLaptopHostToken();
  await api('/api/host/register', {
    method: 'POST',
    body: { token, host_label: 'Windows laptop' },
  });
  await localStore.putState('processing-host-token', token);
  state.hostToken = token;
  state.hostTimersStarted = true;
  try {
    const persistent = await navigator.storage?.persist?.();
    if (persistent === false) {
      notify('المتصفح لم يمنح التخزين الدائم. ملفات النماذج تبقى داخل ملف اللابتوب على G:، لكن لا تمسح بيانات الموقع.', 'error');
    }
    const fashionClipReady = await checkModel();
    if (!fashionClipReady) await downloadFashionClipModel();
  } catch (error) {
    console.error('Persistent FashionCLIP preparation failed', error);
    notify('تعذر تجهيز FashionCLIP محليًا: ' + error.message, 'error');
  }
  try {
    const safetyReady = await hasImageSafetyBundle();
    if (!safetyReady) {
      const loaded = await loadImageSafetyModel();
      state.safetyAvailable = true;
      state.safetyReady = true;
      const status = $('safety-status');
      if (status) status.textContent = 'جاهز ومحفوظ على اللابتوب · ' + (loaded.bytes / 1024 / 1024).toFixed(1) + 'MB';
    } else {
      state.safetyAvailable = true;
    }
  } catch (error) {
    state.safetyAvailable = false;
    state.safetyReady = false;
    console.warn('Optional image-safety model could not be prepared', error);
  }
  const heartbeat = async () => {
    try {
      await hostApi('/api/host/heartbeat', {
        method: 'POST',
        body: { active_job_id: state.activeJobId || null },
      });
      if (state.activeJobId && state.workerBusy) {
        const active = await api(`/api/jobs/${state.activeJobId}`);
        if (active.job.pause_requested || active.job.status === 'cancelled') {
          state.pauseRequested = true;
        }
      }
    } catch (error) {
      console.warn('Laptop host heartbeat failed', error);
    }
    await refreshHostStatus();
  };
  await heartbeat();
  state.hostHeartbeatTimer = window.setInterval(heartbeat, 3000);
  state.hostPollTimer = window.setInterval(pollLaptopQueue, 4000);
  notify('تم تسجيل هذا اللابتوب كجهاز المعالجة الوحيد. يمكن للهاتف إرسال المهام إليه.', 'success');
}

async function monitorQueuedJob(jobId) {
  const wait = (milliseconds) => new Promise((resolve) => window.setTimeout(resolve, milliseconds));
  while (state.activeJobId === jobId) {
    const response = await api(`/api/jobs/${jobId}`);
    const job = response.job;
    const counts = { scanned: 0, images: 0, indexed: 0, skipped: 0 };
    for (const chat of job.chats || []) {
      counts.scanned += Number(chat.scanned_count || 0);
      counts.images += Number(chat.image_count || 0);
      counts.indexed += Number(chat.indexed_count || 0);
      counts.skipped += Number(chat.skipped_count || 0);
    }
    updateScanProgress(counts, 'اللابتوب', null);
    const labels = {
      queued: 'في انتظار اتصال اللابتوب',
      running: 'اللابتوب ينفذ التحليل',
      paused: 'توقفت المهمة مؤقتًا',
      completed: 'اكتملت المهمة',
      failed: 'فشلت المهمة',
      cancelled: 'ألغيت المهمة',
    };
    $('scan-label').textContent = job.pause_requested && job.status === 'running'
      ? 'تم طلب الإيقاف — ينتظر اللابتوب إنهاء الدفعة وحفظ نقطة الاستئناف'
      : (labels[job.status] || job.status);
    if (['paused', 'completed', 'failed', 'cancelled'].includes(job.status)) {
      if (job.status === 'completed') {
        $('scan-percent').textContent = '100%';
        $('scan-bar').style.width = '100%';
        await localStore.deleteState('active-job');
        state.activeJobId = null;
        notify(`اكتمل الفحص على اللابتوب. تمت فهرسة ${counts.indexed} صورة.`, 'success');
      } else if (job.status === 'paused') {
        $('resume-scan').classList.remove('hidden');
      } else {
        await localStore.deleteState('active-job');
        state.activeJobId = null;
        notify(job.status === 'failed' ? 'فشلت المهمة على اللابتوب. راجع سجل التنفيذ ثم أنشئ مهمة جديدة.' : 'تم إلغاء المهمة.', 'error');
      }
      return;
    }
    await refreshHostStatus();
    await wait(3000);
  }
}

function showTab(name) {
  document.querySelectorAll('.tab').forEach((tab) => tab.classList.toggle('active', tab.dataset.tab === name));
  document.querySelectorAll('.tab-panel').forEach((panel) => panel.classList.toggle('hidden', panel.id !== `tab-${name}`));
}

async function sha256(blob) {
  const digest = await crypto.subtle.digest('SHA-256', await blob.arrayBuffer());
  return Array.from(new Uint8Array(digest), (value) => value.toString(16).padStart(2, '0')).join('');
}

async function makeThumbnail(blob, maxWidth = 320, maxHeight = 420) {
  const bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  try {
    let scale = Math.min(1, maxWidth / bitmap.width, maxHeight / bitmap.height);
    for (let attempt = 0; attempt < 5; attempt += 1) {
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(bitmap.width * scale));
      canvas.height = Math.max(1, Math.round(bitmap.height * scale));
      const context = canvas.getContext('2d');
      if (!context) throw new Error('Canvas context unavailable');
      context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      const quality = [0.72, 0.60, 0.50, 0.42, 0.35][attempt];
      const preview = await new Promise((resolve, reject) => {
        canvas.toBlob((value) => value ? resolve(value) : reject(new Error('Thumbnail encode failed')), 'image/jpeg', quality);
      });
      if (preview.size <= 256 * 1024) return preview;
      scale *= 0.85;
    }
    throw new Error('تعذر ضغط معاينة الصورة إلى أقل من 256KB');
  } finally { bitmap.close?.(); }
}

function fileAsBlob(file) {
  return new Blob([file], { type: file.type || 'image/jpeg' });
}

async function persistTelegramVault() {
  if (!state.client || !state.apiId || !state.apiHash) return;
  const session = state.client.session.save();
  await encryptVault({
    apiId: Number(state.apiId),
    apiHash: state.apiHash,
    session,
    telegramUser: state.telegramUser,
    savedAt: new Date().toISOString(),
  });
}

const connectDiag = [];
function diagLog(message) {
  const stamp = new Date().toISOString().slice(11, 19);
  connectDiag.push(`${stamp} ${message}`);
  while (connectDiag.length > 28) connectDiag.shift();
  const button = document.getElementById('qr-button');
  if (!button || !button.parentElement) return;
  let box = document.getElementById('connect-diag');
  if (!box) {
    box = document.createElement('pre');
    box.id = 'connect-diag';
    box.setAttribute('dir', 'ltr');
    box.style.cssText = 'font-size:11px;white-space:pre-wrap;word-break:break-all;opacity:.85;margin:10px 0 0;text-align:left;';
    button.parentElement.append(box);
  }
  box.textContent = connectDiag.join('\n');
}

function installSocketDiagnostics() {
  if (window.__tvsSocketHooked || typeof window.WebSocket !== 'function') return;
  window.__tvsSocketHooked = true;
  const Native = window.WebSocket;
  const Wrapped = function (url, protocols) {
    const host = String(url).replace(/^wss?:\/\//, '').split('/')[0];
    diagLog(`WS open? ${host}`);
    const socket = protocols === undefined ? new Native(url) : new Native(url, protocols);
    socket.addEventListener('open', () => diagLog(`WS opened ${host}`));
    socket.addEventListener('error', () => diagLog(`WS error ${host}`));
    socket.addEventListener('close', (event) => diagLog(`WS closed code=${event.code} ${host}`));
    return socket;
  };
  Wrapped.prototype = Native.prototype;
  for (const key of ['CONNECTING', 'OPEN', 'CLOSING', 'CLOSED']) Wrapped[key] = Native[key];
  window.WebSocket = Wrapped;
}

async function buildClient(apiId, apiHash, session = '') {
  const id = Number(apiId);
  if (!Number.isInteger(id) || id <= 0 || !apiHash || apiHash.length < 20) {
    throw new Error('أدخل Telegram API ID وAPI HASH الصحيحين من my.telegram.org');
  }
  const { TelegramClient, StringSession, DiagnosticWebSocketTransport } = await telegramRuntimeModule();
  const client = new TelegramClient(new StringSession(session), id, apiHash, {
    connectionRetries: 5,
    requestRetries: 2,
    timeout: 20,
    transport: new DiagnosticWebSocketTransport(),
    autoReconnect: true,
    reconnectRetries: 5,
  });
  await client.connect();
  return client;
}

async function hydrateTelegramClient(vault) {
  if (!vault?.session || !vault.apiId || !vault.apiHash) return false;
  const client = await buildClient(vault.apiId, vault.apiHash, vault.session);
  const authorized = await client.checkAuthorization();
  if (!authorized) {
    await client.disconnect();
    await encryptVault({ apiId: vault.apiId, apiHash: vault.apiHash, session: '', telegramUser: null });
    throw new Error('جلسة Telegram المحفوظة لم تعد صالحة. أنشئ QR جديدًا.');
  }
  state.client = client;
  state.apiId = vault.apiId;
  state.apiHash = vault.apiHash;
  state.telegramUser = await client.getMe();
  await persistTelegramVault();
  renderConnected();
  await loadDialogs();
  return true;
}

function renderConnected() {
  const user = state.telegramUser;
  const displayName = [user?.firstName, user?.lastName].filter(Boolean).join(' ') || user?.username || 'Telegram متصل';
  $('telegram-setup').classList.add('hidden');
  $('telegram-connected').classList.remove('hidden');
  $('tg-name').textContent = displayName;
  $('tg-user').textContent = user?.username ? `@${user.username} · ID ${user.id}` : `ID ${user?.id ?? ''}`;
  $('tg-badge').textContent = 'مصرّح';
  $('tg-badge').className = 'badge success';
  setConnection(true, 'Telegram متصل');
}

function renderDisconnected() {
  $('telegram-setup').classList.remove('hidden');
  $('telegram-connected').classList.add('hidden');
  $('tg-badge').textContent = 'غير مسجل';
  $('tg-badge').className = 'badge neutral';
  setConnection(false, 'غير متصل');
}

async function startQrLogin() {
  const button = $('qr-button');
  busy(button, true, 'جارٍ إنشاء اتصال…');
  let qrReceived = false;

  try {
    const apiId = $('api-id').value.trim();
    const apiHash = $('api-hash').value.trim();
    const client = await buildClient(apiId, apiHash, '');
    state.client = client;
    state.apiId = Number(apiId);
    state.apiHash = apiHash;
    // Save valid API credentials before QR approval. A refresh during login
    // must not force the user to re-enter these values.
    await encryptVault({
      apiId: state.apiId,
      apiHash: state.apiHash,
      session: '',
      telegramUser: null,
      savedAt: new Date().toISOString(),
    });

    // Do not tell the user to scan until Telegram has actually returned a token.
    $('qr-area').classList.remove('hidden');
    const canvas = $('qr-canvas');
    const context = canvas.getContext('2d');
    context?.clearRect(0, 0, canvas.width, canvas.height);
    $('qr-status').textContent = 'اتصل التطبيق بتليجرام. جارٍ طلب رمز تسجيل الدخول…';

    if (typeof client.onError === 'function') {
      client.onError((error) => {
        console.error('[TG_CLIENT_ERROR]', describeTelegramError(error));
      });
    }

    const qrModule = await qrCodeModule();
    const QRCode = qrModule.default || qrModule;
    const user = await client.signInUserWithQrCode(
      { apiId: Number(apiId), apiHash },
      {
        qrCode: async (code) => {
          try {
            const token = bytesToBase64Url(code?.token);
            const loginUrl = `tg://login?token=${token}`;
            await QRCode.toCanvas(canvas, loginUrl, {
              width: 224, margin: 1, color: { dark: '#101827', light: '#ffffff' },
            });
            qrReceived = true;
            const expiry = formatQrExpiry(code.expires);
            $('qr-status').textContent = [
              'امسح الرمز من Telegram: Settings → Devices → Link Desktop Device',
              expiry,
              'سيتم تحديث الرمز تلقائيًا عند اقتراب انتهاء صلاحيته.',
            ].filter(Boolean).join(' ');
            busy(button, true, 'بانتظار الموافقة…');
            console.info('[TG_QR_RECEIVED]', {
              tokenBytes: code.token.byteLength ?? code.token.length,
              expiresAt: Number(code.expires) || null,
            });
          } catch (error) {
            console.error('[TG_QR_RENDER_ERROR]', describeTelegramError(error));
            $('qr-status').textContent = `وصل رمز Telegram لكن تعذر عرضه: ${describeTelegramError(error).message}`;
            throw error;
          }
        },
        password: async (hint) => {
          $('qr-status').textContent = hint
            ? `أدخل كلمة مرور التحقق بخطوتين · التلميح: ${hint}`
            : 'أدخل كلمة مرور التحقق بخطوتين';
          const value = await askUser('تحقق بخطوتين', 'Telegram يطلب كلمة مرور التحقق الإضافية.', 'كلمة مرور 2FA');
          if (value === null) throw new Error('ألغيت إدخال كلمة مرور التحقق بخطوتين');
          return value;
        },
        onError: async (error) => {
          const details = describeTelegramError(error);
          console.error('[TG_QR_AUTH_ERROR]', details);
          $('qr-status').textContent = `فشل التحقق من Telegram: ${details.errorMessage || details.message}`;
          notify(`Telegram: ${details.errorMessage || details.message}`, 'error');
          return true;
        },
      },
    );

    state.telegramUser = user || await client.getMe();
    await persistTelegramVault();
    renderConnected();
    $('qr-area').classList.add('hidden');
    notify('تم تسجيل Telegram وحفظ الجلسة محليًا بصورة مشفّرة.', 'success');
    await loadDialogs();
  } catch (error) {
    const details = describeTelegramError(error);
    console.error('[TG_QR_LOGIN_FAILED]', details);

    const activeClient = state.client;
    const authorized = activeClient
      ? await activeClient.checkAuthorization().catch(() => false)
      : false;

    if (activeClient && !authorized) {
      console.info('[TG_LOGIN_CLEANUP]', { reason: 'login failed; client is not authorized' });
      await activeClient.disconnect().catch((disconnectError) => {
        console.error('[TG_DISCONNECT_ERROR]', describeTelegramError(disconnectError));
      });
      state.client = null;
    }

    $('qr-area').classList.remove('hidden');
    $('qr-status').textContent = qrReceived
      ? `تعذر إكمال تسجيل الدخول بعد عرض الرمز: ${details.errorMessage || details.message}`
      : `لم يصل رمز QR من Telegram: ${details.errorMessage || details.message}. راجع [TG_WS_CLOSE] في سجل Console لمعرفة سبب إغلاق الاتصال.`;
    notify(`تعذر تسجيل الدخول عبر QR: ${details.errorMessage || details.message}`, 'error');
  } finally {
    busy(button, false);
  }
}

function isGroupOrChannel(dialog) {
  const entity = dialog.entity;
  const className = entity?.className || '';
  if (className === 'Chat') return 'group';
  if (className === 'Channel') return entity.broadcast ? 'channel' : 'group';
  if (dialog.isGroup) return 'group';
  if (dialog.isChannel) return entity?.broadcast ? 'channel' : 'group';
  return null;
}

async function loadDialogs() {
  if (!state.client) throw new Error('اتصل بـTelegram أولًا');
  const items = [];
  for await (const dialog of state.client.iterDialogs({ limit: 1000 })) {
    const kind = isGroupOrChannel(dialog);
    if (!kind) continue;
    const chatId = String(dialog.id);
    const numericId = Number(chatId);
    if (!Number.isSafeInteger(numericId) || numericId === 0) continue;
    items.push({
      id: chatId,
      title: dialog.title || dialog.name || chatId,
      kind,
      username: dialog.entity?.username || null,
      entityClass: dialog.entity?.className || '',
    });
  }
  state.dialogs = items;
  await api('/api/telegram/dialogs', {
    method: 'PUT',
    body: { items: items.map(({ id, title, kind, username, entityClass }) => ({
      id: Number(id), title, kind, username, entityClass,
    })) },
  });
  renderChats();
  $('group-count').textContent = String(items.filter((item) => item.kind === 'group').length);
  $('channel-count').textContent = String(items.filter((item) => item.kind === 'channel').length);
  $('chat-count').textContent = String(items.length);
  await localStore.putState('dialog-meta', items.map(({ id, title, kind, username, entityClass }) => ({ id, title, kind, username, entityClass })));
  return items;
}

function renderChats() {
  const target = $('chat-list');
  target.replaceChildren();
  if (!state.dialogs.length) {
    const empty = document.createElement('p'); empty.className = 'empty-state'; empty.textContent = 'لم يتم العثور على مجموعات أو قنوات في الحساب.'; target.append(empty); return;
  }
  const search = $('chat-search').value.trim().toLocaleLowerCase();
  const filtered = state.dialogs.filter((item) => item.title.toLocaleLowerCase().includes(search));
  if (!filtered.length) {
    const empty = document.createElement('p'); empty.className = 'empty-state'; empty.textContent = 'لا توجد محادثات تطابق البحث.'; target.append(empty); return;
  }
  for (const item of filtered) {
    const row = document.createElement('div'); row.className = 'chat-row';
    const checkbox = document.createElement('input'); checkbox.type = 'checkbox'; checkbox.id = `chat-${item.id}`; checkbox.checked = state.selectedChats.has(item.id);
    checkbox.addEventListener('change', () => {
      if (checkbox.checked) state.selectedChats.add(item.id); else state.selectedChats.delete(item.id);
      updateSelectionCount();
      localStore.putState('selected-chats', Array.from(state.selectedChats)).catch(console.error);
    });
    const label = document.createElement('label'); label.htmlFor = checkbox.id; label.textContent = item.title;
    const kind = document.createElement('small'); kind.textContent = item.kind === 'group' ? 'مجموعة' : 'قناة';
    row.append(checkbox, label, kind); target.append(row);
  }
  updateSelectionCount();
}

function updateSelectionCount() {
  $('selection-count').textContent = `${state.selectedChats.size} محدد`;
  $('rebuild-deep-index').disabled = state.selectedChats.size === 0 || !state.client || isMobileAnalysisDevice();
  $('start-scan').disabled = state.selectedChats.size === 0
    || (!state.client && !isMobileAnalysisDevice());
  $('search-chat-summary').textContent = state.selectedChats.size
    ? `سيتم البحث داخل ${state.selectedChats.size} محادثة محددة من حساب Telegram الحالي.`
    : 'لم يتم تحديد مجموعات؛ سيتم البحث في كل الصور المفهرسة.';
  updateSearchButton();
}

function referenceHasModel(reference, modelKey) {
  const available = Array.isArray(reference?.embedding_models) ? reference.embedding_models : [];
  if (available.includes(modelKey)) return true;
  return modelKey === 'fashionclip2_vision_512_v1' && Boolean(reference?.embedding_ready);
}

function updateSearchButton() {
  const modelKey = $('search-model').value;
  const referenceId = $('query-reference').value;
  const reference = state.references.find((item) => item.id === referenceId);
  $('run-search').disabled = !referenceHasModel(reference, modelKey);
}

function isMobileAnalysisDevice() {
  return /Android|iPhone|iPad|iPod/i.test(navigator.userAgent)
    || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
}

async function restoreReferences() {
  const initial = await api('/api/references');
  const known = new Set((initial.items || []).map((item) => item.id));
  const legacy = await localStore.getReferences();
  for (const item of legacy) {
    if (known.has(item.id) || !(item.blob instanceof Blob)) continue;
    const form = new FormData();
    form.append('file', item.blob, item.name || 'reference.jpg');
    form.append('reference_key', item.id);
    await api('/api/references', { method: 'POST', body: form });
    known.add(item.id);
  }
  if (legacy.length) await localStore.clearReferences();
  const refreshed = await api('/api/references');
  state.references = (refreshed.items || []).map((item) => ({
    ...item, analysis: null, embedding: null,
  }));
  renderReferences();
}


function openReferenceEditor(item) {
  if (!item?.asset_id) return notify('معرّف الصورة المرجعية غير متاح. حدّث القائمة ثم أعد المحاولة.', 'error');
  state.editingReferenceId = item.id;
  $('reference-edit-json').value = JSON.stringify(item.annotation_json || {
    caption: '',
    attributes: item.attributes_json || {},
    provenance: { annotator_type: 'human', human_approved: false },
  }, null, 2);
  $('reference-edit-dialog').showModal();
}

async function saveReferenceEditor(event) {
  event.preventDefault();
  const item = state.references.find((reference) => reference.id === state.editingReferenceId);
  if (!item?.asset_id) {
    $('reference-edit-dialog').close();
    return notify('الصورة المرجعية لم تعد متاحة.', 'error');
  }
  let annotation;
  try {
    annotation = JSON.parse($('reference-edit-json').value);
    if (!annotation || typeof annotation !== 'object' || Array.isArray(annotation)) {
      throw new Error('يجب أن يكون التحليل JSON object.');
    }
  } catch (error) {
    return notify('صيغة JSON غير صحيحة: ' + error.message, 'error');
  }
  const attributes = {
    ...(item.attributes_json || {}),
    ...(annotation.attributes && typeof annotation.attributes === 'object' ? annotation.attributes : {}),
  };
  annotation.provenance = {
    ...(annotation.provenance || {}),
    annotator_type: 'human',
    human_approved: true,
    edited_at: new Date().toISOString(),
  };
  try {
    await api(`/api/assets/${item.asset_id}/annotation`, {
      method: 'PUT',
      body: { annotation, attributes },
    });
    item.annotation_json = annotation;
    item.attributes_json = attributes;
    item.target_audience_analysis = attributes.target_audience_analysis || item.target_audience_analysis;
    $('reference-edit-dialog').close();
    state.editingReferenceId = null;
    renderReferences();
    notify('تم حفظ تعديل التحليل يدويًا دون تشغيل نموذج على الهاتف.', 'success');
  } catch (error) {
    notify('تعذر حفظ التعديل: ' + error.message, 'error');
  }
}

function renderReferences() {
  const target = $('reference-list');
  target.replaceChildren();
  if (!state.references.length) {
    const empty = document.createElement('p');
    empty.className = 'empty-state';
    empty.textContent = 'لم تتم إضافة صور حتى الآن.';
    target.append(empty);
  }
  for (const item of state.references) {
    const card = document.createElement('article');
    card.className = 'reference-item';
    const image = document.createElement('img');
    image.src = `/api/references/${encodeURIComponent(item.id)}/image`;
    image.alt = item.name || 'Reference image';
    image.loading = 'lazy';
    const copy = document.createElement('div');
    copy.className = 'reference-copy';
    const name = document.createElement('b');
    name.textContent = item.name || item.id;
    const detail = document.createElement('small');
    const staleAnalysis = isStaleReferenceAnalysis(item);
    if (item.analysis_status === 'failed' && item.embedding_ready) {
      detail.textContent = `متجه البحث جاهز · التحليل التفصيلي فشل: ${item.analysis_error || 'يمكن إعادة المحاولة'}`;
    } else if (item.analysis_status === 'failed') {
      detail.textContent = `فشل التحليل · ${item.analysis_error || 'إعادة المحاولة متاحة'}`;
    } else if (item.analysis_status === 'processing' && staleAnalysis) {
      detail.textContent = 'انقطع التحليل السابق؛ إعادة المحاولة متاحة';
    } else if (item.analysis_status === 'processing') {
      detail.textContent = 'التحليل التفصيلي يعمل على اللابتوب…';
    } else if (item.embedding_ready) {
      detail.textContent = 'التحليل التفصيلي مكتمل · الفهرس البصري جاهز';
    } else {
      detail.textContent = 'تم الحفظ سحابيًا · بانتظار تحليل اللابتوب';
    }
    const metadata = [];
    const audience = item.target_audience_analysis?.category;
    if (audience && audience !== 'unknown') metadata.push('فئة الملابس: ' + audience);
    const safety = item.safety_analysis?.classification;
    if (safety) metadata.push('سلامة الصورة: ' + safety);
    const timing = item.annotation_json?.performance || item.analysis?.performance;
    const measuredMs = timing?.reference_model_pipeline_ms ?? timing?.total_ms;
    if (measuredMs !== undefined) {
      metadata.push('زمن معالجة الصورة: ' + (Number(measuredMs) / 1000).toFixed(1) + ' ثانية');
    }
    if (metadata.length) {
      const annotation = document.createElement('small');
      annotation.textContent = metadata.join(' · ');
      copy.append(annotation);
    }
    copy.append(name, detail);
    const actions = document.createElement('div');
    actions.className = 'actions';
    const analyze = document.createElement('button');
    analyze.className = 'secondary';
    analyze.textContent = isMobileAnalysisDevice() ? 'طلب تحليل الصورة' : 'تحليل هذه الصورة';
    analyze.disabled = state.referenceAnalysisRunning || isReferenceAnalysisActive(item);
    analyze.addEventListener('click', () => analyzeReferences(item.id));
    const edit = document.createElement('button');
    edit.className = 'secondary';
    edit.disabled = state.referenceAnalysisRunning;
    edit.textContent = 'تعديل التحليل';
    edit.addEventListener('click', () => openReferenceEditor(item));
    const remove = document.createElement('button');
    remove.className = 'danger-ghost';
    remove.disabled = state.referenceAnalysisRunning;
    remove.textContent = 'حذف';
    remove.addEventListener('click', async () => {
      try {
        await api(`/api/references/${encodeURIComponent(item.id)}`, { method: 'DELETE' });
        await localStore.deleteReference(item.id);
        state.references = state.references.filter((ref) => ref.id !== item.id);
        renderReferences();
        notify('تم حذف الصورة الأصلية وبياناتها المرجعية من التخزين المشترك.', 'success');
      } catch (error) {
        notify(error.message || 'تعذر حذف الصورة المرجعية', 'error');
      }
    });
    actions.append(analyze, edit, remove);
    card.append(image, copy, actions);
    target.append(card);
  }

  const select = $('query-reference');
  const selected = select.value;
  select.replaceChildren(new Option('اختر صورة تم تحليلها', ''));
  const selectedModelKey = $('search-model').value;
  for (const ref of state.references.filter((item) => referenceHasModel(item, selectedModelKey))) {
    select.add(new Option(ref.name || ref.id, ref.id));
  }
  if (state.references.some((item) => item.id === selected && referenceHasModel(item, selectedModelKey))) {
    select.value = selected;
  }
  const hasPendingReferenceAnalysis = getReferenceAnalysisTargets(state.references, {
    hasModel: referenceHasModel,
    fashionClipModelKey: 'fashionclip2_vision_512_v1',
    modaModelKey: MODA_MODEL_KEY,
    modaEnabled: state.modaAvailable,
    safetyEnabled: state.safetyAvailable,
  }).length > 0;
  $('analyze-references').textContent = isMobileAnalysisDevice()
    ? 'طلب إعادة التحليل من اللابتوب'
    : 'تحليل الصور وإنشاء embeddings';
  $('analyze-references').disabled = state.referenceAnalysisRunning
    || (isMobileAnalysisDevice() ? state.references.length === 0 : !hasPendingReferenceAnalysis);
  $('clear-references').disabled = state.referenceAnalysisRunning;
  const stopButton = $('stop-reference-analysis');
  stopButton.disabled = !state.referenceAnalysisRunning || state.referenceAnalysisStopRequested;
  updateSearchButton();
}

async function addReferenceFiles(files) {
  for (const file of Array.from(files)) {
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
      notify(`تم تخطي ${file.name}: صيغة غير مدعومة.`, 'error');
      continue;
    }
    if (file.size > 8 * 1024 * 1024) {
      notify(`تم تخطي ${file.name}: حجم الصورة أكبر من 8MB.`, 'error');
      continue;
    }
    const form = new FormData();
    form.append('file', file, file.name);
    try {
      const response = await api('/api/references', { method: 'POST', body: form });
      state.references.push({
        ...response.reference,
        asset_id: response.asset_id,
        annotation_json: {},
        attributes_json: {},
        analysis: null,
        embedding: null,
      });
    } catch (error) {
      notify(`تعذر رفع ${file.name}: ${error.message}`, 'error');
    }
  }
  renderReferences();
}

function stopReferenceAnalysis() {
  if (!state.referenceAnalysisRunning || state.referenceAnalysisStopRequested) return;
  state.referenceAnalysisStopRequested = true;
  state.referenceAnalysisAutoPaused = true;
  localStore.putState('reference-analysis-auto-paused', true).catch((error) => console.warn('Could not persist reference-analysis pause', error));
  const button = $('stop-reference-analysis');
  button.disabled = true;
  button.textContent = 'جارٍ الإيقاف…';
  $('reference-progress-label').textContent = 'تم طلب الإيقاف؛ سيُوقف التحليل عند أقرب نقطة آمنة بين عمليات النموذج.';
  notify('تم طلب إيقاف تحليل الصور. قد تكتمل عملية الاستدلال الجارية قبل التوقف، ولن يبدأ تحليل الصورة التالية.', 'success');
}

async function analyzeReferences(referenceId = null, automatic = false) {
  if (automatic && state.referenceAnalysisAutoPaused) return;
  if (!automatic) {
    state.referenceAnalysisAutoPaused = false;
    localStore.putState('reference-analysis-auto-paused', false).catch((error) => console.warn('Could not clear reference-analysis pause', error));
  }
  if (state.referenceAnalysisRunning) {
    notify('يوجد تحليل صور قيد التنفيذ بالفعل. أوقفه أو انتظر انتهائه أولًا.', 'error');
    return;
  }

  const selectedReference = referenceId
    ? state.references.find((item) => item.id === referenceId)
    : null;
  if (referenceId && !selectedReference) {
    notify('الصورة المرجعية المحددة لم تعد موجودة.', 'error');
    return;
  }

  // Acquire the single-analysis lock before any model/storage/network await.
  // This prevents repeated clicks and the background poll from starting parallel runs.
  state.referenceAnalysisRunning = true;
  state.referenceAnalysisStopRequested = false;
  renderReferences();

  if (isMobileAnalysisDevice()) {
    try {
      const requestedTargets = selectedReference ? [selectedReference] : state.references;
      const targets = requestedTargets.filter((item) => !isReferenceAnalysisActive(item));
      const skippedActive = requestedTargets.length - targets.length;
      if (!targets.length) {
        notify(
          skippedActive
            ? 'كل الصور المحددة قيد التحليل حاليًا؛ لم يتم إرسال طلبات مكررة.'
            : 'لا توجد صور مرجعية لإرسالها للتحليل.',
          skippedActive ? 'error' : 'error',
        );
        return;
      }
      let queued = 0;
      for (const item of targets) {
        try {
          await api('/api/references/' + encodeURIComponent(item.id) + '/analysis', {
            method: 'PATCH', body: { status: 'pending', error: null },
          });
          item.analysis_status = 'pending';
          item.analysis_error = null;
          queued += 1;
        } catch (error) {
          notify('تعذر إرسال ' + (item.name || item.id) + ' للتحليل: ' + error.message, 'error');
        }
      }
      const skippedMessage = skippedActive ? ' تم تخطي ' + skippedActive + ' صورة قيد التحليل بالفعل.' : '';
      notify(
        (selectedReference
          ? (queued ? 'تم إرسال ' + (selectedReference.name || selectedReference.id) + ' إلى قائمة تحليل اللابتوب.' : 'تعذر إرسال الصورة للتحليل.')
          : 'تم إرسال ' + queued + ' من ' + targets.length + ' صورة إلى قائمة تحليل اللابتوب.')
          + skippedMessage,
        queued ? 'success' : 'error',
      );
    } finally {
      state.referenceAnalysisRunning = false;
      state.referenceAnalysisStopRequested = false;
      renderReferences();
    }
    return;
  }

  const button = $('analyze-references');
  const stopButton = $('stop-reference-analysis');
  busy(button, true, selectedReference ? 'تجهيز تحليل الصورة…' : 'تجهيز نماذج التحليل…');
  stopButton.classList.remove('hidden');
  stopButton.disabled = false;
  $('reference-progress').classList.remove('hidden');
  $('reference-progress-label').textContent = 'جارٍ التحقق من النماذج وتجهيز مسار التحليل…';
  $('reference-progress-count').textContent = 'تجهيز…';
  $('reference-progress-bar').style.width = '0%';

  try {
    state.modaReady = state.modaAvailable ? await checkModaModel() : false;
    state.safetyReady = state.safetyAvailable ? await checkImageSafetyModel() : false;
  } catch (error) {
    state.referenceAnalysisRunning = false;
    state.referenceAnalysisStopRequested = false;
    busy(button, false);
    stopButton.classList.add('hidden');
    $('reference-progress').classList.add('hidden');
    renderReferences();
    notify('تعذر تجهيز نماذج التحليل: ' + (error?.message || String(error)), 'error');
    return;
  }
  const pending = selectedReference ? [selectedReference] : getReferenceAnalysisTargets(state.references, {
    hasModel: referenceHasModel,
    fashionClipModelKey: 'fashionclip2_vision_512_v1',
    modaModelKey: MODA_MODEL_KEY,
    modaEnabled: state.modaReady,
    safetyEnabled: state.safetyReady,
  });
  if (!pending.length) {
    state.referenceAnalysisRunning = false;
    state.referenceAnalysisStopRequested = false;
    busy(button, false);
    stopButton.classList.add('hidden');
    $('reference-progress').classList.add('hidden');
    renderReferences();
    notify('لا توجد صور تحتاج إلى تحليل.', 'success');
    return;
  }

  button.textContent = selectedReference ? 'تحليل الصورة…' : 'تحليل الصور…';
  stopButton.disabled = false;
  stopButton.textContent = 'إيقاف التحليل';
  $('reference-progress-label').textContent = 'جارٍ بدء تحليل الصور…';
  $('reference-progress-count').textContent = '0/' + pending.length;
  $('reference-progress-bar').style.width = '0%';
  let done = 0;
  let failed = 0;
  let stopped = false;

  try {
    for (const item of pending) {
      if (state.referenceAnalysisStopRequested) {
        stopped = true;
        break;
      }
      state.activeReferenceAnalysisId = item.id;
      const referenceStartedAt = window.performance?.now ? window.performance.now() : Date.now();
      const elapsedReferenceMs = () => Math.round((window.performance?.now ? window.performance.now() : Date.now()) - referenceStartedAt);
      const assertNotStopped = () => throwIfCancelled(() => state.referenceAnalysisStopRequested);
      $('reference-progress-label').textContent = 'تحليل: ' + (item.name || item.id);
      $('reference-progress-count').textContent = done + '/' + pending.length;
      let cancelledCurrent = false;

      try {
        await api('/api/references/' + encodeURIComponent(item.id) + '/analysis', {
          method: 'PATCH', body: { status: 'processing', error: null },
        });
        item.analysis_status = 'processing';
        item.analysis_error = null;
        renderReferences();

        const imageResponse = await fetch(
          '/api/references/' + encodeURIComponent(item.id) + '/image',
          { credentials: 'same-origin', cache: 'no-store' },
        );
        if (!imageResponse.ok) throw new Error('تعذر تنزيل الصورة المرجعية: HTTP ' + imageResponse.status);
        const blob = await imageResponse.blob();
        assertNotStopped();

        const fashionClipStartedAt = window.performance?.now ? window.performance.now() : Date.now();
        const embedding = await embedFashionImage(blob);
        const fashionClipEmbeddingMs = Math.round((window.performance?.now ? window.performance.now() : Date.now()) - fashionClipStartedAt);
        assertNotStopped();

        let modaEmbedding = null;
        let modaEmbeddingMs = 0;
        if (state.modaReady) {
          const startedAt = window.performance?.now ? window.performance.now() : Date.now();
          modaEmbedding = await embedModaImage(blob);
          modaEmbeddingMs = Math.round((window.performance?.now ? window.performance.now() : Date.now()) - startedAt);
          assertNotStopped();
        }

        let safetyAnalysis = null;
        let safetyAnalysisMs = 0;
        if (state.safetyReady) {
          const startedAt = window.performance?.now ? window.performance.now() : Date.now();
          try {
            safetyAnalysis = await analyzeImageSafety(blob);
          } catch (error) {
            assertNotStopped();
            notify('تعذر تحليل سلامة الصورة؛ سيستمر فهرستها: ' + error.message, 'error');
          } finally {
            safetyAnalysisMs = Math.round((window.performance?.now ? window.performance.now() : Date.now()) - startedAt);
          }
        }
        assertNotStopped();

        let analysis;
        try {
          analysis = await analyzeFashionImage(blob, {
            deep: true,
            facets: true,
            makeCropEmbeddings: true,
            shouldCancel: () => state.referenceAnalysisStopRequested,
          });
        } catch (error) {
          if (error?.name === 'AnalysisCancelledError') throw error;
          analysis = {
            caption: '', florence: {}, dense_regions: [], detections: [], ocr: null,
            facets: { clothing: [], colors: [] },
            attributes: {
              garment_categories: [], colors: [], cuts: [], patterns: [], style_tags: [],
              annotation_state: 'embedding_only_analysis_failed',
            },
            crop_embeddings: [],
            analysis_error: error?.message || String(error),
            provenance: { annotator_type: 'partial_model', human_approved: false },
          };
          notify('تم إنشاء embedding لـ' + (item.name || item.id) + '، لكن التحليل التفصيلي تعذر: ' + analysis.analysis_error, 'error');
        }
        assertNotStopped();

        analysis.performance = {
          ...(analysis.performance || {}),
          global_fashionclip_embedding_ms: fashionClipEmbeddingMs,
          moda_embedding_ms: modaEmbeddingMs,
          image_safety_ms: safetyAnalysisMs,
          reference_model_pipeline_ms: elapsedReferenceMs(),
        };
        if (safetyAnalysis) {
          analysis.safety_analysis = safetyAnalysis;
          item.safety_analysis = safetyAnalysis;
        }
        item.embedding = embedding;
        item.modaEmbedding = modaEmbedding;
        item.analysis = analysis;
        item.annotation_json = analysis;
        const dims = analysis.dimensions || await createImageBitmap(blob).then((img) => {
          const value = { width: img.width, height: img.height };
          img.close?.();
          return value;
        });
        const digest = await sha256(blob);
        assertNotStopped();
        await api('/api/assets/ingest', {
          method: 'POST',
          body: {
            source_type: 'reference',
            asset_key: 'ref:' + item.id,
            reference_key: item.id,
            mime_type: item.mime_type || blob.type || 'image/jpeg',
            width: dims.width,
            height: dims.height,
            byte_size: blob.size,
            sha256: digest,
            annotation: analysis,
            attributes: {
              ...(analysis.attributes || {}),
              ...(safetyAnalysis ? { safety_analysis: safetyAnalysis } : {}),
            },
            embeddings: createModelEmbeddings(item),
          },
        });

        const detailedAnalysisFailed = Boolean(analysis.analysis_error);
        item.analysis_status = detailedAnalysisFailed ? 'failed' : 'ready';
        item.embedding_ready = true;
        item.embedding_models = Array.from(new Set([
          ...(item.embedding_models || []),
          embedding.model_key,
          ...(modaEmbedding ? [modaEmbedding.model_key] : []),
        ]));
        item.analysis_error = detailedAnalysisFailed
          ? String(analysis.analysis_error).slice(0, 1000)
          : null;
        if (detailedAnalysisFailed) failed += 1;
      } catch (error) {
        if (error instanceof AnalysisCancelledError || error?.name === 'AnalysisCancelledError') {
          cancelledCurrent = true;
          stopped = true;
          item.analysis_status = 'pending';
          item.analysis_error = null;
          try {
            await api('/api/references/' + encodeURIComponent(item.id) + '/analysis', {
              method: 'PATCH', body: { status: 'pending', error: null },
            });
          } catch (statusError) {
            console.warn('Could not restore pending status after stopping analysis', statusError);
          }
        } else {
          failed += 1;
          item.analysis_status = 'failed';
          item.analysis_error = error?.message || String(error) || 'فشل تحليل الصورة';
          try {
            await api('/api/references/' + encodeURIComponent(item.id) + '/analysis', {
              method: 'PATCH',
              body: { status: 'failed', error: item.analysis_error.slice(0, 1000) },
            });
          } catch (statusError) {
            console.error('Could not persist reference failure status', statusError);
          }
          notify('تعذر تحليل ' + (item.name || item.id) + ': ' + item.analysis_error, 'error');
        }
      }

      if (cancelledCurrent) {
        renderReferences();
        break;
      }
      done += 1;
      $('reference-progress-count').textContent = done + '/' + pending.length;
      $('reference-progress-bar').style.width = Math.round(done / pending.length * 100) + '%';
      renderReferences();
    }

    stopped = stopped || state.referenceAnalysisStopRequested;
    if (stopped) {
      notify('تم إيقاف التحليل. اكتمل ' + (done - failed) + ' صورة، وفشل ' + failed + '، وتبقى ' + (pending.length - done) + ' صورة دون استكمال.', 'success');
    } else {
      notify(
        failed
          ? 'اكتمل تحليل ' + (pending.length - failed) + ' صورة، وفشل ' + failed + '. يمكنك إعادة المحاولة.'
          : 'اكتمل تحليل ' + done + ' صورة مرجعية وحفظ الفهرس البصري.',
        failed ? 'error' : 'success',
      );
    }
  } finally {
    state.referenceAnalysisRunning = false;
    state.referenceAnalysisStopRequested = false;
    state.activeReferenceAnalysisId = null;
    stopButton.classList.add('hidden');
    stopButton.disabled = true;
    stopButton.textContent = 'إيقاف التحليل';
    $('reference-progress').classList.add('hidden');
    busy(button, false);
    renderReferences();
  }
}

const ANALYSIS_FACET_LABELS = {
  garment_categories: 'فئات الملابس',
  colors: 'الألوان',
  fit_and_cut: 'القَصّة والملاءمة',
  lengths_and_sleeves: 'الأطوال والأكمام',
  neckline_and_construction: 'الياقة والتفاصيل الإنشائية',
  patterns_and_surface: 'النقوش والسطح',
  fabric_appearance: 'مظهر الخامة',
  accessories_and_footwear: 'الإكسسوارات والأحذية',
  style: 'الستايل',
  target_audience: 'فئة الملابس المستهدفة',
};

const FLORENCE_TASK_LABELS = {
  '<MORE_DETAILED_CAPTION>': 'الوصف التفصيلي',
  '<DENSE_REGION_CAPTION>': 'تحديد مناطق الملابس',
  '<OCR_WITH_REGION>': 'استخراج النصوص OCR',
  '<OD>': 'اكتشاف العناصر',
};

function formatProgressBytes(value) {
  const bytes = Number(value);
  if (!Number.isFinite(bytes) || bytes < 0) return '';
  if (bytes < 1024 * 1024) return Math.round(bytes / 1024) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

function formatElapsed(startedAt) {
  const seconds = Math.max(0, Math.floor((Date.now() - startedAt) / 1000));
  return `الوقت: ${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
}

function pushAnalysisTestActivity(activity, message) {
  if (!message) return;
  const item = document.createElement('li');
  item.textContent = message;
  activity.append(item);
  while (activity.children.length > 8) activity.firstElementChild.remove();
}

function updateAnalysisTestProgress(update, context) {
  const panel = $('analysis-test-progress');
  const stage = $('analysis-test-stage');
  const percent = $('analysis-test-percent');
  const bar = $('analysis-test-bar');
  const detail = $('analysis-test-detail');
  const activity = $('analysis-test-activity');
  const status = $('analysis-runtime-status');
  let stageLabel = '';
  let activityMessage = '';
  let targetPercent = context.percent;

  switch (update.stage) {
    case 'image_prepare':
      stageLabel = 'تجهيز الصورة المرجعية';
      targetPercent = 2;
      activityMessage = 'بدء قراءة الصورة المرجعية المحفوظة';
      detail.textContent = update.message || 'تجهيز الصورة للاختبار';
      break;
    case 'image_ready':
      stageLabel = 'الصورة جاهزة';
      targetPercent = 4;
      activityMessage = 'اكتملت قراءة الصورة المرجعية';
      detail.textContent = update.message || '';
      break;
    case 'backend_check':
      stageLabel = 'فحص محرك التنفيذ';
      targetPercent = 5;
      activityMessage = 'فحص توفر WebGPU واختيار محرك التنفيذ';
      detail.textContent = update.message || '';
      break;
    case 'backend_ready':
      stageLabel = update.device === 'webgpu' ? 'محرك التنفيذ: WebGPU' : 'محرك التنفيذ: WASM CPU';
      targetPercent = 7;
      activityMessage = stageLabel;
      detail.textContent = update.message || '';
      break;
    case 'backend_fallback':
      stageLabel = 'التحويل إلى WASM CPU';
      activityMessage = update.message || 'فشل WebGPU؛ تتم إعادة المحاولة على CPU';
      detail.textContent = update.error || '';
      break;
    case 'model_load_start':
      stageLabel = `تحميل ${update.model}`;
      targetPercent = update.model === 'Florence-2' ? 9 : 69;
      activityMessage = update.message || stageLabel;
      detail.textContent = 'جارٍ تحميل ملفات النموذج أو قراءتها من التخزين المحلي';
      break;
    case 'model_download': {
      const statusText = update.status === 'progress' ? 'تنزيل' : update.status === 'done' ? 'اكتمل' : update.status;
      const file = update.file ? ` · ${update.file}` : '';
      const progressText = update.progress !== null ? ` · ${update.progress.toFixed(1)}%` : '';
      const byteText = update.loaded !== null && update.total !== null
        ? ` · ${formatProgressBytes(update.loaded)} / ${formatProgressBytes(update.total)}`
        : '';
      const fileLabel = $('analysis-test-file-label');
      const fileBar = $('analysis-test-file-bar');
      fileLabel.textContent = `${update.model}${file}${progressText}${byteText}`;
      if (update.status === 'initiate' || update.status === 'download') fileBar.style.width = '0%';
      if (update.progress !== null) fileBar.style.width = `${Math.max(0, Math.min(100, update.progress))}%`;
      if (update.status === 'done') fileBar.style.width = '100%';
      detail.textContent = `${update.model}: ${statusText}${file}${progressText}${byteText}`;
      break;
    }
    case 'model_ready':
      stageLabel = `${update.model} جاهز`;
      targetPercent = update.model === 'Florence-2' ? 30 : 82;
      activityMessage = update.message || stageLabel;
      detail.textContent = 'انتهى تحميل مكونات النموذج بنجاح';
      break;
    case 'florence_task_start': {
      const taskLabel = FLORENCE_TASK_LABELS[update.task] || update.task;
      stageLabel = `Florence-2 · ${taskLabel}`;
      targetPercent = 30 + (update.taskIndex / Math.max(1, update.taskCount)) * 38;
      activityMessage = `بدأت المهمة ${update.taskIndex + 1}/${update.taskCount}: ${taskLabel}`;
      detail.textContent = 'النموذج ينفذ الاستدلال الآن؛ لا يتوفر عدّاد داخلي للتوكنات لهذه المهمة.';
      break;
    }
    case 'florence_task_done': {
      const taskLabel = FLORENCE_TASK_LABELS[update.task] || update.task;
      stageLabel = `اكتملت مهمة Florence-2: ${taskLabel}`;
      targetPercent = 30 + ((update.taskIndex + 1) / Math.max(1, update.taskCount)) * 38;
      activityMessage = `اكتملت المهمة ${update.taskIndex + 1}/${update.taskCount}: ${taskLabel}`;
      detail.textContent = 'الانتقال إلى المرحلة التالية';
      break;
    }
    case 'facet_batch_start':
      stageLabel = 'SigLIP · تصنيف موحّد لكل الخصائص';
      targetPercent = 82;
      activityMessage = update.message || 'بدء تمريرة SigLIP واحدة على جميع أوصاف الملابس';
      detail.textContent = `تم تجميع ${update.facetCount || 0} مجموعات و${update.labelCount || 0} وصفًا في استدلال واحد؛ يُحسب تمثيل الصورة مرة واحدة.`;
      break;
    case 'facet_start': {
      const facetLabel = ANALYSIS_FACET_LABELS[update.facet] || update.facet;
      stageLabel = `SigLIP · ${facetLabel}`;
      targetPercent = 82 + (update.facetIndex / Math.max(1, update.facetCount)) * 17;
      activityMessage = `تصنيف الخصائص ${update.facetIndex + 1}/${update.facetCount}: ${facetLabel}`;
      detail.textContent = 'يجري تصنيف مجموعة واحدة من خصائص الملابس';
      break;
    }
    case 'facet_done': {
      const facetLabel = ANALYSIS_FACET_LABELS[update.facet] || update.facet;
      stageLabel = `اكتمل تصنيف ${facetLabel}`;
      targetPercent = 82 + ((update.facetIndex + 1) / Math.max(1, update.facetCount)) * 17;
      activityMessage = `اكتمل التصنيف ${update.facetIndex + 1}/${update.facetCount}: ${facetLabel}`;
      detail.textContent = 'جارٍ الانتقال إلى مجموعة الخصائص التالية';
      break;
    }
    case 'analysis_complete':
      stageLabel = 'اكتمل الاختبار';
      targetPercent = 100;
      activityMessage = update.message || 'اكتمل تحليل الصورة بالنموذجين';
      detail.textContent = 'نجح تحميل النماذج وتنفيذ مهام Florence-2 وSigLIP';
      break;
    default:
      if (update.message) detail.textContent = update.message;
  }

  if (stageLabel) {
    stage.textContent = stageLabel;
    status.textContent = stageLabel;
  }
  if (activityMessage) pushAnalysisTestActivity(activity, activityMessage);
  if (Number.isFinite(targetPercent)) {
    context.percent = Math.max(context.percent, Math.min(100, targetPercent));
    const displayPercent = Math.round(context.percent);
    percent.textContent = displayPercent + '%';
    bar.style.width = displayPercent + '%';
  }
  $('analysis-test-elapsed').textContent = formatElapsed(context.startedAt);
  panel.classList.remove('hidden');
}

async function createAnalysisStartupSmokeImage() {
  const canvas = document.createElement('canvas');
  canvas.width = 320;
  canvas.height = 420;
  const context = canvas.getContext('2d');
  if (!context) throw new Error('تعذر إنشاء صورة الاختبار المحلية.');

  // A deterministic, locally generated garment-like sample; no user photo is read or uploaded.
  context.fillStyle = '#f5f4f0';
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = '#e4e1d9';
  context.fillRect(28, 22, 264, 376);
  context.fillStyle = '#274f73';
  context.beginPath();
  context.moveTo(112, 82);
  context.lineTo(144, 66);
  context.lineTo(176, 66);
  context.lineTo(208, 82);
  context.lineTo(272, 145);
  context.lineTo(236, 192);
  context.lineTo(215, 174);
  context.lineTo(215, 335);
  context.lineTo(105, 335);
  context.lineTo(105, 174);
  context.lineTo(84, 192);
  context.lineTo(48, 145);
  context.closePath();
  context.fill();
  context.strokeStyle = '#183750';
  context.lineWidth = 5;
  context.stroke();
  context.fillStyle = '#f5f4f0';
  context.beginPath();
  context.moveTo(144, 66);
  context.quadraticCurveTo(160, 104, 176, 66);
  context.lineTo(167, 118);
  context.lineTo(153, 118);
  context.closePath();
  context.fill();
  context.strokeStyle = '#d6e0e8';
  context.lineWidth = 3;
  context.beginPath();
  context.moveTo(160, 126);
  context.lineTo(160, 318);
  context.stroke();
  context.fillStyle = '#d5a84b';
  context.beginPath();
  context.arc(160, 155, 4, 0, Math.PI * 2);
  context.arc(160, 195, 4, 0, Math.PI * 2);
  context.arc(160, 235, 4, 0, Math.PI * 2);
  context.fill();

  return new Promise((resolve, reject) => {
    canvas.toBlob((value) => value ? resolve(value) : reject(new Error('تعذر تجهيز صورة الاختبار المحلية.')),
      'image/png');
  });
}

async function testAnalysisModels({ automatic = false } = {}) {
  const button = $('test-analysis-models');
  const status = $('analysis-runtime-status');
  if (isMobileAnalysisDevice()) {
    if (!automatic) notify('اختبار Florence-2 وSigLIP متاح من اللابتوب فقط.', 'error');
    return false;
  }
  const reference = state.references.find((item) => item.asset_id);
  if (!automatic && !reference) {
    notify('أضف صورة مرجعية واحدة على الأقل قبل الاختبار اليدوي الكامل.', 'error');
    return false;
  }

  const panel = $('analysis-test-progress');
  const activity = $('analysis-test-activity');
  const context = { startedAt: Date.now(), percent: 0 };
  panel.classList.remove('hidden');
  activity.replaceChildren();
  $('analysis-test-stage').textContent = automatic ? 'اختبار تلقائي عند بدء التشغيل' : 'بدء الاختبار اليدوي';
  $('analysis-test-detail').textContent = automatic
    ? 'إنشاء صورة اختبار محلية ثم تشغيل Florence-2 وSigLIP على WebGPU.'
    : 'جارٍ الاتصال بالصورة المرجعية المحفوظة…';
  $('analysis-test-percent').textContent = '0%';
  $('analysis-test-bar').style.width = '0%';
  $('analysis-test-file-label').textContent = 'تقدم تنزيل الملف الحالي';
  $('analysis-test-file-bar').style.width = '0%';
  $('analysis-test-elapsed').textContent = formatElapsed(context.startedAt);
  pushAnalysisTestActivity(activity, automatic
    ? 'بدأ اختبار الإقلاع المحلي؛ لا تُقرأ صور Telegram أو الصور المرجعية.'
    : 'بدأ اختبار Florence-2 وSigLIP على صورة مرجعية محفوظة');
  const elapsedTimer = window.setInterval(() => {
    $('analysis-test-elapsed').textContent = formatElapsed(context.startedAt);
  }, 1000);

  busy(button, true, automatic ? 'اختبار تلقائي…' : 'اختبار Florence-2 وSigLIP…');
  status.textContent = automatic
    ? 'جارٍ اختبار Florence-2 وSigLIP تلقائيًا على صورة محلية…'
    : 'جارٍ تحميل الصورة المرجعية…';
  try {
    let blob;
    if (automatic) {
      blob = await createAnalysisStartupSmokeImage();
      updateAnalysisTestProgress({
        stage: 'image_ready',
        message: 'تم إنشاء عينة اختبار محلية ثابتة؛ لا يتم إرسالها إلى الخادم.',
      }, context);
    } else {
      const response = await fetch(
        '/api/references/' + encodeURIComponent(reference.id) + '/image',
        { credentials: 'same-origin', cache: 'no-store' },
      );
      if (!response.ok) throw new Error('تعذر تحميل صورة الاختبار: HTTP ' + response.status);
      blob = await response.blob();
      updateAnalysisTestProgress({
        stage: 'image_ready',
        message: 'تم تحميل الصورة: ' + (reference.name || reference.id) + ' · ' + formatProgressBytes(blob.size),
      }, context);
    }

    let fashionClipRuntime = null;
    let modaRuntime = null;
    let safetyRuntime = null;
    if (!automatic) {
      $('analysis-test-stage').textContent = 'FashionCLIP · WebGPU';
      $('analysis-test-detail').textContent = 'اختبار فعلي للـGlobal Embedding باستخدام WebGPU دون السماح بالتحويل إلى CPU';
      pushAnalysisTestActivity(activity, 'بدء اختبار FashionCLIP على WebGPU');
      await embedFashionImage(blob, { requireWebGPU: true });
      fashionClipRuntime = await getFashionClipRuntimeStatus();
      if (fashionClipRuntime.provider !== 'webgpu') {
        throw new Error('FashionCLIP لم يعمل على WebGPU. المحرك الفعلي: ' + fashionClipRuntime.provider);
      }

      if (state.modaAvailable) {
        $('analysis-test-stage').textContent = 'MODA · WebGPU';
        $('analysis-test-detail').textContent = 'اختبار MODA المحلي على WebGPU';
        pushAnalysisTestActivity(activity, 'بدء اختبار MODA على WebGPU');
        await embedModaImage(blob, { requireWebGPU: true });
        modaRuntime = await getModaRuntimeStatus();
        if (modaRuntime.provider !== 'webgpu') {
          throw new Error('MODA لم يعمل على WebGPU. المحرك الفعلي: ' + modaRuntime.provider);
        }
      }

      if (state.safetyAvailable) {
        $('analysis-test-stage').textContent = 'Image Safety · WebGPU';
        $('analysis-test-detail').textContent = 'اختبار نموذج سلامة الصور المحلي على WebGPU';
        pushAnalysisTestActivity(activity, 'بدء اختبار Image Safety على WebGPU');
        await analyzeImageSafety(blob, { requireWebGPU: true });
        safetyRuntime = await getImageSafetyRuntimeStatus();
        if (safetyRuntime.provider !== 'webgpu') {
          throw new Error('Image Safety لم يعمل على WebGPU. المحرك الفعلي: ' + safetyRuntime.provider);
        }
      }
    }

    $('analysis-test-stage').textContent = 'Florence-2 وSigLIP · WebGPU';
    $('analysis-test-detail').textContent = 'تشغيل التحليل الكامل مع منع التحويل إلى WASM CPU';
    pushAnalysisTestActivity(activity, automatic
      ? 'اختبار تحميل واستدلال Florence-2 وSigLIP على WebGPU'
      : 'بدء Florence-2 وSigLIP على WebGPU');
    const analysis = await analyzeFashionImage(blob, {
      deep: true,
      facets: true,
      makeCropEmbeddings: false,
      regionFacets: false,
      requireWebGPU: !automatic,
      onProgress: (event) => updateAnalysisTestProgress(event, context),
    });
    const timing = analysis.performance || {};
    $('analysis-test-detail').textContent = 'زمن الاستدلال بعد تحميل النماذج: Florence '
      + (Number(timing.florence_ms || 0) / 1000).toFixed(1) + ' ث · SigLIP '
      + (Number(timing.siglip_ms || 0) / 1000).toFixed(1) + ' ث · تجهيز الصورة '
      + (Number(timing.image_preparation_ms || 0) / 1000).toFixed(1) + ' ث';
    const florenceReady = Object.keys(analysis.florence || {}).length >= 4;
    const siglipReady = Object.values(analysis.facets || {}).some(
      (values) => Array.isArray(values) && values.length > 0,
    );
    if (!florenceReady || !siglipReady) {
      throw new Error('لم يُرجع أحد النموذجين نتائج استدلال صالحة.');
    }
    const runtime = await getAnalysisRuntimeStatus();
    const florenceProvider = runtime.model_providers?.florence?.provider;
    const siglipProvider = runtime.model_providers?.siglip?.provider;
    const expectedProvider = automatic ? runtime.device : 'webgpu';
    if (!['webgpu', 'wasm'].includes(runtime.device)
        || florenceProvider !== expectedProvider || siglipProvider !== expectedProvider) {
      throw new Error('اختبار الاستدلال غير مكتمل: المحرك=' + runtime.device
        + '، Florence-2=' + (florenceProvider || 'not initialized')
        + '، SigLIP=' + (siglipProvider || 'not initialized'));
    }
    const resources = await getAnalysisResourceStatus();
    const memoryLabel = resources.javascript_heap_used_bytes == null
      ? 'Heap غير مكشوف من المتصفح'
      : 'JS heap ' + (resources.javascript_heap_used_bytes / 1024 / 1024).toFixed(0) + 'MB';
    const storageLabel = resources.storage?.available_bytes == null
      ? 'Storage quota غير متاح'
      : 'مساحة المتصفح المتاحة ' + (resources.storage.available_bytes / 1024 / 1024).toFixed(0) + 'MB';
    const testedModels = [
      ...(fashionClipRuntime ? ['FashionCLIP: WebGPU'] : []),
      'Florence-2: ' + expectedProvider.toUpperCase(),
      'SigLIP: ' + expectedProvider.toUpperCase(),
      ...(modaRuntime ? ['MODA: WebGPU'] : []),
      ...(safetyRuntime ? ['Image Safety: WebGPU'] : []),
    ];
    const adapter = runtime.webgpu_adapter_info;
    const adapterLabel = adapter?.description || adapter?.device || adapter?.architecture || 'High-performance adapter';
    status.textContent = (automatic ? 'نجح الاختبار التلقائي · ' : 'نجح اختبار WebGPU الفعلي · ')
      + testedModels.join(' · ') + ' · ' + adapterLabel + ' · ' + memoryLabel + ' · ' + storageLabel;
    pushAnalysisTestActivity(activity, 'نجح اختبار Florence-2 وSigLIP على المحرك الفعلي: ' + expectedProvider.toUpperCase()
      + ' · ' + memoryLabel + ' · ' + storageLabel);
    if (!automatic) notify('نجح اختبار الاستدلال الفعلي على WebGPU لكل النماذج المفعّلة.', 'success');
    return true;
  } catch (error) {
    status.textContent = (automatic ? 'فشل الاختبار التلقائي: ' : 'فشل الاختبار الفعلي: ')
      + (error.message || 'خطأ غير معروف');
    $('analysis-test-stage').textContent = 'فشل الاختبار';
    $('analysis-test-detail').textContent = error.message || 'خطأ غير معروف';
    pushAnalysisTestActivity(activity, 'توقف الاختبار بسبب خطأ: ' + (error.message || String(error)));
    if (!automatic) notify('تعذر تشغيل اختبار Florence-2 وSigLIP: ' + error.message, 'error');
    return false;
  } finally {
    window.clearInterval(elapsedTimer);
    $('analysis-test-elapsed').textContent = formatElapsed(context.startedAt);
    busy(button, false);
  }
}


function messageImageMime(message) {
  const mime = message.document?.mimeType || message.media?.document?.mimeType || '';
  if (message.photo) return 'image/jpeg';
  if (mime.startsWith('image/')) return mime;
  return null;
}

function makeMessageLink(chat, messageId) {
  if (chat.username) return `https://t.me/${chat.username}/${messageId}`;
  const internalId = chat.id.replace(/^-100/, '').replace(/^-/, '');
  return `https://t.me/c/${internalId}/${messageId}`;
}

async function downloadMessageBlob(message, mime) {
  const media = await state.client.downloadMedia(message, {});
  if (!media || typeof media === 'string') return null;
  const bytes = media instanceof Uint8Array ? media : new Uint8Array(media);
  if (!bytes.length || bytes.byteLength > 8 * 1024 * 1024) return null;
  return new Blob([bytes], { type: mime || 'image/jpeg' });
}

function updateScanProgress(counts, chatTitle, progressPercent = null, statusText = null, stageText = null) {
  $('scan-progress').classList.remove('hidden');
  $('scan-scanned').textContent = String(counts.scanned);
  $('scan-images').textContent = String(counts.images);
  $('scan-indexed').textContent = String(counts.indexed);
  $('scan-skipped').textContent = String(counts.skipped);
  $('scan-current-chat').textContent = chatTitle ? `حاليًا: ${chatTitle}` : '';
  if (statusText) $('scan-label').textContent = statusText;
  if (stageText) $('scan-stage').textContent = stageText;
  if (progressPercent !== null && Number.isFinite(Number(progressPercent))) {
    const safePercent = Math.min(100, Math.max(0, Number(progressPercent)));
    $('scan-percent').textContent = `${Math.round(safePercent)}%`;
    $('scan-bar').style.width = `${safePercent}%`;
  }
}

async function checkpoint(jobId, chat, values) {
  await api(`/api/jobs/${jobId}/checkpoint`, {
    method: 'PUT',
    body: {
      chat_id: Number(chat.id), chat_title: chat.title,
      last_message_id: values.last_message_id || null,
      last_message_date: values.last_message_date || null,
      scanned_count: values.scanned_count,
      image_count: values.image_count,
      indexed_count: values.indexed_count,
      skipped_count: values.skipped_count,
      status: values.status,
    },
  });
}

async function processTelegramImage(message, chat, analysisDepth = 'deep', onProgress = null) {
  const now = () => (globalThis.performance?.now ? globalThis.performance.now() : Date.now());
  const duration = (startedAt) => `${((now() - startedAt) / 1000).toFixed(1)} ث`;
  const pipelineStartedAt = now();
  const timings = {};
  const report = (stage, messageText) => {
    if (typeof onProgress !== 'function') return;
    try { onProgress({ stage, message: messageText }); } catch { /* Progress UI must not interrupt scanning. */ }
  };
  const mime = messageImageMime(message);
  if (!mime) return { kind: 'not-image' };
  const expectedSize = Number(message.document?.size || message.media?.document?.size || 0);
  if (expectedSize > 8 * 1024 * 1024) return { kind: 'skipped' };

  report('media_download', 'تنزيل الصورة من Telegram');
  const downloadStartedAt = now();
  let blob;
  try { blob = await downloadMessageBlob(message, mime); }
  catch (error) {
    console.warn('Media download skipped', chat.title, message.id, error?.message);
    return { kind: 'skipped' };
  }
  timings.media_download_ms = Math.round(now() - downloadStartedAt);
  if (!blob) return { kind: 'skipped' };
  report('media_download_done', `اكتمل تنزيل الصورة خلال ${duration(downloadStartedAt)}`);

  const modelPolicy = getTelegramScanModelPolicy(analysisDepth, {
    modaReady: state.modaReady,
    safetyReady: state.safetyReady,
  });

  // The fast path deliberately runs FashionCLIP only; optional models are deep-mode enrichment.
  report('fashionclip', 'إنشاء متجه FashionCLIP العام');
  const fashionClipStartedAt = now();
  const embedding = await embedFashionImage(blob);
  timings.fashionclip_ms = Math.round(now() - fashionClipStartedAt);
  report('fashionclip_done', `اكتمل FashionCLIP خلال ${duration(fashionClipStartedAt)}`);

  let modaEmbedding = null;
  if (modelPolicy.useModa) {
    report('moda', 'إنشاء متجه MODA الإضافي');
    const modaStartedAt = now();
    modaEmbedding = await embedModaImage(blob);
    timings.moda_ms = Math.round(now() - modaStartedAt);
    report('moda_done', `اكتمل MODA خلال ${duration(modaStartedAt)}`);
  }

  let safetyAnalysis = null;
  if (modelPolicy.useSafety) {
    report('safety', 'تشغيل مصنف سلامة الصورة');
    const safetyStartedAt = now();
    try {
      safetyAnalysis = await analyzeImageSafety(blob);
      timings.safety_ms = Math.round(now() - safetyStartedAt);
      report('safety_done', `اكتمل مصنف السلامة خلال ${duration(safetyStartedAt)}`);
    } catch (error) {
      console.warn('Image-safety analysis failed; retaining the indexed image', error);
      report('safety_failed', 'تعذر تصنيف السلامة؛ سيستمر حفظ الصورة');
    }
  }

  let analysis = null;
  if (modelPolicy.runDeepAnalysis) {
    report('deep_analysis', 'بدء Florence-2 وSigLIP وتحليل مناطق الملابس');
    const deepStartedAt = now();
    try {
      analysis = await analyzeFashionImage(blob, {
        deep: true,
        facets: true,
        makeCropEmbeddings: true,
        onProgress: (event) => report(
          event.stage || 'deep_analysis',
          event.message || `${event.model || 'النموذج'} · ${event.stage || 'تحليل'}`,
        ),
      });
      timings.deep_analysis_ms = Math.round(now() - deepStartedAt);
      const detail = analysis.performance
        ? `Florence ${(Number(analysis.performance.florence_ms || 0) / 1000).toFixed(1)} ث · SigLIP ${(Number(analysis.performance.siglip_ms || 0) / 1000).toFixed(1)} ث · القصاصات ${(Number(analysis.performance.region_analysis_and_crop_embeddings_ms || 0) / 1000).toFixed(1)} ث`
        : `التحليل العميق ${duration(deepStartedAt)}`;
      report('deep_analysis_done', `اكتمل التحليل العميق: ${detail}`);
    } catch (error) {
      timings.deep_analysis_ms = Math.round(now() - deepStartedAt);
      console.warn('Deep candidate analysis failed; retaining the global embedding', chat.title, message.id, error);
      analysis = {
        caption: '', detailed_description: '', florence: {}, dense_regions: [], detections: [], ocr: null,
        facets: {}, garment_regions: [], crop_embeddings: [],
        attributes: { garment_categories: [], colors: [], cuts: [], patterns: [], style_tags: [], annotation_state: 'deep_analysis_failed', analysis_error: error.message },
        provenance: { annotator_type: 'partial_model', human_approved: false, analysis_error: error.message },
      };
      report('deep_analysis_failed', `فشل التحليل العميق بعد ${duration(deepStartedAt)}؛ سيُحفظ متجه FashionCLIP`);
    }
  }

  report('asset_finalize', 'تجهيز بيانات الصورة والمعاينة المصغرة');
  const finalizeStartedAt = now();
  const dimensions = await createImageBitmap(blob, { imageOrientation: 'from-image' }).then((image) => {
    const result = { width: image.width, height: image.height }; image.close?.(); return result;
  });
  const digest = await sha256(blob);
  const messageDate = message.date instanceof Date ? message.date.toISOString() : new Date(message.date).toISOString();
  const messageUrl = makeMessageLink(chat, message.id);
  const assetKey = `tg:${chat.id}:${message.id}`;
  const thumbnail = await makeThumbnail(blob);
  timings.asset_finalize_ms = Math.round(now() - finalizeStartedAt);
  timings.total_ms = Math.round(now() - pipelineStartedAt);
  console.info('Telegram image scan timing', {
    chat: chat.title,
    messageId: message.id,
    analysisDepth,
    ...timings,
  });
  report('asset_ready', `اكتملت الصورة خلال ${duration(pipelineStartedAt)}؛ تنتظر الحفظ`);
  return {
    kind: 'indexed',
    assetKey,
    assetPayload: {
      source_type: 'telegram_message', asset_key: assetKey,
      chat_id: Number(chat.id), message_id: Number(message.id),
      chat_title: chat.title, message_date: messageDate, message_url: messageUrl,
      message_caption: String(message.message || '').slice(0, 4000), mime_type: mime,
      width: dimensions.width, height: dimensions.height, byte_size: blob.size, sha256: digest,
      annotation: {
        ...(analysis || { state: 'embedding_only', deep_analysis: 'not_requested', human_approved: false }),
        scan_pipeline_performance_ms: timings,
        ...(safetyAnalysis ? { safety_analysis: safetyAnalysis } : {}),
      },
      attributes: {
        ...(analysis?.attributes || { garment_categories: [], colors: [], cuts: [], patterns: [], style_tags: [], annotation_state: 'not_yet_analyzed' }),
        ...(safetyAnalysis ? { safety_analysis: safetyAnalysis } : {}),
      },
      preserve_existing_enrichment: shouldPreserveExistingEnrichment(analysisDepth, analysis),
      embeddings: createModelEmbeddings({
        embedding,
        modaEmbedding,
        analysis,
      }),
    },
    thumbnailRecord: {
      blob: thumbnail,
      globalEmbedding: embedding,
      modaEmbedding,
      analysis,
      mime_type: mime,
      sha256: digest,
      width: dimensions.width,
      height: dimensions.height,
      byte_size: blob.size,
    },
  };
}

async function scanOneChat(jobId, chat, checkpointData, job, progressContext = {}) {
  const now = () => (globalThis.performance?.now ? globalThis.performance.now() : Date.now());
  const entity = await state.client.getEntity(Number(chat.id));
  let cursor = Number(checkpointData?.last_message_id || 0);
  const requestedSince = job.requested_since ? new Date(job.requested_since) : null;
  const maxMessages = Number(job.max_messages ?? $('scan-limit').value);
  const counts = {
    scanned: Number(checkpointData?.scanned_count || 0),
    images: Number(checkpointData?.image_count || 0),
    indexed: Number(checkpointData?.indexed_count || 0),
    skipped: Number(checkpointData?.skipped_count || 0),
  };
  const priorCounts = progressContext.completedCounts || { scanned: 0, images: 0, indexed: 0, skipped: 0 };
  const totalChats = Math.max(1, Number(progressContext.totalChats || 1));
  let reachedBoundary = false;
  let lastDate = checkpointData?.last_message_date || null;

  const publishProgress = (stageText, statusText = null) => {
    const totals = {
      scanned: priorCounts.scanned + counts.scanned,
      images: priorCounts.images + counts.images,
      indexed: priorCounts.indexed + counts.indexed,
      skipped: priorCounts.skipped + counts.skipped,
    };
    const progressPercent = getTelegramScanProgressPercent({
      completedMessages: priorCounts.scanned,
      currentChatMessages: counts.scanned,
      maxMessages,
      totalChats,
    });
    const limitText = maxMessages > 0 ? ` من ${maxMessages}` : '';
    updateScanProgress(
      totals,
      chat.title,
      progressPercent,
      statusText || `الرسائل المفحوصة: ${totals.scanned}${limitText}`,
      stageText || 'فحص رسائل المجموعة',
    );
  };

  while (!state.pauseRequested && (maxMessages === 0 || counts.scanned < maxMessages)) {
    const control = await api(`/api/jobs/${jobId}`);
    if (control.job.pause_requested || control.job.status === 'paused' || control.job.status === 'cancelled') {
      state.pauseRequested = true;
      break;
    }
    const pageLimit = getTelegramScanPageLimit(maxMessages, counts.scanned);
    if (pageLimit === 0) break;
    const params = { limit: pageLimit };
    if (cursor > 0) params.maxId = cursor;
    publishProgress('طلب دفعة الرسائل من Telegram');
    const telegramFetchStartedAt = now();
    const page = await state.client.getMessages(entity, params);
    const messages = Array.from(page || []).filter((message) => message && Number(message.id) > 0)
      .sort((a, b) => Number(b.id) - Number(a.id));
    publishProgress(`استُلمت دفعة Telegram خلال ${((now() - telegramFetchStartedAt) / 1000).toFixed(1)} ث`);
    if (!messages.length) break;

    let lowestProcessedId = null;
    let lowestProcessedDate = null;
    const pendingAssets = [];
    for (const message of messages) {
      if (state.pauseRequested) break;
      const messageDate = message.date instanceof Date ? message.date : new Date(message.date);
      if (requestedSince && messageDate < requestedSince) { reachedBoundary = true; break; }
      counts.scanned += 1;
      const imageMime = messageImageMime(message);
      if (imageMime) {
        counts.images += 1;
        publishProgress('تم اكتشاف صورة؛ بدء تجهيزها للتحليل');
        const outcome = await processTelegramImage(message, chat, job.analysis_depth || 'deep', (event) => {
          publishProgress(event.message || event.stage || 'تحليل الصورة');
        });
        if (outcome.kind === 'indexed') pendingAssets.push(outcome);
        else counts.skipped += 1;
      } else {
        publishProgress('فحص رسالة لا تحتوي على صورة');
      }
      lowestProcessedId = lowestProcessedId === null ? Number(message.id) : Math.min(lowestProcessedId, Number(message.id));
      lowestProcessedDate = messageDate.toISOString();
      publishProgress('اكتمل فحص الرسالة');
      if (maxMessages !== 0 && counts.scanned >= maxMessages) break;
    }

    // Persist the embedding rows and previews after each bounded ten-message page.
    if (pendingAssets.length) {
      publishProgress(`حفظ متجهات ${pendingAssets.length} صورة في قاعدة البيانات`);
      const ingestStartedAt = now();
      const ingestResult = await api('/api/assets/ingest-batch', {
        method: 'POST',
        body: { assets: pendingAssets.map((item) => item.assetPayload) },
      });
      publishProgress(`اكتمل حفظ المتجهات خلال ${((now() - ingestStartedAt) / 1000).toFixed(1)} ث`);
      if (!Array.isArray(ingestResult.asset_ids) || ingestResult.asset_ids.length !== pendingAssets.length) {
        throw new Error('لم تُرجع قاعدة البيانات معرفات كل الصور المفهرسة');
      }
      for (let offset = 0; offset < pendingAssets.length; offset += 4) {
        const chunk = pendingAssets.slice(offset, offset + 4);
        publishProgress(`رفع معاينات الصور ${Math.min(offset + chunk.length, pendingAssets.length)} / ${pendingAssets.length}`);
        const previewStartedAt = now();
        await Promise.all(chunk.map(async (item, index) => {
          const assetId = ingestResult.asset_ids[offset + index];
          const form = new FormData();
          form.append('file', item.thumbnailRecord.blob, 'preview.jpg');
          await api(`/api/assets/${assetId}/preview`, { method: 'PUT', body: form });
          await localStore.putThumbnail(item.assetKey, item.thumbnailRecord);
        }));
        publishProgress(`اكتمل رفع المعاينات خلال ${((now() - previewStartedAt) / 1000).toFixed(1)} ث`);
      }
      counts.indexed += pendingAssets.length;
    }

    if (lowestProcessedId !== null) {
      cursor = lowestProcessedId;
      lastDate = lowestProcessedDate;
      publishProgress('حفظ نقطة الاستئناف');
      const checkpointStartedAt = now();
      await checkpoint(jobId, chat, {
        last_message_id: cursor,
        last_message_date: lastDate,
        scanned_count: counts.scanned, image_count: counts.images,
        indexed_count: counts.indexed, skipped_count: counts.skipped,
        status: state.pauseRequested ? 'paused' : 'running',
      });
      publishProgress(`حُفظت الدفعة ونقطة الاستئناف خلال ${((now() - checkpointStartedAt) / 1000).toFixed(1)} ث`);
    }
    if (state.pauseRequested || reachedBoundary || messages.length < pageLimit || (maxMessages !== 0 && counts.scanned >= maxMessages)) break;
  }
  return { counts, paused: state.pauseRequested, completed: !state.pauseRequested, cursor, lastDate };
}

async function scanJob(jobId) {
  if (state.workerBusy || state.referenceAnalysisRunning || state.referencePollBusy) {
    throw new Error('اللابتوب ينفّذ عملية تحليل أخرى بالفعل.');
  }
  if (!state.client || !(await state.client.checkAuthorization())) throw new Error('جلسة Telegram غير متصلة. أعد الاتصال أولًا.');
  state.workerBusy = true;
  let jobResult;
  try {
    jobResult = await api(`/api/jobs/${jobId}`);
  } catch (error) {
    state.workerBusy = false;
    throw error;
  }
  const job = jobResult.job;
  const checkpointByChat = new Map(job.chats.map((item) => [String(item.chat_id), item]));
  const chats = job.selected_chat_ids.map((id) => state.dialogs.find((item) => item.id === String(id)) || { id: String(id), title: `Chat ${id}` });
  state.pauseRequested = state.hostStopping;
  $('start-scan').disabled = true;
  $('pause-scan').disabled = false;
  $('resume-scan').classList.add('hidden');
  $('scan-progress').classList.remove('hidden');
  $('scan-label').textContent = 'الفحص يعمل — سيتم الحفظ بعد كل دفعة';
  const aggregate = { scanned: 0, images: 0, indexed: 0, skipped: 0 };
  try {
    for (let index = 0; index < chats.length; index++) {
      const chat = chats[index];
      const existing = checkpointByChat.get(chat.id);
      let perChat;
      if (existing?.status === 'completed') {
        perChat = {
          scanned: Number(existing.scanned_count || 0), images: Number(existing.image_count || 0),
          indexed: Number(existing.indexed_count || 0), skipped: Number(existing.skipped_count || 0),
        };
      } else {
        const response = await scanOneChat(jobId, chat, existing, job, { completedCounts: aggregate, totalChats: chats.length });
        perChat = response.counts;
        if (response.paused) {
          Object.keys(aggregate).forEach((key) => { aggregate[key] += perChat[key]; });
          $('scan-label').textContent = 'توقف مؤقتًا — نقطة الاستئناف محفوظة';
          await api(`/api/jobs/${jobId}/status`, { method: 'PATCH', body: { status: 'paused' } });
          await localStore.putState('active-job', jobId);
          updateScanProgress(aggregate, chat.title, getTelegramScanProgressPercent({ completedMessages: aggregate.scanned, maxMessages: Number(job.max_messages || 0), totalChats: chats.length }) ?? Math.round(index / chats.length * 100));
          $('resume-scan').classList.remove('hidden');
          return;
        }
        await checkpoint(jobId, chat, {
          last_message_id: response.cursor || null,
          last_message_date: response.lastDate || null,
          scanned_count: perChat.scanned, image_count: perChat.images,
          indexed_count: perChat.indexed, skipped_count: perChat.skipped,
          status: 'completed',
        });
      }
      Object.keys(aggregate).forEach((key) => { aggregate[key] += perChat[key]; });
      updateScanProgress(aggregate, chat.title, getTelegramScanProgressPercent({ completedMessages: aggregate.scanned, maxMessages: Number(job.max_messages || 0), totalChats: chats.length }) ?? Math.round((index + 1) / chats.length * 100), `الرسائل المفحوصة: ${aggregate.scanned}`, 'اكتملت المجموعة الحالية');
      await localStore.putState('scan-totals', aggregate);
    }
    await api(`/api/jobs/${jobId}/status`, { method: 'PATCH', body: { status: 'completed' } });
    await localStore.deleteState('active-job');
    $('scan-label').textContent = 'اكتمل الفحص';
    $('scan-percent').textContent = '100%';
    $('scan-bar').style.width = '100%';
    notify(`اكتمل الفحص. تمت فهرسة ${aggregate.indexed} صورة.`, 'success');
  } catch (error) {
    state.pauseRequested = true;
    await api(`/api/jobs/${jobId}/status`, { method: 'PATCH', body: { status: 'paused' } }).catch(() => {});
    await localStore.putState('active-job', jobId);
    $('scan-label').textContent = 'توقف بسبب خطأ — يمكنك الاستئناف';
    $('resume-scan').classList.remove('hidden');
    notify(error.message || 'توقف الفحص بسبب خطأ', 'error');
  } finally {
    state.workerBusy = false;
    state.activeJobId = null;
    state.pauseRequested = false;
    $('start-scan').disabled = state.selectedChats.size === 0;
    $('pause-scan').disabled = true;
  }
}

async function startFullDeepReindex() {
  if (state.workerBusy || state.referenceAnalysisRunning || state.referencePollBusy) {
    return notify('أوقف عملية التحليل الحالية قبل إعادة بناء الفهرس.', 'error');
  }
  if (!state.selectedChats.size) {
    return notify('حدد مجموعات Telegram التي تريد إعادة فهرستها أولًا.', 'error');
  }
  if (!state.client || !(await state.client.checkAuthorization())) {
    return notify('أعد اتصال Telegram على هذا اللابتوب قبل إعادة الفهرسة.', 'error');
  }
  state.modaReady = state.modaAvailable ? await checkModaModel() : false;
  if (!state.modaReady) {
    return notify('لا يمكن إعادة بناء فهرس MODA: استورد نموذج MODA وتأكد من جاهزيته على هذا الجهاز أولًا.', 'error');
  }
  const confirmed = window.confirm(
    'سيعاد فحص كل الرسائل المتاحة في المجموعات المحددة من الأحدث إلى الأقدم، مع FashionCLIP وMODA وFlorence-2 وSigLIP، ثم ستعاد معالجة كل الصور المرجعية لضمان توافق متجه الاستعلام مع النموذج. قد تستغرق العملية وقتًا طويلًا. صور Telegram الأصلية تبقى على الجهاز؛ يُرسل الفهرس والمتجهات والمعاينات المصغرة فقط. هل تبدأ؟',
  );
  if (!confirmed) return;
  $('scan-analysis-depth').value = 'deep';
  $('scan-limit').value = '0';
  $('scan-since').value = '';
  await startNewScan();
  // A full corpus rebuild must update query/reference vectors as well as Telegram candidates.
  let referencesQueued = 0;
  for (const item of state.references.slice()) {
    try {
      await api('/api/references/' + encodeURIComponent(item.id) + '/analysis', {
        method: 'PATCH', body: { status: 'pending', error: null },
      });
      item.analysis_status = 'pending';
      item.analysis_error = null;
      referencesQueued += 1;
    } catch (error) {
      notify('تعذر تجهيز الصورة المرجعية ' + (item.name || item.id) + ' لإعادة التحليل: ' + error.message, 'error');
    }
  }
  renderReferences();
  if (referencesQueued) await analyzeReferences();
}

async function startNewScan() {
  const selected = Array.from(state.selectedChats).map(Number);
  if (!selected.length) return notify('حدد مجموعة واحدة على الأقل.', 'error');
  const analysisDepth = $('scan-analysis-depth').value;
  if (!isMobileAnalysisDevice() && analysisDepth === 'deep') {
    state.modaReady = state.modaAvailable ? await checkModaModel() : false;
    state.safetyReady = state.safetyAvailable ? await checkImageSafetyModel() : false;
    if (state.modaAvailable && !state.modaReady) {
      notify('تعذر تحميل MODA من التخزين المحلي؛ سيستمر الفحص دون متجه MODA.', 'error');
    }
  } else if (analysisDepth === 'fast') {
    state.modaReady = false;
    state.safetyReady = false;
  }
  const requestedSince = $('scan-since').value ? new Date(`${$('scan-since').value}T00:00:00`).toISOString() : null;
  const response = await api('/api/jobs', {
    method: 'POST',
    body: {
      title: `Telegram Visual Search · ${new Date().toLocaleString('ar-EG')}`,
      search_mode: $('search-mode').value,
      selected_chat_ids: selected,
      requested_since: requestedSince,
      top_k: Number($('result-limit').value),
      max_messages: Number($('scan-limit').value),
      analysis_depth: analysisDepth,
    },
  });
  state.activeJobId = response.job_id;
  await localStore.putState('active-job', response.job_id);
  if (isMobileAnalysisDevice()) {
    $('scan-progress').classList.remove('hidden');
    $('scan-label').textContent = 'المهمة في قائمة انتظار اللابتوب';
    $('resume-scan').classList.remove('hidden');
    notify('تم إرسال المهمة إلى اللابتوب. سيبدأ التحليل عندما يكون جهاز المعالجة متصلًا.', 'success');
    monitorQueuedJob(response.job_id).catch((error) => console.warn('Job monitor stopped', error));
    return;
  }
  await scanJob(response.job_id);
}

async function resumeSavedJob() {
  const jobId = await localStore.getState('active-job');
  if (!jobId) return notify('لا توجد مهمة محفوظة للاستئناف.', 'error');
  const data = await api(`/api/jobs/${jobId}`);
  state.activeJobId = jobId;
  state.selectedChats = new Set(data.job.selected_chat_ids.map(String));
  renderChats();
  if (data.job.status === 'completed') {
    await localStore.deleteState('active-job');
    state.activeJobId = null;
    return notify('المهمة محفوظة بالفعل بحالة مكتملة.', 'success');
  }
  if (isMobileAnalysisDevice()) {
    if (data.job.status === 'paused') {
      await api(`/api/jobs/${jobId}/status`, { method: 'PATCH', body: { status: 'queued' } });
      $('scan-label').textContent = 'تمت إعادة المهمة إلى قائمة انتظار اللابتوب';
      notify('تم إرسال طلب الاستئناف إلى اللابتوب.', 'success');
    } else if (data.job.status === 'running') {
      $('scan-label').textContent = data.job.pause_requested
        ? 'الإيقاف قيد التنفيذ على اللابتوب'
        : 'المهمة تعمل بالفعل على اللابتوب';
    } else if (data.job.status !== 'queued') {
      return notify('هذه المهمة لا يمكن استئنافها. أنشئ مهمة جديدة.', 'error');
    }
    monitorQueuedJob(jobId).catch((error) => console.warn('Job monitor stopped', error));
    return;
  }
  if (data.job.status === 'paused') {
    await api(`/api/jobs/${jobId}/status`, { method: 'PATCH', body: { status: 'queued' } });
  }
  if (data.job.analysis_depth === 'deep') {
    state.modaReady = state.modaAvailable ? await checkModaModel() : false;
    state.safetyReady = state.safetyAvailable ? await checkImageSafetyModel() : false;
  } else {
    state.modaReady = false;
    state.safetyReady = false;
  }
  await scanJob(jobId);
}

function formatModelIndexCoverage(modelKey, coverage) {
  if (!coverage) return 'تغطية فهرس النموذج غير متاحة';
  const label = modelKey === MODA_MODEL_KEY ? 'MODA' : 'FashionCLIP';
  const indexed = Number(coverage.global_indexed_assets || 0);
  const total = Number(coverage.candidate_asset_count || 0);
  const percent = Number(coverage.global_coverage_percent || 0).toFixed(1);
  const attributes = Number(coverage.deep_attribute_coverage_percent || 0).toFixed(1);
  const newest = coverage.newest_message_date
    ? new Date(coverage.newest_message_date).toLocaleDateString('ar-EG')
    : 'غير معروف';
  const partial = total > indexed ? ' · الفهرس جزئي؛ توجد صور لم تُفهرس بهذا النموذج' : '';
  return `${label}: ${indexed}/${total} صورة (${percent}%) · تغطية السمات العميقة ${attributes}% · أحدث صورة مفهرسة ${newest}${partial}`;
}

async function runSearch() {
  state.blindReviewMode = false;
  state.reviewSessionPayload = null;
  state.reviewSessionId = null;
  $('blind-review-start').disabled = true;
  $('blind-review-start').textContent = 'بدء المراجعة البشرية المعماة';
  const reference = state.references.find((item) => item.id === $('query-reference').value);
  const modelKey = $('search-model').value;
  if (!referenceHasModel(reference, modelKey)) {
    return notify('الصورة المرجعية لا تحتوي على متجهات للنموذج المحدد. حلّل الصورة على اللابتوب أو اختر مرجعًا آخر.', 'error');
  }
  const button = $('run-search');
  busy(button, true, 'جارٍ البحث البصري…');
  try {
    const selectedChatIds = Array.from(state.selectedChats).map(Number);
    const [response, coverageResponse] = await Promise.all([
      api(`/api/references/${encodeURIComponent(reference.id)}/search`, {
        method: 'POST',
        body: {
          model_key: modelKey,
          selected_chat_ids: selectedChatIds,
          search_mode: $('search-mode').value,
          top_k: Number($('result-limit').value),
          min_score: Number($('min-ranking-score').value || 0),
        },
      }),
      api(`/api/references/${encodeURIComponent(reference.id)}/coverage`, {
        method: 'POST',
        body: { selected_chat_ids: selectedChatIds },
      }).catch(() => null),
    ]);
    const modelCoverage = coverageResponse?.models?.find((model) => model.model_key === modelKey)?.coverage || null;
    state.comparisonMode = false;
    state.results = response.items || [];
    state.currentMode = response.mode;
    $('results-model-badge').textContent = modelKey === 'moda_fashion_distilled_512d_v1'
      ? 'MODA Fashion Distilled 512D' : 'FashionCLIP 512D';
    state.searchDiagnostics = { ...(response.diagnostics || {}), index_coverage: modelCoverage };
    const scope = response.scope === 'all_indexed_chats'
      ? 'كل المجموعات المفهرسة'
      : `${state.selectedChats.size} مجموعة محددة`;
    const diagnostics = response.diagnostics || {};
    const filterSummary = diagnostics.filter_applied
      ? `اجتاز شرط النمط ${diagnostics.eligible_count} من ${diagnostics.candidate_count} مرشحًا`
      : `تطابق بصري من ${diagnostics.candidate_count} مرشحًا`;
    $('results-meta').textContent = `${response.count} نتيجة · ${filterSummary} · ${scope} · ${formatModelIndexCoverage(modelKey, modelCoverage)} · ${response.model_key} · الدرجة إشارة ترتيب وليست احتمالًا.`;
    await renderResults(reference);
    showTab('results');
  } catch (error) {
    notify(error.message || 'فشل البحث', 'error');
  } finally { busy(button, false); }
}

function collapseExactDuplicateReviewCandidates(items) {
  const byFamily = new Map();
  const representativeByAssetId = new Map();
  for (const item of items || []) {
    const assetId = Number(item.asset_id);
    const digest = String(item.sha256 || '').trim().toLowerCase();
    const key = /^[a-f0-9]{64}$/.test(digest) ? `sha256:${digest}` : `asset:${assetId}`;
    const existing = byFamily.get(key);
    if (!existing) {
      byFamily.set(key, { ...item, duplicate_family_key: key, duplicate_count: 1, duplicate_asset_ids: [assetId] });
      continue;
    }
    existing.duplicate_count += 1;
    existing.duplicate_asset_ids.push(assetId);
    if (assetId < Number(existing.asset_id)) {
      const count = existing.duplicate_count;
      const ids = existing.duplicate_asset_ids;
      Object.assign(existing, item, { duplicate_family_key: key, duplicate_count: count, duplicate_asset_ids: ids });
    }
  }
  const representatives = Array.from(byFamily.values());
  for (const family of representatives) {
    for (const assetId of family.duplicate_asset_ids) {
      representativeByAssetId.set(Number(assetId), Number(family.asset_id));
    }
  }
  const remapIds = (values) => {
    const seen = new Set();
    const mapped = [];
    for (const value of values || []) {
      const representative = representativeByAssetId.get(Number(value));
      if (representative == null || seen.has(representative)) continue;
      seen.add(representative);
      mapped.push(representative);
    }
    return mapped;
  };
  return { items: representatives, representativeByAssetId, remapIds };
}

function shuffleReviewCandidates(items) {
  const shuffled = items.slice();
  for (let index = shuffled.length - 1; index > 0; index -= 1) {
    const random = new Uint32Array(1);
    crypto.getRandomValues(random);
    const swap = random[0] % (index + 1);
    [shuffled[index], shuffled[swap]] = [shuffled[swap], shuffled[index]];
  }
  return shuffled;
}

async function restoreBlindReviewSession() {
  const saved = await localStore.getState('blind-review-session');
  if (!saved?.session_id) return false;
  try {
    const response = await api('/api/evaluation/sessions/' + encodeURIComponent(saved.session_id));
    if (!response.ok || !response.review_candidate_items?.length) {
      throw new Error('جلسة المراجعة لا تحتوي على مرشحين قابلين للاستعادة.');
    }
    state.reviewSessionId = response.session_id;
    state.reviewPoolSha256 = response.candidate_pool_sha256;
    state.reviewCandidates = response.review_candidate_items;
    state.blindReviewOrder = response.review_candidate_order_ids.map(Number);
    state.blindReviewedCandidateIds = new Set((response.reviewed_candidate_asset_ids || []).map(Number));
    state.currentMode = response.search_mode;
    state.blindReviewMode = true;
    state.reviewSessionPayload = {
      reference_key: response.reference_key,
      query_family_id: response.query_family_id,
      search_mode: response.search_mode,
      min_score_threshold: response.min_score_threshold,
    };
    $('query-reference').value = response.reference_key;
    $('search-mode').value = response.search_mode;
    $('min-ranking-score').value = String(response.min_score_threshold ?? 0);
    const reference = state.references.find((item) => item.id === response.reference_key);
    if (!reference) throw new Error('الصورة المرجعية المرتبطة بالجلسة لم تعد موجودة.');
    const imageResponse = await fetch(
      '/api/references/' + encodeURIComponent(response.reference_key) + '/image',
      { credentials: 'same-origin', cache: 'no-store' },
    );
    if (!imageResponse.ok) throw new Error('تعذر استعادة الصورة المرجعية لجلسة المراجعة.');
    if (state.blindReferenceObjectUrl) URL.revokeObjectURL(state.blindReferenceObjectUrl);
    state.blindReferenceObjectUrl = URL.createObjectURL(await imageResponse.blob());
    $('blind-review-start').disabled = false;
    $('blind-review-start').textContent = 'إنهاء المراجعة المعماة';
    $('results-model-badge').textContent = 'مراجعة بشرية معماة';
    $('results-meta').textContent =
      'استُعيدت جلسة المراجعة · ' + state.blindReviewedCandidateIds.size + '/'
      + state.blindReviewOrder.length + ' تقييمات محفوظة · ترتيب العرض الأصلي محفوظ.';
    await renderResults(reference);
    showTab('results');
    return true;
  } catch (error) {
    console.warn('Could not restore blind review session', error);
    notify(error.message || 'تعذر استعادة جلسة المراجعة المعماة.', 'error');
    return false;
  }
}

async function toggleBlindReview() {
  const button = $('blind-review-start');
  if (state.blindReviewMode) {
    state.blindReviewMode = false;
    button.textContent = 'استكمال المراجعة البشرية المعماة';
    const complete = state.blindReviewedCandidateIds.size === state.blindReviewOrder.length;
    if (complete) {
      await localStore.deleteState('blind-review-session');
      state.reviewSessionPayload = null;
      button.disabled = true;
      button.textContent = 'اكتملت المراجعة';
      notify('اكتملت المراجعة. الأحكام محفوظة وأصبحت الجلسة مؤهلة للتصدير.', 'success');
    } else {
      notify('أوقفت العرض مؤقتًا. الجلسة وترتيب المرشحين والأحكام السابقة محفوظة ويمكن استكمالها بعد إعادة فتح التطبيق.');
    }
    const reference = state.references.find((entry) => entry.id === $('query-reference').value);
    if (reference) await renderResults(reference);
    return;
  }
  if (state.reviewSessionId) {
    const saved = await localStore.getState('blind-review-session');
    if (saved?.session_id) {
      const restored = await restoreBlindReviewSession();
      if (restored) return;
    }
  }
  if (!state.reviewSessionPayload || !state.reviewCandidates.length) {
    return notify('نفّذ مقارنة FashionCLIP وMODA أولًا، وتأكد من توفر متجهات المرجع للنموذجين.', 'error');
  }
  busy(button, true, 'إنشاء جلسة المراجعة…');
  try {
    const order = shuffleReviewCandidates(
      state.reviewCandidates.map((item) => Number(item.asset_id)),
    );
    state.reviewSessionPayload.review_candidate_order_ids = order;
    const session = await api('/api/evaluation/sessions', {
      method: 'POST',
      body: state.reviewSessionPayload,
    });
    state.reviewSessionId = session.session_id;
    state.reviewPoolSha256 = session.candidate_pool_sha256;
    state.blindReviewOrder = order;
    state.blindReviewedCandidateIds = new Set();
    await localStore.putState('blind-review-session', {
      session_id: session.session_id,
      reference_key: state.reviewSessionPayload.reference_key,
      saved_at: new Date().toISOString(),
    });
    const reviewReferenceKey = encodeURIComponent(state.reviewSessionPayload.reference_key);
    const referenceResponse = await fetch(
      '/api/references/' + reviewReferenceKey + '/image',
      { credentials: 'same-origin', cache: 'no-store' },
    );
    if (!referenceResponse.ok) throw new Error('تعذر تحميل صورة المرجع لعرض المراجعة المعماة.');
    if (state.blindReferenceObjectUrl) URL.revokeObjectURL(state.blindReferenceObjectUrl);
    state.blindReferenceObjectUrl = URL.createObjectURL(await referenceResponse.blob());
    state.currentMode = state.reviewSessionPayload.search_mode;
    state.blindReviewMode = true;
    button.textContent = 'إنهاء المراجعة المعماة';
    $('results-model-badge').textContent = 'مراجعة بشرية معماة';
    $('results-meta').textContent =
      'مراجعة معماة بدأت · ' + session.candidate_count + ' مرشحًا · قيّم جميع المرشحين حتى تُحتسب الجلسة.';
    const reference = state.references.find((entry) => entry.id === state.reviewSessionPayload.reference_key);
    if (reference) await renderResults(reference);
  } catch (error) {
    notify(error.message || 'تعذر إنشاء جلسة المراجعة المعماة', 'error');
  } finally {
    busy(button, false);
  }
}

async function runCompareSearch() {
  if (await localStore.getState('blind-review-session')) {
    return notify('لديك جلسة مراجعة معماة غير مكتملة. استكملها أو أنهِها قبل بدء مقارنة جديدة.', 'error');
  }
  const reference = state.references.find((item) => item.id === $('query-reference').value);
  if (!reference) return notify('اختر صورة مرجعية أولًا.', 'error');
  const button = $('run-compare');
  busy(button, true, 'مقارنة FashionCLIP وMODA…');
  state.blindReviewMode = false;
  state.reviewSessionId = null;
  state.reviewPoolSha256 = null;
  state.reviewSessionPayload = null;
  state.blindReviewedCandidateIds = new Set();
  $('blind-review-start').disabled = true;
  $('blind-review-start').textContent = 'بدء المراجعة البشرية المعماة';
  try {
    const selectedChatIds = Array.from(state.selectedChats).map(Number);
    const [response, coverageResponse] = await Promise.all([
      api('/api/references/' + encodeURIComponent(reference.id) + '/compare', {
        method: 'POST',
        body: {
          selected_chat_ids: selectedChatIds,
          search_mode: $('search-mode').value,
          top_k: Number($('result-limit').value),
          min_score: Number($('min-ranking-score').value || 0),
        },
      }),
      api('/api/references/' + encodeURIComponent(reference.id) + '/coverage', {
        method: 'POST',
        body: { selected_chat_ids: selectedChatIds },
      }).catch(() => null),
    ]);
    const coverageByModel = new Map((coverageResponse?.models || []).map((model) => [model.model_key, model.coverage]));
    state.currentMode = $('search-mode').value;
    const byModelKey = new Map((response.models || []).map((model) => [model.model_key, model]));
    const reviewFamilies = collapseExactDuplicateReviewCandidates(response.review_candidate_items || []);
    state.reviewCandidates = reviewFamilies.items;
    const fashionclip = byModelKey.get('fashionclip2_vision_512_v1');
    const moda = byModelKey.get('moda_fashion_distilled_512d_v1');
    state.comparisonMode = true;
    $('results-model-badge').textContent = 'مقارنة FashionCLIP + MODA';
    state.searchDiagnostics = (response.models || []).map((model) => ({
      label: model.label,
      diagnostics: { ...(model.diagnostics || {}), index_coverage: coverageByModel.get(model.model_key) || null },
    }));
    state.results = [];
    const lines = [];
    for (const model of response.models || []) {
      if (!model.available) {
        lines.push(model.label + ': المتجه المرجعي غير مفهرس');
        continue;
      }
      const diagnostics = model.diagnostics || {};
      lines.push(model.label + ': ' + model.count + ' نتيجة (' + (diagnostics.eligible_count ?? model.count)
        + '/' + (diagnostics.candidate_count ?? '?') + ' اجتازوا النمط) · '
        + formatModelIndexCoverage(model.model_key, coverageByModel.get(model.model_key) || null));
      state.results.push(...(model.items || []).map((item) => ({
        ...item,
        comparison_model_key: model.model_key,
        comparison_model_label: model.label,
      })));
    }
    if (fashionclip?.available && moda?.available && state.reviewCandidates.length) {
      const candidateIds = state.reviewCandidates.map((item) => Number(item.asset_id)).sort((left, right) => left - right);
      state.reviewSessionPayload = {
        reference_key: reference.id,
        query_family_id: reference.sha256
          ? `sha256:${String(reference.sha256).toLowerCase()}`
          : `reference:${reference.id}`,
        search_mode: $('search-mode').value,
        min_score_threshold: Number($('min-ranking-score').value || 0),
        candidate_pool_candidate_ids: candidateIds,
        fashionclip_retrieved_candidate_ids: reviewFamilies.remapIds(fashionclip.retrieved_candidate_asset_ids || []),
        moda_retrieved_candidate_ids: reviewFamilies.remapIds(moda.retrieved_candidate_asset_ids || []),
        fashionclip_ranked_candidate_ids: reviewFamilies.remapIds(fashionclip.ranked_candidate_ids || []),
        moda_ranked_candidate_ids: reviewFamilies.remapIds(moda.ranked_candidate_ids || []),
        fashionclip_model_revision: fashionclip.model_revision,
        fashionclip_preprocessing_key: fashionclip.preprocessing_key,
        moda_model_revision: moda.model_revision,
        moda_preprocessing_key: moda.preprocessing_key,
      };
      $('blind-review-start').disabled = false;
      $('blind-review-start').textContent = 'بدء المراجعة البشرية المعماة';
    }
    const scope = response.scope === 'all_indexed_chats'
      ? 'كل المجموعات المفهرسة'
      : state.selectedChats.size + ' مجموعة محددة';
    $('results-meta').textContent = 'مقارنة على نفس الصورة والنطاق · ' + scope + ' · ' + lines.join(' | ');
    await renderResults(reference);
    showTab('results');
  } catch (error) {
    notify(error.message || 'فشلت مقارنة محركي البحث', 'error');
  } finally {
    busy(button, false);
  }
}

function appendText(parent, tag, text, className = '') {
  const element = document.createElement(tag);
  element.textContent = text ?? '';
  if (className) element.className = className;
  parent.append(element);
  return element;
}

function renderAnalysisDetails(parent, analysis) {
  if (!analysis) return;
  const safety = analysis.safety_analysis || analysis.attributes?.safety_analysis;
  const audience = analysis.attributes?.target_audience_analysis;
  if (!analysis.detailed_description && !analysis.caption && !safety && !audience) return;
  const details = document.createElement('details');
  details.className = 'analysis-details';
  const summary = document.createElement('summary');
  summary.textContent = 'الوصف والتحليل البصري التفصيلي';
  details.append(summary);
  if (analysis.detailed_description || analysis.caption) {
    const body = document.createElement('pre');
    body.textContent = analysis.detailed_description || analysis.caption;
    details.append(body);
  }
  if (audience) {
    const line = document.createElement('p');
    line.textContent = 'الفئة المستهدفة للملابس: ' + (audience.category || 'unknown')
      + ' · هذه فئة المنتج وليست تحديدًا لهوية الشخص في الصورة.';
    details.append(line);
  }
  if (safety) {
    const line = document.createElement('p');
    line.textContent = 'تصنيف سلامة الصورة: ' + safety.classification
      + ' · NSFL ' + Number(safety.scores?.NSFL ?? 0).toFixed(3)
      + ' · NSFW ' + Number(safety.scores?.NSFW ?? 0).toFixed(3)
      + ' · SFW ' + Number(safety.scores?.SFW ?? 0).toFixed(3)
      + (safety.manual_review_suggested ? ' · يحتاج مراجعة بشرية' : '');
    details.append(line);
  }
  const scores = analysis.attributes?.attribute_scores || {};
  for (const [key, title] of Object.entries({ categories: 'الفئات', colors: 'الألوان', fit_and_cut: 'القَصّة والـFit', lengths_and_sleeves: 'الطول والأكمام', neckline_and_construction: 'الرقبة والتفاصيل', fabric_appearance: 'مظهر الخامة', patterns: 'النقشات' })) {
    const entries = (scores[key] || []).slice(0, 4);
    if (!entries.length) continue;
    const line = document.createElement('p');
    line.textContent = `${title}: ${entries.map((entry) => `${entry.label} (${Number(entry.score).toFixed(2)})`).join('، ')}`;
    details.append(line);
  }
  parent.append(details);
}

async function renderResults(reference) {
  const target = $('results-grid');
  target.replaceChildren();
  const blind = state.blindReviewMode;
  const orderedBlindItems = blind
    ? state.blindReviewOrder.map((assetId, order) => ({
        item: state.reviewCandidates.find((candidate) => Number(candidate.asset_id) === Number(assetId)),
        order,
      })).filter(({ item }) => item && !state.blindReviewedCandidateIds.has(Number(item.asset_id)))
    : [];
  const renderItems = blind ? orderedBlindItems : state.results.map((item, order) => ({ item, order }));
  if (!renderItems.length) {
    const empty = document.createElement('p');
    empty.className = 'empty-state';
    if (blind && state.blindReviewOrder.length
        && state.blindReviewedCandidateIds.size === state.blindReviewOrder.length) {
      empty.textContent = 'اكتملت المراجعة البشرية لكل المرشحين. هذه الجلسة أصبحت مؤهلة للتصدير إلى مجموعة التقييم.';
    } else {
      const diagnostic = Array.isArray(state.searchDiagnostics)
        ? state.searchDiagnostics.find((item) => item.diagnostics?.message_ar)?.diagnostics?.message_ar
        : state.searchDiagnostics?.message_ar;
      empty.textContent = diagnostic || 'لا توجد نتائج اجتازت نمط البحث الحالي. راجع اكتمال بيانات الملابس أو وسّع نطاق الفهرس.';
    }
    target.append(empty);
    return;
  }
  if (blind) {
    const referencePanel = document.createElement('section');
    referencePanel.className = 'card inset blind-reference-panel';
    appendText(referencePanel, 'h3', 'الصورة المرجعية');
    if (state.blindReferenceObjectUrl) {
      const referenceImage = document.createElement('img');
      referenceImage.src = state.blindReferenceObjectUrl;
      referenceImage.alt = 'Reference image for blind visual-search review';
      referenceImage.className = 'blind-reference-image';
      referenceImage.loading = 'eager';
      referencePanel.append(referenceImage);
    }
    appendText(referencePanel, 'p', 'قيّم كل مرشح مقارنة بهذه الصورة. ترتيب المرشحين عشوائي، ولا تظهر أسماء النماذج أو درجاتها.');
    target.append(referencePanel);
    const progress = appendText(
      target, 'p',
      `مراجعة معماة · ${state.blindReviewedCandidateIds.size}/${state.blindReviewOrder.length} تم تقييمهم · ترتيب الصور عشوائي ولا يعرض ترتيب أو درجات أي نموذج.`,
      'fine-print',
    );
  }
  let lastComparisonModel = null;
  for (const { item, order } of renderItems) {
    if (!blind && item.comparison_model_key && item.comparison_model_key !== lastComparisonModel) {
      lastComparisonModel = item.comparison_model_key;
      appendText(target, 'h3', item.comparison_model_label, 'results-group-title');
    }
    const card = document.createElement('article');
    card.className = 'result-card';
    card.dataset.assetKey = item.asset_key;
    const image = document.createElement('img');
    image.alt = blind ? `Blind review candidate ${order + 1}` : `Telegram result ${item.chat_title || ''}`;
    image.loading = 'lazy';
    const thumbnailData = await localStore.getThumbnail(item.asset_key);
    if (isFreshThumbnailCache(thumbnailData, item.sha256)) {
      image.src = URL.createObjectURL(thumbnailData.blob);
    } else {
      if (thumbnailData) await localStore.deleteThumbnail(item.asset_key).catch(() => {});
      image.onerror = () => {
        image.onerror = null;
        image.src = '/static/icon.svg';
      };
      image.src = buildVersionedPreviewUrl(item.asset_id, item.sha256);
    }
    const copy = document.createElement('div');
    copy.className = 'result-copy';
    if (blind) {
      appendText(copy, 'h3', `مرشح ${order + 1}`);
      appendText(copy, 'p', 'قيّم التشابه مع صورة المرجع فقط. لا تظهر هنا أسماء المحركات أو درجات الترتيب.');
    } else {
      appendText(copy, 'h3', item.chat_title || 'Telegram message');
      appendText(copy, 'p', item.message_caption || 'لا يوجد نص مصاحب.');
      appendText(copy, 'p', item.message_date ? new Date(item.message_date).toLocaleString('ar-EG') : `Message ${item.message_id}`);
      renderAnalysisDetails(copy, item.annotation_json);
      appendText(copy, 'span', `Ranking ${Number(item.ranking_score).toFixed(3)}`, 'score');
      const fit = item.score_components || {};
      const fitParts = [
        ['الفئة', fit.attribute_category], ['اللون', fit.attribute_color],
        ['القَصّة', fit.attribute_cut], ['الستايل', fit.attribute_style],
        ['النقشة', fit.attribute_pattern],
      ].filter(([, value]) => Number.isFinite(Number(value)));
      if (fitParts.length) {
        appendText(copy, 'p', 'ملاءمة النمط: ' + fitParts.map(([label, value]) =>
          `${label} ${(Number(value) * 100).toFixed(0)}%`).join(' · '));
      }
      if (Number(item.duplicate_count || 1) > 1) {
        appendText(copy, 'p', `تم تجميع ${item.duplicate_count} نسخ مطابقة بالبايت من صور Telegram.`);
      }
    }
    const actions = document.createElement('div');
    actions.className = 'result-actions';
    if (blind) {
      const relevant = document.createElement('button');
      relevant.className = 'primary';
      relevant.textContent = 'مطابق';
      relevant.addEventListener('click', () => sendFeedback(reference.id, item, 'relevant', order));
      const partial = document.createElement('button');
      partial.className = 'secondary';
      partial.textContent = 'مطابق جزئيًا';
      partial.addEventListener('click', () => sendFeedback(reference.id, item, 'somewhat_relevant', order));
      const irrelevant = document.createElement('button');
      irrelevant.className = 'danger-ghost';
      irrelevant.textContent = 'غير مطابق';
      irrelevant.addEventListener('click', () => sendFeedback(reference.id, item, 'irrelevant', order));
      actions.append(relevant, partial, irrelevant);
    } else {
      const open = document.createElement('a');
      open.href = item.message_url;
      open.target = '_blank';
      open.rel = 'noopener noreferrer';
      open.textContent = 'فتح الرسالة';
      open.className = 'link-button';
      const inspect = document.createElement('button');
      inspect.className = 'secondary';
      inspect.textContent = 'تحليل عميق';
      inspect.disabled = !state.client;
      inspect.title = state.client ? '' : 'التحليل العميق يحتاج اتصال Telegram على هذا الجهاز';
      inspect.addEventListener('click', () => deepInspect(item, reference));
      const relevant = document.createElement('button');
      relevant.className = 'secondary';
      relevant.textContent = 'مطابق';
      relevant.addEventListener('click', () => sendFeedback(reference.id, item, 'relevant'));
      const irrelevant = document.createElement('button');
      irrelevant.className = 'danger-ghost';
      irrelevant.textContent = 'غير مطابق';
      irrelevant.addEventListener('click', () => sendFeedback(reference.id, item, 'irrelevant'));
      actions.append(open);
      if (!isMobileAnalysisDevice()) actions.append(inspect);
      actions.append(relevant, irrelevant);
      for (const source of (item.duplicate_sources || []).slice(1)) {
        if (!source.message_url) continue;
        const extra = document.createElement('a');
        extra.href = source.message_url;
        extra.target = '_blank';
        extra.rel = 'noopener noreferrer';
        extra.className = 'link-button';
        extra.textContent = `رسالة أخرى في ${source.chat_title || 'Telegram'}`;
        actions.append(extra);
      }
    }
    card.append(image, copy, actions);
    target.append(card);
  }
}

async function sendFeedback(referenceKey, item, rating, blindOrder = null) {
  try {
    const body = {
      reference_key: referenceKey,
      candidate_asset_id: item.asset_id,
      rating,
      reason: null,
      search_mode: state.currentMode,
      reviewer_id: 'owner',
    };
    if (state.blindReviewMode) {
      body.review_session_id = state.reviewSessionId;
      body.reviewed_candidate_order = blindOrder;
      body.candidate_pool_sha256 = state.reviewPoolSha256;
    }
    await api('/api/feedback', { method: 'POST', body });
    if (state.blindReviewMode) {
      state.blindReviewedCandidateIds.add(Number(item.asset_id));
      const total = state.blindReviewOrder.length;
      const completed = state.blindReviewedCandidateIds.size;
      $('results-meta').textContent = `مراجعة معماة: ${completed}/${total} مرشحًا تم تقييمهم.`;
      if (completed === total) {
        await localStore.deleteState('blind-review-session');
        state.reviewSessionPayload = null;
        $('blind-review-start').disabled = true;
        $('blind-review-start').textContent = 'اكتملت المراجعة';
        notify('اكتملت مراجعة كل المرشحين. الجلسة أصبحت قابلة للتصدير.', 'success');
      }
      const reference = state.references.find((entry) => entry.id === referenceKey);
      if (reference) await renderResults(reference);
    } else {
      notify(rating === 'relevant' ? 'تم حفظ نتيجة مطابقة.' : 'تم حفظ التقييم البشري.', 'success');
    }
  } catch (error) { notify(error.message, 'error'); }
}

async function deepInspect(item, reference) {
  if (isMobileAnalysisDevice()) {
    return notify('التحليل التفصيلي لصورة النتيجة يتم من اللابتوب فقط.', 'error');
  }
  if (!state.client) return notify('سجّل اتصال Telegram أولًا لتحليل الصورة الأصلية.', 'error');
  try {
    notify(`جارٍ تنزيل الصورة من ${item.chat_title} للتحليل محليًا…`);
    const entity = await state.client.getEntity(Number(item.chat_id));
    const messages = await state.client.getMessages(entity, { ids: Number(item.message_id) });
    const message = messages?.[0];
    if (!message) throw new Error('لم تعد الرسالة متاحة في Telegram');
    const mime = messageImageMime(message);
    if (!mime) throw new Error('الرسالة لم تعد تحتوي على صورة مدعومة');
    const blob = await downloadMessageBlob(message, mime);
    if (!blob) throw new Error('تعذر تنزيل الصورة من Telegram');
    state.modaReady = state.modaAvailable ? await checkModaModel() : false;
    state.safetyReady = state.safetyAvailable ? await checkImageSafetyModel() : false;
    const analysis = await analyzeFashionImage(blob, { deep: true, facets: true, makeCropEmbeddings: true });
    let cached = await localStore.getThumbnail(item.asset_key);
    const globalEmbedding = cached?.globalEmbedding || await embedFashionImage(blob);
    const modaEmbedding = state.modaReady ? await embedModaImage(blob) : (cached?.modaEmbedding || null);
    let safetyAnalysis = null;
    if (state.safetyReady) {
      try { safetyAnalysis = await analyzeImageSafety(blob); }
      catch (error) { console.warn('Image-safety deep inspection failed; keeping analysis results', error); }
    }
    if (safetyAnalysis) analysis.safety_analysis = safetyAnalysis;
    if (!cached?.blob) {
      cached = { ...(cached || {}), blob: await makeThumbnail(blob), globalEmbedding, modaEmbedding, mime_type: mime, byte_size: blob.size, width: analysis.dimensions.width, height: analysis.dimensions.height, sha256: await sha256(blob) };
    }
    const embeddings = [globalEmbedding, ...(modaEmbedding ? [modaEmbedding] : []), ...(analysis.crop_embeddings || [])].map((embedding) => ({
      model_key: embedding.model_key,
      model_revision: embedding.model_revision,
      preprocessing_key: embedding.preprocessing_key,
      embedding_kind: embedding.embedding_kind,
      crop_index: embedding.crop_index ?? -1,
      crop_label: embedding.crop_label ?? null,
      vector: embedding.vector,
      is_l2_normalized: true,
    }));
    await api('/api/assets/ingest', {
      method: 'POST',
      body: {
        source_type: 'telegram_message',
        asset_key: item.asset_key,
        chat_id: Number(item.chat_id),
        message_id: Number(item.message_id),
        chat_title: item.chat_title || '',
        message_date: item.message_date || null,
        message_url: item.message_url,
        message_caption: item.message_caption || '',
        mime_type: cached.mime_type || mime,
        width: cached.width || null,
        height: cached.height || null,
        byte_size: cached.byte_size || blob.size,
        sha256: cached.sha256 || await sha256(blob),
        annotation: analysis,
        attributes: {
          ...(analysis.attributes || {}),
          ...(safetyAnalysis ? { safety_analysis: safetyAnalysis } : {}),
        },
        embeddings,
      },
    });
    item.annotation_json = analysis;
    item.attributes_json = { ...(analysis.attributes || {}), ...(safetyAnalysis ? { safety_analysis: safetyAnalysis } : {}) };
    if (safetyAnalysis) item.safety_analysis = safetyAnalysis;
    await localStore.putThumbnail(item.asset_key, { ...cached, analysis, modaEmbedding, safetyAnalysis });
    const card = Array.from($('results-grid').children).find((node) => node.dataset.assetKey === item.asset_key);
    if (card) {
      const copy = card.querySelector('.result-copy');
      const paragraph = copy?.querySelector('p');
      if (paragraph) paragraph.textContent = analysis.detailed_description || analysis.caption || 'اكتمل التحليل التفصيلي دون وصف نصي.';
      if (copy) {
        copy.querySelector('.analysis-details')?.remove();
        renderAnalysisDetails(copy, analysis);
      }
    }
    notify('اكتمل التحليل التفصيلي وحُفظت السمات. الصورة الأصلية لم تُرفع إلى الخادم.', 'success');
  } catch (error) { notify(error.message || 'فشل التحليل العميق', 'error'); }
}

async function restoreWorkspace(legacyPassphrase = '') {
  $('unlock-panel').classList.add('hidden');
  $('workspace').classList.remove('hidden');
  await restoreReferences();
  const selected = await localStore.getState('selected-chats');
  if (Array.isArray(selected)) state.selectedChats = new Set(selected.map(String));
  const activeJob = await localStore.getState('active-job');
  if (activeJob) $('resume-scan').classList.remove('hidden');
  state.referenceAnalysisAutoPaused = (await localStore.getState('reference-analysis-auto-paused')) === true;

  if (isMobileAnalysisDevice()) {
    document.querySelector('.tab[data-tab="telegram"]')?.classList.add('hidden');
    $('tab-telegram').classList.add('hidden');
    $('tg-badge').textContent = 'على اللابتوب فقط';
    $('tg-name').textContent = 'اتصال Telegram محفوظ على اللابتوب';
    showTab('library');
  } else {
    const vault = await decryptVault(legacyPassphrase);
    if (vault) {
      $('api-id').value = vault.apiId || '';
      $('api-hash').value = vault.apiHash || '';
      if (vault.session) {
        try {
          await hydrateTelegramClient(vault);
          notify('تم استعادة جلسة Telegram تلقائيًا من التخزين المحلي المشفّر.', 'success');
        } catch (error) {
          renderDisconnected();
          notify(error.message, 'error');
        }
      } else {
        renderDisconnected();
        notify('تم استعادة Telegram API ID وAPI HASH. أنشئ QR لإكمال تسجيل الدخول.');
      }
    } else {
      renderDisconnected();
      notify('أدخل Telegram API ID وAPI HASH ثم أنشئ QR لتسجيل الدخول.');
    }
  }

  const meta = await localStore.getState('dialog-meta');
  if (meta && !state.dialogs.length) { state.dialogs = meta; renderChats(); }
  if (!state.dialogs.length) {
    try {
      const remote = await api('/api/telegram/dialogs');
      state.dialogs = remote.items || [];
      renderChats();
    } catch (error) {
      console.warn('Could not restore shared Telegram dialog list', error);
    }
  }
  updateSelectionCount();
  await restoreBlindReviewSession().catch((error) => console.warn('Blind review restoration failed', error));
  if (isMobileAnalysisDevice()) {
    await refreshHostStatus();
    if (!state.hostStatusTimer) state.hostStatusTimer = window.setInterval(refreshHostStatus, 10000);
    if (activeJob) {
      state.activeJobId = activeJob;
      monitorQueuedJob(activeJob).catch((error) => console.warn('Restored job monitor stopped', error));
    }
  } else {
    await startLaptopHost();
    runAutomaticModelStartupChecks().catch((error) => {
      state.modelStartupCheckRunning = false;
      console.error('Automatic model startup checks failed', error);
    });
  }
}

async function autoImportModaModelAtStartup() {
  const status = $('moda-status');
  status.textContent = 'جارٍ التحقق من ONNX + manifest المحفوظين محليًا…';
  try {
    if (await checkModaModel()) {
      state.modaAvailable = true;
      state.modaReady = true;
      status.textContent = 'تم التحقق من ONNX + manifest المحفوظين محليًا · SHA-256 وتهيئة ONNX ناجحان';
      await releaseModaModel();
      renderReferences();
      return true;
    }
  } catch (error) {
    console.warn('Cached MODA startup validation failed', error);
  }

  status.textContent = 'لا توجد نسخة محلية صالحة؛ جارٍ جلب ONNX + manifest من ملفات التطبيق…';
  try {
    const result = await importModaBundleFromUrls();
    state.modaAvailable = true;
    state.modaReady = true;
    status.textContent = 'تم الاستيراد التلقائي والتحقق · '
      + (result.bytes / 1024 / 1024).toFixed(0) + 'MB · SHA-256 · 512D';
    await releaseModaModel();
    renderReferences();
    return true;
  } catch (error) {
    state.modaAvailable = false;
    state.modaReady = false;
    status.textContent = 'تعذر الاستيراد التلقائي: ' + (error?.message || String(error))
      + ' · يبقى الاستيراد اليدوي متاحًا.';
    console.warn('Automatic MODA import is unavailable', error);
    renderReferences();
    return false;
  }
}

let automaticModelStartupPromise = null;

async function runAutomaticModelStartupChecks() {
  if (isMobileAnalysisDevice()) return false;
  if (automaticModelStartupPromise) return automaticModelStartupPromise;
  state.modelStartupCheckRunning = true;
  automaticModelStartupPromise = (async () => {
    try {
      await autoImportModaModelAtStartup();
      // Release the safety session prepared by host startup before loading two large analysis models.
      await releaseImageSafetyModel().catch(() => {});
      return await testAnalysisModels({ automatic: true });
    } finally {
      state.modelStartupCheckRunning = false;
      pollLaptopQueue().catch((error) => console.warn('Queue poll after model startup checks failed', error));
    }
  })();
  return automaticModelStartupPromise;
}

async function unlockApp(event) {
  event.preventDefault();
  const password = $('app-password').value;
  const button = $('unlock-form').querySelector('button');
  busy(button, true, 'جارٍ فتح التطبيق…');
  try {
    await api('/api/auth/unlock', { method: 'POST', body: { password } });
    $('app-password').value = '';
    await restoreWorkspace(password);
  } catch (error) {
    notify(error.message || 'فشل فتح التطبيق', 'error');
  } finally { busy(button, false); }
}

async function refreshChatButton() {
  const button = $('refresh-chats');
  busy(button, true, 'جارٍ تحميل المحادثات…');
  try {
    await loadDialogs();
    notify(`تم تحميل ${state.dialogs.length} مجموعة/قناة.`, 'success');
  } catch (error) { notify(error.message, 'error'); }
  finally { busy(button, false); }
}

async function forgetTelegramSession() {
  const confirm = await askUser('حذف الجلسة المحلية', 'سيتم حذف جلسة Telegram المشفّرة من هذا المتصفح فقط. لن يتم إلغاء الجلسة من أجهزة Telegram الأخرى.', 'اكتب DELETE للتأكيد', 'text');
  if (confirm !== 'DELETE') return;
  try {
    await state.client?.disconnect();
    state.client = null; state.telegramUser = null; state.apiHash = null; state.apiId = null;
    await localStore.clearVault();
    renderDisconnected();
    notify('تم حذف الجلسة المحفوظة على هذا الجهاز فقط. لم يتم تسجيل الخروج من أجهزة Telegram الأخرى.', 'success');
  } catch (error) { notify(error.message, 'error'); }
}

async function disconnectTelegram() {
  await state.client?.disconnect().catch(() => {});
  state.client = null;
  state.telegramUser = null;
  renderDisconnected();
  notify('تم قطع اتصال التطبيق. بيانات الجلسة المشفّرة ما زالت محفوظة على هذا الجهاز.', 'success');
}

async function stopLaptopHostSafely() {
  if (isMobileAnalysisDevice() || !state.hostTimersStarted) return true;
  state.hostStopping = true;
  const startedAt = Date.now();
  const maxWaitMs = 10 * 60 * 1000;

  if (state.workerBusy && state.activeJobId) {
    state.pauseRequested = true;
    $('scan-label').textContent = 'طلب القفل — ينتظر إنهاء الصورة الحالية وحفظ نقطة الاستئناف…';
    notify('لن يُفصل Telegram قبل حفظ نقطة الاستئناف للدفعة الحالية.');
    await api(`/api/jobs/${state.activeJobId}/pause-request`, { method: 'POST', body: {} })
      .catch((error) => console.warn('Could not request a checkpoint before app lock', error));
  }
  if (state.referenceAnalysisRunning) {
    state.referenceAnalysisStopRequested = true;
    notify('جارٍ إيقاف تحليل المراجع عند الحد الآمن التالي قبل قفل التطبيق.');
  }

  while (state.workerBusy || state.referenceAnalysisRunning || state.hostPollInFlight) {
    if (Date.now() - startedAt > maxWaitMs) {
      state.hostStopping = false;
      notify('لم تتوقف المعالجة بأمان خلال المهلة المحددة. لم يتم قفل التطبيق أو قطع Telegram. أوقف المهمة يدويًا ثم أعد المحاولة.', 'error');
      return false;
    }
    await new Promise((resolve) => window.setTimeout(resolve, 250));
  }

  if (state.hostPollTimer) window.clearInterval(state.hostPollTimer);
  if (state.hostHeartbeatTimer) window.clearInterval(state.hostHeartbeatTimer);
  if (state.hostStatusTimer) window.clearInterval(state.hostStatusTimer);
  state.hostPollTimer = null;
  state.hostHeartbeatTimer = null;
  state.hostStatusTimer = null;
  state.hostTimersStarted = false;
  state.hostToken = null;
  state.hostStopping = false;
  return true;
}

async function lockApp() {
  const stopped = await stopLaptopHostSafely();
  if (!stopped) return;
  state.pauseRequested = true;
  if (state.client) await state.client.disconnect().catch(() => {});
  await api('/api/auth/lock', { method: 'POST', body: {} }).catch(() => {});
  state.client = null;
  state.apiHash = null;
  state.apiId = null;
  state.telegramUser = null;
  $('workspace').classList.add('hidden');
  $('unlock-panel').classList.remove('hidden');
  renderDisconnected();
}

const MODEL_PATH = FASHIONCLIP_MODEL_PATH;
const MODEL_CACHE = FASHIONCLIP_MODEL_CACHE;

async function modelCache() {
  if (!('caches' in window)) throw new Error('Cache Storage غير مدعوم في هذا المتصفح');
  return caches.open(MODEL_CACHE);
}

async function checkModel() {
  const status = $('fashionclip-status');
  status.textContent = 'جارٍ فحص التخزين المحلي…';
  try {
    const cache = await modelCache();
    const saved = await cache.match(MODEL_PATH);
    if (!saved) {
      // Remove an orphan manifest left by an interrupted first-time download.
      await cache.delete(FASHIONCLIP_MANIFEST_PATH);
      status.textContent = 'النموذج غير محفوظ. عند التنزيل سيُثبّت التطبيق إصدارًا غير متغير ويتحقق من SHA-256.';
      return false;
    }

    let manifest = await readCachedFashionClipManifest();
    if (!manifest) {
      // Existing installations may already contain weights downloaded from /resolve/main.
      // Keep them under their original legacy identity; never relabel old embeddings.
      manifest = createLegacyFashionClipManifest();
      await writeCachedFashionClipManifest(manifest);
    }
    validateFashionClipManifest(manifest);
    const storedSize = Number(saved.headers.get('content-length') || 0);
    if (manifest.size_bytes && storedSize && storedSize !== manifest.size_bytes) {
      throw new Error('حجم FashionCLIP المحفوظ لا يطابق ملف تعريف النموذج. أعد تنزيله بعد حفظ نسخة احتياطية.');
    }
    const size = storedSize || manifest.size_bytes || 0;
    const revisionLabel = manifest.revision_kind === 'legacy_unpinned'
      ? 'نسخة قديمة غير مثبتة (main؛ متوافقة مع الفهرس الحالي)'
      : 'إصدار مثبت ' + manifest.model_revision.slice(0, 12);
    status.textContent = `موجود محليًا · ${revisionLabel}${size ? ` · ${(size / 1024 / 1024).toFixed(0)}MB` : ''}`;
    return true;
  } catch (error) {
    status.textContent = `تعذر التحقق من النموذج: ${error.message}`;
    return false;
  }
}

async function downloadFashionClipModel() {
  const button = $('download-model');
  const status = $('fashionclip-status');
  busy(button, true, 'جارٍ تنزيل FashionCLIP والتحقق من بصمته…');
  try {
    const cache = await modelCache();
    const alreadySaved = await cache.match(MODEL_PATH);
    if (alreadySaved) {
      let manifest = await readCachedFashionClipManifest();
      if (!manifest) {
        manifest = createLegacyFashionClipManifest();
        await writeCachedFashionClipManifest(manifest);
      }
      validateFashionClipManifest(manifest);
      notify('النموذج محفوظ بالفعل. لم يتم استبدال الأوزان أو تغيير هوية المتجهات الحالية.', 'success');
      await checkModel();
      return;
    }

    const estimate = await navigator.storage?.estimate?.();
    if (estimate?.quota && estimate?.usage !== undefined) {
      const free = estimate.quota - estimate.usage;
      if (free < 390 * 1024 * 1024) {
        throw new Error(`المساحة المتاحة في المتصفح أقل من 390MB (${(free / 1024 / 1024).toFixed(0)}MB). حرّر مساحة ثم أعد المحاولة.`);
      }
    }

    status.textContent = 'جارٍ حل إصدار Hugging Face الثابت قبل تنزيل الأوزان…';
    const artifact = await resolveFashionClipArtifact();
    const manifest = createPinnedFashionClipManifest(artifact);
    const sourceUrl = pinnedFashionClipUrl(artifact.model_revision);
    status.textContent = 'جارٍ تنزيل الإصدار ' + artifact.model_revision.slice(0, 12) + ' من Hugging Face…';
    const response = await fetch(sourceUrl, {
      method: 'GET', mode: 'cors', credentials: 'omit', cache: 'no-store',
    });
    if (!response.ok) throw new Error(`تعذر تنزيل ملف النموذج: HTTP ${response.status}`);

    // SHA-256 is checked before the model enters CacheStorage or becomes usable.
    const modelBytes = await response.arrayBuffer();
    if (modelBytes.byteLength !== artifact.size_bytes) {
      throw new Error('حجم ملف FashionCLIP لا يطابق بيانات Hugging Face؛ تم رفض التنزيل.');
    }
    // Write the manifest first. If the browser closes mid-cache-write, a later startup
    // can recognize and discard the orphan manifest rather than mislabel the weights.
    await writeCachedFashionClipManifest(manifest);
    try {
      await cache.put(MODEL_PATH, new Response(modelBytes, {
        headers: {
          'Content-Type': 'application/octet-stream',
          'Content-Length': String(modelBytes.byteLength),
          'Cache-Control': 'no-store',
        },
      }));
      const verifiedManifest = await readCachedFashionClipManifest();
      if (!verifiedManifest || verifiedManifest.model_revision !== artifact.model_revision) {
        throw new Error('تعذر التحقق من الإصدار المحفوظ في Cache Storage.');
      }
    } catch (cacheError) {
      await cache.delete(MODEL_PATH);
      await cache.delete(FASHIONCLIP_MANIFEST_PATH);
      throw cacheError;
    }
    status.textContent = `تم الحفظ والتحقق · الإصدار ${artifact.model_revision.slice(0, 12)} · ${(modelBytes.byteLength / 1024 / 1024).toFixed(0)}MB`;
    notify('تم تنزيل FashionCLIP بإصدار ثابت والتحقق من بصمة SHA-256.', 'success');
  } catch (error) {
    status.textContent = `فشل التنزيل: ${error.message}`;
    notify(error.message || 'تعذر تنزيل FashionCLIP', 'error');
  } finally { busy(button, false); }
}

async function releaseModels() {
  await Promise.allSettled([
    releaseFashionClip(), releaseModaModel(), releaseImageSafetyModel(), releaseAnalysisModels(),
  ]);
  state.modaReady = false;
  state.safetyReady = false;
  notify('تم إسقاط مراجع جلسات النماذج. قد يحتفظ المتصفح ببعض الذاكرة حتى يجمعها أو تعيد تحميل الصفحة؛ ملفات النماذج المحفوظة لم تُحذف.', 'success');
}

const SEARCH_MODE_DESCRIPTIONS = {
  exact_visual_match: 'أقرب صورة بصريًا للصورة المرجعية: الشكل العام، التكوين، والخامات. لا يعني تطابق المنتج نفسه.',
  same_outfit: 'يقارن الطقم ككل: مزيج القطع، الفئات، الألوان، القصّات، النقشات والستايل. لا يشترط أن تكون كل قطعة منفردة مطابقة.',
  same_category: 'يركز على نوع القطعة الأساسية مثل فستان أو قميص أو بنطال. اللون والستايل عوامل ثانوية.',
  similar_style: 'يركز على الطابع البصري والستايل والقصّة والنقشة، حتى لو اختلف نوع القطعة أو لونها.',
  same_color_palette: 'يركز على مجموعة الألوان ودرجاتها في الصورة. تشابه اللون أهم من تطابق نوع القطعة.',
  same_cut_different_color: 'يركز على القصّة والبناء والطول والأكمام والياقة، ويتجاهل اختلاف اللون عمدًا.',
  garment_specific: 'يركز على قطعة الملابس ومناطقها المكتشفة في الصورة المرجعية، مثل الفستان أو البنطال، مع تفاصيل القصّة والخصائص.',
};

function updateSearchModeDescription() {
  const target = $('search-mode-description');
  if (target) target.textContent = SEARCH_MODE_DESCRIPTIONS[$('search-mode').value] || '';
}

async function exportReviewData() {
  try {
    const response = await api('/api/evaluation/export');
    const rows = response.rows || [];
    if (!rows.length) {
      return notify('لا توجد جلسات مكتملة صالحة للتصدير. يجب تقييم كل المرشحين في الجلسة أولًا.', 'error');
    }
    const jsonl = rows.map((row) => JSON.stringify(row)).join('\n') + '\n';
    const blob = new Blob([jsonl], { type: 'application/x-ndjson;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'visual-search-human-evaluation.jsonl';
    document.body.append(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    notify(`تم تصدير ${rows.length} جلسة تقييم مكتملة. لم تُنشأ أي أحكام اصطناعية.`, 'success');
  } catch (error) {
    notify(error.message || 'تعذر تصدير بيانات التقييم', 'error');
  }
}

function bindEvents() {
  $('unlock-form').addEventListener('submit', unlockApp);
  $('reference-edit-form').addEventListener('submit', saveReferenceEditor);
  $('reference-edit-cancel').addEventListener('click', (event) => {
    event.preventDefault();
    state.editingReferenceId = null;
    $('reference-edit-dialog').close();
  });
  $('qr-button').addEventListener('click', startQrLogin);
  $('refresh-chats').addEventListener('click', refreshChatButton);
  $('forget-session').addEventListener('click', forgetTelegramSession);
  $('disconnect-telegram').addEventListener('click', disconnectTelegram);
  $('lock-button').addEventListener('click', lockApp);
  $('chat-search').addEventListener('input', renderChats);
  $('reference-files').addEventListener('change', async (event) => {
    await addReferenceFiles(event.target.files);
    event.target.value = '';
  });
  $('analyze-references').addEventListener('click', () => analyzeReferences());
  $('stop-reference-analysis').addEventListener('click', stopReferenceAnalysis);
  $('test-analysis-models').addEventListener('click', () => testAnalysisModels({ automatic: false }));
  $('clear-references').addEventListener('click', async () => {
    const confirmation = await askUser(
      'حذف كل الصور المرجعية',
      'سيتم حذف الصور المرجعية الأصلية من التخزين المشترك وسجلاتها وembeddings من قاعدة البيانات. صور Telegram المفهرسة لن تتأثر.',
      'اكتب DELETE للتأكيد',
      'text',
    );
    if (confirmation !== 'DELETE') return;
    try {
      await api('/api/references', { method: 'DELETE' });
      await localStore.clearReferences();
      state.references = [];
      renderReferences();
      notify('تم حذف جميع الصور المرجعية من التخزين المشترك وبياناتها المتجهية. صور Telegram المفهرسة لم تتغير.', 'success');
    } catch (error) { notify(error.message || 'تعذر حذف الصور المرجعية', 'error'); }
  });
  $('query-reference').addEventListener('change', updateSearchButton);
  $('search-model').addEventListener('change', renderReferences);
  $('search-mode').addEventListener('change', updateSearchModeDescription);
  $('download-safety-model').addEventListener('click', async () => {
    const button = $('download-safety-model');
    busy(button, true, 'تنزيل وفحص 23.7MB…');
    $('safety-status').textContent = 'جارٍ تنزيل النموذج والتحقق من SHA-256…';
    try {
      const result = await loadImageSafetyModel();
      state.safetyAvailable = true;
      state.safetyReady = true;
      $('safety-status').textContent = 'جاهز على هذا الجهاز · ' + (result.bytes / 1024 / 1024).toFixed(1) + 'MB · NSFL / NSFW / SFW';
      renderReferences();
      notify('تم تنزيل محرك تحليل السلامة والتحقق من بصمته.', 'success');
    } catch (error) {
      state.safetyAvailable = false;
      state.safetyReady = false;
      $('safety-status').textContent = 'فشل تحميل المحرك: ' + error.message;
      notify(error.message, 'error');
    } finally {
      busy(button, false);
    }
  });
  $('import-moda').addEventListener('click', () => $('moda-model-files').click());
  $('moda-model-files').addEventListener('change', async (event) => {
    const files = Array.from(event.target.files || []);
    if (!files.length) return;
    const status = $('moda-status');
    const button = $('import-moda');
    busy(button, true, 'التحقق من MODA…');
    status.textContent = 'جارٍ التحقق من البصمة وتحميل ONNX محليًا…';
    try {
      const result = await importModaBundle(files);
      state.modaAvailable = true;
      state.modaReady = true;
      status.textContent = 'MODA جاهز على هذا الجهاز · ' + (result.bytes / 1024 / 1024).toFixed(0) + 'MB · 512D';
      renderReferences();
      notify('تم استيراد MODA والتحقق من ملف ONNX على هذا اللابتوب.', 'success');
    } catch (error) {
      state.modaAvailable = false;
      state.modaReady = false;
      status.textContent = 'فشل الاستيراد: ' + error.message;
      notify(error.message, 'error');
    } finally {
      busy(button, false);
      event.target.value = '';
    }
  });
  $('run-search').addEventListener('click', runSearch);
  $('run-compare').addEventListener('click', runCompareSearch);
  $('blind-review-start').addEventListener('click', toggleBlindReview);
  $('export-review-data').addEventListener('click', exportReviewData);
  $('start-scan').addEventListener('click', () => startNewScan().catch((error) => notify(error.message, 'error')));
  $('rebuild-deep-index').addEventListener('click', () => startFullDeepReindex().catch((error) => notify(error.message, 'error')));
  $('pause-scan').addEventListener('click', async () => {
    state.pauseRequested = true;
    $('pause-scan').disabled = true;
    $('scan-label').textContent = 'سيتم الإيقاف بعد إنهاء الدفعة الحالية وحفظ نقطة الاستئناف…';
    if (isMobileAnalysisDevice() && state.activeJobId) {
      try {
        await api(`/api/jobs/${state.activeJobId}/pause-request`, { method: 'POST', body: {} });
        notify('تم إرسال طلب الإيقاف. سيظهر زر الاستئناف بعد أن يحفظ اللابتوب نقطة الاستئناف.', 'success');
      } catch (error) {
        notify('تعذر إرسال أمر الإيقاف: ' + error.message, 'error');
      }
    }
  });
  $('resume-scan').addEventListener('click', () => resumeSavedJob().catch((error) => notify(error.message, 'error')));
  $('select-all').addEventListener('click', () => {
    const query = $('chat-search').value.trim().toLocaleLowerCase();
    state.dialogs.filter((item) => item.title.toLocaleLowerCase().includes(query)).forEach((item) => state.selectedChats.add(item.id));
    localStore.putState('selected-chats', Array.from(state.selectedChats)).catch(console.error);
    renderChats();
  });
  $('select-none').addEventListener('click', () => {
    state.selectedChats.clear();
    localStore.putState('selected-chats', []).catch(console.error);
    renderChats();
  });
  $('check-model').addEventListener('click', checkModel);
  $('download-model').addEventListener('click', downloadFashionClipModel);
  $('release-models').addEventListener('click', releaseModels);
  document.querySelectorAll('.tab').forEach((tab) => tab.addEventListener('click', () => showTab(tab.dataset.tab)));
  $('scan-limit').addEventListener('change', () => {});
}

async function initialize() {
  bindEvents();
  window.addEventListener('offline', () => {
    setConnection(false, 'لا يوجد اتصال بالإنترنت');
  });
  window.addEventListener('online', () => {
    fetch('/health', { cache: 'no-store' }).then((response) => response.json()).then((health) => {
      setConnection(Boolean(health.ok), health.database_connected ? 'الخادم جاهز' : 'قاعدة البيانات غير متصلة');
    }).catch(() => setConnection(false, 'الخادم غير متصل'));
    if (state.hostToken && state.hostTimersStarted && !state.hostStopping) {
      hostApi('/api/host/heartbeat', { method: 'POST', body: { active_job_id: state.activeJobId || null } })
        .then(() => pollLaptopQueue())
        .catch((error) => console.warn('Laptop host recovery after network reconnect failed', error));
    }
  });
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState !== 'visible') return;
    refreshHostStatus().catch(() => {});
    if (state.hostToken && state.hostTimersStarted && !state.hostStopping && navigator.onLine) {
      hostApi('/api/host/heartbeat', { method: 'POST', body: { active_job_id: state.activeJobId || null } })
        .then(() => pollLaptopQueue())
        .catch((error) => console.warn('Laptop host recovery after foregrounding failed', error));
    }
  });
  updateSearchModeDescription();
  if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => navigator.serviceWorker.register('/static/sw.js').catch((error) => console.warn('PWA service worker unavailable', error)));
  }
  if (isMobileAnalysisDevice()) {
    document.querySelector('.tab[data-tab="models"]')?.classList.add('hidden');
    $('tab-models').classList.add('hidden');
    $('fashionclip-status').textContent = 'النماذج محفوظة على اللابتوب فقط';
    $('moda-status').textContent = 'MODA يُدار من اللابتوب فقط';
    $('safety-status').textContent = 'محرك السلامة يُدار من اللابتوب فقط';
  } else {
    await checkModel().catch(() => {});
    const [modaAvailable, safetyAvailable] = await Promise.all([
      hasModaBundle().catch(() => false),
      hasImageSafetyBundle().catch(() => false),
    ]);
    state.modaAvailable = modaAvailable;
    state.safetyAvailable = safetyAvailable;
    $('moda-status').textContent = modaAvailable
      ? 'موديل محفوظ على هذا اللابتوب'
      : 'لم يتم استيراد MODA إلى هذا اللابتوب';
    $('safety-status').textContent = safetyAvailable
      ? 'النموذج محفوظ على هذا اللابتوب'
      : 'سيتم تنزيل محرك السلامة على اللابتوب عند التجهيز';
  }
  try {
    const health = await fetch('/health', { cache: 'no-store' }).then((response) => response.json());
    if (health.ok) setConnection(true, health.database_connected ? 'الخادم جاهز' : 'قاعدة البيانات غير متصلة');
  } catch { setConnection(false, 'الخادم غير متصل'); }

  // The HttpOnly access cookie survives page reloads. Reuse it instead of
  // forcing the user through the password form on every refresh.
  try {
    await api('/api/state');
    await restoreWorkspace('');
  } catch {
    $('workspace').classList.add('hidden');
    $('unlock-panel').classList.remove('hidden');
  }
  $('start-scan').disabled = state.selectedChats.size === 0
    || (!state.client && !isMobileAnalysisDevice());
  $('run-search').disabled = true;
}

initialize().catch((error) => console.error('TVS initialization failed', error));
