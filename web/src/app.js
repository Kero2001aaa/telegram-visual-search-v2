import { MODA_MODEL_KEY } from './moda_contract.mjs';
import { createTelegramAccountController } from './telegram_account.mjs';
import { createTelegramScanController } from './telegram_scan.mjs';
import { createSearchResultsController } from './search_results.mjs';
import { createReferenceLibraryController } from './reference_library.mjs';
import { createModelAssetsController } from './model_assets_controller.mjs';
import { createLaptopHostController } from './laptop_host.mjs';
import {
  getTelegramRuntime, getQrCodeRuntime,
  embedFashionImage, getFashionClipRuntimeStatus, releaseFashionClip,
  checkModaModel, embedModaImage, getModaRuntimeStatus, hasModaBundle,
  importModaBundle, importModaBundleFromUrls, releaseModaModel,
  analyzeImageSafety, getImageSafetyRuntimeStatus, checkImageSafetyModel,
  hasImageSafetyBundle, loadImageSafetyModel, releaseImageSafetyModel,
  analyzeFashionImage, getAnalysisRuntimeStatus, getAnalysisResourceStatus,
  releaseAnalysisModels,
} from './model_runtime.mjs';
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
import { collapseExactDuplicateReviewCandidates, shuffleReviewCandidates } from './blind_review.mjs';
import {
  getReferenceAnalysisTargets,
  isReferenceAnalysisActive,
  isStaleReferenceAnalysis,
} from './reference_analysis_state.mjs';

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

const modelAssets = createModelAssetsController({
  $, busy, notify, state, releaseFashionClip, releaseModaModel,
  releaseImageSafetyModel, releaseAnalysisModels,
});
const { modelCache, checkModel, downloadFashionClipModel, releaseModels } = modelAssets;


const telegramAccount = createTelegramAccountController({
  state, $, api, notify, busy, askUser, localStore, encryptVault,
  persistTelegramVault, setConnection,
});
const {
  diagLog, installSocketDiagnostics, buildClient, hydrateTelegramClient,
  renderConnected, renderDisconnected, startQrLogin, loadDialogs, renderChats,
  updateSelectionCount, referenceHasModel, updateSearchButton, isMobileAnalysisDevice,
} = telegramAccount;

const referenceLibrary = createReferenceLibraryController({
  state, $, api, notify, busy, askUser, localStore, isMobileAnalysisDevice,
  referenceHasModel, updateSearchButton, checkModel, checkModaModel,
  checkImageSafetyModel, loadImageSafetyModel,
  embedFashionImage, getFashionClipRuntimeStatus, embedModaImage, getModaRuntimeStatus,
  analyzeImageSafety, getImageSafetyRuntimeStatus, analyzeFashionImage,
  getAnalysisRuntimeStatus, getAnalysisResourceStatus, sha256,
});
const {
  restoreReferences, openReferenceEditor, saveReferenceEditor, renderReferences,
  addReferenceFiles, stopReferenceAnalysis, analyzeReferences, formatProgressBytes,
  formatElapsed, pushAnalysisTestActivity, updateAnalysisTestProgress,
  createAnalysisStartupSmokeImage, testAnalysisModels,
} = referenceLibrary;

const telegramScan = createTelegramScanController({
  state, $, api, notify, localStore, sha256, makeThumbnail,
  embedFashionImage, embedModaImage, analyzeImageSafety, analyzeFashionImage,
  checkModaModel, checkImageSafetyModel, isMobileAnalysisDevice, renderChats,
  monitorQueuedJob, renderReferences, analyzeReferences,
});
const {
  messageImageMime, makeMessageLink, downloadMessageBlob, updateScanProgress,
  checkpoint, processTelegramImage, scanOneChat, scanJob, startFullDeepReindex,
  startNewScan, resumeSavedJob,
} = telegramScan;

const searchResults = createSearchResultsController({
  state, $, api, notify, busy, localStore, referenceHasModel, showTab,
  isMobileAnalysisDevice, messageImageMime, downloadMessageBlob,
  checkModaModel, checkImageSafetyModel, analyzeFashionImage,
  embedFashionImage, embedModaImage, analyzeImageSafety, makeThumbnail, sha256,
});
const {
  formatModelIndexCoverage, runSearch, restoreBlindReviewSession,
  toggleBlindReview, runCompareSearch, appendText, renderAnalysisDetails,
  renderResults, sendFeedback, deepInspect,
} = searchResults;

const laptopHost = createLaptopHostController({
  state, $, api, notify, localStore, isMobileAnalysisDevice,
  renderReferences, analyzeReferences, checkModel, downloadFashionClipModel,
  hasImageSafetyBundle, loadImageSafetyModel, checkModaModel, checkImageSafetyModel,
  scanJob, updateScanProgress,
});
const {
  createLaptopHostToken, hostApi, refreshHostStatus, processPendingReferenceAnalyses,
  pollLaptopQueue, startLaptopHost, monitorQueuedJob,
} = laptopHost;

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
