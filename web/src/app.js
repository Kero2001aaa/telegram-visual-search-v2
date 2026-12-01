import { MODA_MODEL_KEY } from './moda_contract.mjs';
import { createTelegramAccountController } from './telegram_account.mjs';
import { createTelegramScanController } from './telegram_scan.mjs';
import { createSearchResultsController } from './search_results.mjs';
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

const telegramAccount = createTelegramAccountController({
  state, $, api, notify, busy, askUser, localStore, encryptVault,
  persistTelegramVault, setConnection,
});
const {
  diagLog, installSocketDiagnostics, buildClient, hydrateTelegramClient,
  renderConnected, renderDisconnected, startQrLogin, loadDialogs, renderChats,
  updateSelectionCount, referenceHasModel, updateSearchButton, isMobileAnalysisDevice,
} = telegramAccount;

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
