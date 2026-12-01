import { isStaleReferenceAnalysis } from './reference_analysis_state.mjs';
import { classifyTelegramScanFailure } from './telegram_scan_policy.mjs';

/** Owns single-laptop registration, queue polling, heartbeat, and job monitoring. */
export function createLaptopHostController(dependencies) {
  const {
    state, $, api, notify, localStore, isMobileAnalysisDevice,
    renderReferences, analyzeReferences, checkModel, downloadFashionClipModel,
    hasImageSafetyBundle, loadImageSafetyModel, checkModaModel, checkImageSafetyModel,
    scanJob, updateScanProgress,
  } = dependencies;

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
    const jobId = state.activeJobId;
    if (jobId) {
      const failureClass = classifyTelegramScanFailure(error);
      const targetStatus = failureClass === 'permanent' ? 'failed' : 'paused';
      try {
        await hostApi(`/api/jobs/${jobId}/status`, {
          method: 'PATCH',
          body: { status: targetStatus },
        });
        if (targetStatus === 'failed') {
          await localStore.deleteState('active-job');
          notify('فشلت المهمة بسبب انتهاء صلاحية Telegram أو خطأ دائم. أعد التصريح ثم أنشئ مهمة جديدة.', 'error');
        } else {
          await localStore.putState('active-job', jobId);
          notify('توقفت المهمة مؤقتًا بعد خطأ أثناء تجهيز العامل؛ نقطة الاستئناف محفوظة.', 'error');
        }
      } catch (statusError) {
        console.warn('Could not persist claimed job failure state', statusError);
        await localStore.putState('active-job', jobId);
        notify('تعذر تحديث حالة المهمة على الخادم؛ احتُفظ بمعرّف المهمة محليًا.', 'error');
      }
      state.activeJobId = null;
    }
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

  return {
    createLaptopHostToken,
    hostApi,
    refreshHostStatus,
    processPendingReferenceAnalyses,
    pollLaptopQueue,
    startLaptopHost,
    monitorQueuedJob,
  };
}
