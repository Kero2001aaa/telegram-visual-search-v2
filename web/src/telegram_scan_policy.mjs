export const TELEGRAM_SCAN_BATCH_SIZE = 10;

export function getTelegramScanPageLimit(maxMessages, alreadyScanned = 0) {
  const limit = Number(maxMessages);
  if (!Number.isFinite(limit) || limit <= 0) return TELEGRAM_SCAN_BATCH_SIZE;
  const scanned = Math.max(0, Number(alreadyScanned) || 0);
  return Math.max(0, Math.min(TELEGRAM_SCAN_BATCH_SIZE, limit - scanned));
}

export function shouldPreserveExistingEnrichment(analysisDepth, analysis) {
  return analysisDepth === 'fast'
    || analysis?.attributes?.annotation_state === 'deep_analysis_failed';
}

export function getTelegramScanModelPolicy(analysisDepth, readiness = {}) {
  const runDeepAnalysis = analysisDepth === 'deep';
  return {
    runDeepAnalysis,
    useModa: runDeepAnalysis && readiness.modaReady === true,
    useSafety: runDeepAnalysis && readiness.safetyReady === true,
  };
}

export function getTelegramScanProgressPercent({
  completedMessages = 0,
  currentChatMessages = 0,
  maxMessages = 0,
  totalChats = 1,
} = {}) {
  const limit = Number(maxMessages);
  const chatCount = Number(totalChats);
  const total = limit * chatCount;
  if (!Number.isFinite(total) || total <= 0) return null;
  const completed = Math.max(0, Number(completedMessages) || 0);
  const current = Math.max(0, Number(currentChatMessages) || 0);
  return Math.max(0, Math.min(100, ((completed + current) / total) * 100));
}

export function classifyTelegramScanFailure(error) {
  const status = Number(error?.status ?? error?.response?.status ?? 0);
  const code = String(error?.code || '').toUpperCase();
  const name = String(error?.name || '');
  const message = String(error?.message || '');
  const signal = `${name} ${code} ${message}`.toUpperCase();

  if (
    ['TELEGRAM_AUTH_REQUIRED', 'AUTH_KEY_UNREGISTERED', 'SESSION_REVOKED',
      'USER_DEACTIVATED', 'USER_DEACTIVATED_BAN', 'PHONE_NUMBER_BANNED'].some(
      (value) => signal.includes(value),
    )
  ) return 'permanent';

  if ([400, 401, 403, 404, 409, 413, 415, 422].includes(status)) {
    return 'permanent';
  }
  if ([408, 425, 429].includes(status) || (status >= 500 && status <= 599)) {
    return 'transient';
  }
  if (
    ['NETWORKERROR', 'ABORTERROR', 'TIMEOUTERROR'].includes(name.toUpperCase())
    || (
      name.toUpperCase() === 'TYPEERROR'
      && /FAILED TO FETCH|FETCH FAILED|NETWORK|LOAD FAILED|OFFLINE/.test(signal)
    )
    || /FLOODWAIT|ETIMEDOUT|ECONNRESET|ECONNREFUSED|ENETUNREACH|EAI_AGAIN|ERR_NETWORK|NETWORK_ERROR|OFFLINE/.test(signal)
  ) return 'transient';

  return 'unknown';
}

export function getTelegramScanRetryDelayMs(
  attempt,
  retryAfterMs = 0,
  { baseDelayMs = 500, maxDelayMs = 5_000 } = {},
) {
  const normalizedAttempt = Number(attempt);
  const normalizedBase = Number(baseDelayMs);
  const normalizedMax = Number(maxDelayMs);
  if (
    !Number.isInteger(normalizedAttempt) || normalizedAttempt < 1
    || !Number.isFinite(normalizedBase) || normalizedBase < 0
    || !Number.isFinite(normalizedMax) || normalizedMax < normalizedBase
  ) throw new RangeError('Invalid retry policy bounds.');

  const exponential = Math.min(
    normalizedMax,
    normalizedBase * (2 ** Math.min(normalizedAttempt - 1, 10)),
  );
  const serverDelay = Number(retryAfterMs);
  const validServerDelay = Number.isFinite(serverDelay)
    ? Math.max(0, Math.min(normalizedMax, serverDelay))
    : 0;
  return Math.max(exponential, validServerDelay);
}

export async function runWithBoundedRetry(
  operation,
  {
    maxAttempts = 3,
    sleep = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds)),
    baseDelayMs = 500,
    maxDelayMs = 5_000,
  } = {},
) {
  if (typeof operation !== 'function') throw new TypeError('operation must be a function');
  if (!Number.isInteger(maxAttempts) || maxAttempts < 1 || maxAttempts > 5) {
    throw new RangeError('maxAttempts must be between 1 and 5');
  }
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      return await operation();
    } catch (error) {
      if (attempt >= maxAttempts || classifyTelegramScanFailure(error) !== 'transient') {
        throw error;
      }
      const delay = getTelegramScanRetryDelayMs(
        attempt, error?.retryAfterMs || 0, { baseDelayMs, maxDelayMs },
      );
      await sleep(delay);
    }
  }
  throw new Error('Retry policy exited unexpectedly');
}
