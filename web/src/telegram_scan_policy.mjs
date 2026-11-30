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
