/** Format FastAPI/Pydantic error details without coercing objects to "[object Object]". */
export function formatApiErrorDetail(detail) {
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail.map((entry) => {
      if (!entry || typeof entry !== 'object') return String(entry ?? '');
      const location = Array.isArray(entry.loc)
        ? entry.loc.filter((part) => !['body', 'query', 'path'].includes(part)).join('.')
        : '';
      const message = typeof entry.msg === 'string'
        ? entry.msg
        : (typeof entry.message === 'string' ? entry.message : JSON.stringify(entry));
      return location ? location + ': ' + message : message;
    }).filter(Boolean).join(' | ');
  }
  if (detail && typeof detail === 'object') {
    if (typeof detail.message === 'string') return detail.message;
    if (typeof detail.detail === 'string' || Array.isArray(detail.detail)) {
      return formatApiErrorDetail(detail.detail);
    }
    try { return JSON.stringify(detail); } catch { return 'تعذر قراءة تفاصيل خطأ الخادم'; }
  }
  return '';
}

/** Build a typed HTTP error while retaining only status/retry metadata. */
export function createHttpApiError(response, data) {
  const status = Number(response?.status || 0);
  const detail = formatApiErrorDetail(data?.detail ?? data?.message);
  const error = new Error(detail || (status ? 'HTTP ' + status : 'API request failed'));
  if (Number.isFinite(status) && status > 0) error.status = status;

  const retryAfter = response?.headers?.get?.('Retry-After');
  if (retryAfter) {
    const seconds = Number(retryAfter);
    const dateDelay = Date.parse(retryAfter) - Date.now();
    error.retryAfterMs = Number.isFinite(seconds)
      ? Math.max(0, seconds * 1000)
      : (Number.isFinite(dateDelay) ? Math.max(0, dateDelay) : 0);
  }
  if (typeof data?.code === 'string') error.code = data.code;
  return error;
}
