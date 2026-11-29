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
