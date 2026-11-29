/** Cooperative cancellation at safe inference boundaries. */
export class AnalysisCancelledError extends Error {
  constructor(message = 'تم إيقاف التحليل بناءً على طلب المستخدم') {
    super(message);
    this.name = 'AnalysisCancelledError';
  }
}

export function throwIfCancelled(shouldCancel) {
  if (typeof shouldCancel === 'function' && shouldCancel()) {
    throw new AnalysisCancelledError();
  }
}
