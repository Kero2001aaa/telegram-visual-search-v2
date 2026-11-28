export const SAFETY_MODEL_KEY = 'owenelliott_image_safety_classifier_s_v1';
export const SAFETY_MODEL_REVISION = 'eb8b0b203952b70db191e990217174af4af39767';
export const SAFETY_MODEL_URL = 'https://huggingface.co/OwenElliott/image-safety-classifier-s/resolve/eb8b0b203952b70db191e990217174af4af39767/onnx/image-safety-classifier-s.onnx';
export const SAFETY_MODEL_SHA256 = 'fef443ed68ae25ed693b6fef9e456071692ed3963cff4168acb39c3de6f017e7';
export const SAFETY_MODEL_BYTES = 23701765;
export const SAFETY_INPUT_SIZE = 224;
export const SAFETY_LABELS = ['NSFL', 'NSFW', 'SFW'];

export function validateSafetyProbabilities(values) {
  if (!values || values.length !== SAFETY_LABELS.length) {
    throw new Error('Image-safety model must return exactly three class scores.');
  }
  const scores = Array.from(values, Number);
  if (scores.some((value) => !Number.isFinite(value) || value < 0 || value > 1)) {
    throw new Error('Image-safety scores must be finite values between zero and one.');
  }
  const total = scores.reduce((sum, value) => sum + value, 0);
  if (total < 0.97 || total > 1.03) {
    throw new Error('Image-safety output is not a normalized probability vector.');
  }
  const probabilities = scores.map((value) => value / total);
  const ranked = SAFETY_LABELS.map((label, index) => ({
    label,
    score: probabilities[index],
  })).sort((left, right) => right.score - left.score);
  return {
    classification: ranked[0].label,
    score: ranked[0].score,
    scores: Object.fromEntries(ranked.map(({ label, score }) => [label, score])),
    manual_review_suggested: ranked[0].label !== 'SFW' && ranked[0].score >= 0.5,
    policy: 'analysis_only_no_automatic_filtering_or_deletion',
    score_semantics: 'model_softmax_output_not_independently_calibrated_on_telegram_images',
  };
}
