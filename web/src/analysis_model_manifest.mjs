export const ANALYSIS_MODEL_MANIFEST_VERSION = '1.0.0';

export const ANALYSIS_MODEL_MANIFEST = Object.freeze({
  manifestVersion: ANALYSIS_MODEL_MANIFEST_VERSION,
  transformersJsVersion: '3.8.1',
  models: {
    florence: {
      modelId: 'onnx-community/Florence-2-base-ft',
      revision: 'e88a44eaf3791a35eae0c5a47b3dbcd36e67eb6f',
      preprocessingKey: 'transformersjs-3.8.1-florence2-base-ft-e88a44eaf3791a35',
      processorRevision: 'e88a44eaf3791a35eae0c5a47b3dbcd36e67eb6f',
      tokenizerRevision: 'e88a44eaf3791a35eae0c5a47b3dbcd36e67eb6f',
      tasks: ['MORE_DETAILED_CAPTION', 'DENSE_REGION_CAPTION', 'OCR_WITH_REGION', 'OD'],
      webgpuDtype: {
        embed_tokens: 'fp16',
        vision_encoder: 'fp16',
        encoder_model: 'q4',
        decoder_model_merged: 'q4',
      },
      wasmDtype: 'q4',
    },
    siglip: {
      modelId: 'Xenova/siglip-base-patch16-224',
      revision: '4649052661e53c7000355844105f8a1792088239',
      preprocessingKey: 'transformersjs-3.8.1-siglip-base-patch16-224-4649052661e53',
      processorRevision: '4649052661e53c7000355844105f8a1792088239',
      tokenizerRevision: '4649052661e53c7000355844105f8a1792088239',
      dtypePolicy: 'webgpu-fp32-wasm-q8',
      scoreSemantics: 'independent_sigmoid_similarity_score_not_probability',
    },
  },
  runtimePolicy: {
    preferredExecutionProvider: 'webgpu',
    fallbackExecutionProvider: 'wasm',
    allowFallbackAfterWebGPUFailure: true,
    requireWebGPUForManualHardwareDiagnostic: true,
    smokeTestAcceptsFallbackWhenWebGPUUnavailable: true,
  },
});

export function analysisModelIdentity() {
  const { florence, siglip } = ANALYSIS_MODEL_MANIFEST.models;
  return {
    manifest_version: ANALYSIS_MODEL_MANIFEST_VERSION,
    transformers_js_version: ANALYSIS_MODEL_MANIFEST.transformersJsVersion,
    florence: {
      model_id: florence.modelId,
      model_revision: florence.revision,
      processor_revision: florence.processorRevision,
      tokenizer_revision: florence.tokenizerRevision,
      preprocessing_key: florence.preprocessingKey,
    },
    siglip: {
      model_id: siglip.modelId,
      model_revision: siglip.revision,
      processor_revision: siglip.processorRevision,
      tokenizer_revision: siglip.tokenizerRevision,
      preprocessing_key: siglip.preprocessingKey,
    },
    runtime_policy: ANALYSIS_MODEL_MANIFEST.runtimePolicy,
  };
}
