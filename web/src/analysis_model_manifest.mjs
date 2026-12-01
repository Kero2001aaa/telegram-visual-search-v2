import registry from '../../models/model_registry.json';

export const ANALYSIS_MODEL_MANIFEST = {
  manifestVersion: registry.analysis_model_manifest.manifest_version,
  transformersJsVersion: registry.analysis_model_manifest.transformers_js_version,
  models: {
    florence: {
      modelId: registry.analysis_model_manifest.models.florence.model_id,
      revision: registry.analysis_model_manifest.models.florence.revision,
      processorRevision: registry.analysis_model_manifest.models.florence.processor_revision,
      tokenizerRevision: registry.analysis_model_manifest.models.florence.tokenizer_revision,
      preprocessingKey: registry.analysis_model_manifest.models.florence.preprocessing_key,
      tasks: registry.analysis_model_manifest.models.florence.tasks,
      webgpuDtype: registry.analysis_model_manifest.models.florence.webgpu_dtype,
      wasmDtype: registry.analysis_model_manifest.models.florence.wasm_dtype,
    },
    siglip: {
      modelId: registry.analysis_model_manifest.models.siglip.model_id,
      revision: registry.analysis_model_manifest.models.siglip.revision,
      processorRevision: registry.analysis_model_manifest.models.siglip.processor_revision,
      tokenizerRevision: registry.analysis_model_manifest.models.siglip.tokenizer_revision,
      preprocessingKey: registry.analysis_model_manifest.models.siglip.preprocessing_key,
      dtypePolicy: registry.analysis_model_manifest.models.siglip.dtype_policy,
      scoreSemantics: registry.analysis_model_manifest.models.siglip.score_semantics,
    },
  },
  runtimePolicy: registry.model_runtime_policy,
};
