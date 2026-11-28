from pathlib import Path
import ast
import json


ROOT = Path(__file__).resolve().parents[1]


def test_moda_export_is_laptop_only_and_has_pinned_512d_contract():
    source = (ROOT / "models" / "export_moda_onnx.py").read_text()
    tree = ast.parse(source)
    assert "HopitAI/moda-fashion-distilled-512d" in source
    assert "5db870476a54eb48b5c24b4e17243c953fd03056" in source
    assert "8d446aacfe9b396c2e0be1a94539058bcf9b32b0a178733922eb00951dc118d7" in source
    assert 'open_clip.create_model_and_transforms(' in source
    assert '"ViT-B-16-SigLIP"' in source
    assert 'pretrained=None' in source
    assert "local-dir:" not in source
    assert "tempfile" not in source
    assert "(512, 768)" in source
    assert '"pixel_values"' in source
    assert '"image_embeds"' in source
    assert "F.normalize" in source
    assert "onnx.helper.set_model_props" in source
    assert "onnx.checker.check_model" in source
    assert any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body)


def test_moda_parity_gate_checks_shape_norm_metadata_and_numeric_error():
    source = (ROOT / "models" / "verify_moda_onnx.py").read_text()
    assert "np.allclose(actual_norms, 1.0" in source
    assert "max_abs_error > args.tolerance" in source
    assert "min_cosine < args.minimum_cosine" in source
    assert "custom_metadata_map" in source
    assert "--images" in source or 'add_argument("--images"' in source


def test_moda_registry_is_separate_and_not_active_by_default():
    registry = json.loads((ROOT / "models" / "model_registry.json").read_text())
    assert registry["active_embedding_model"]["model_key"] == "fashionclip2_vision_512_v1"
    moda = registry["available_embedding_models"][0]
    assert moda["model_key"] == "moda_fashion_distilled_512d_v1"
    assert moda["embedding_dimensions"] == 512
    assert moda["activation_status"] == "not_activated"
    assert moda["model_revision"] == "5db870476a54eb48b5c24b4e17243c953fd03056"


def test_moda_config_preserves_existing_fashionclip_and_search_contract():
    config = (ROOT / "models" / "config.yaml").read_text()
    assert "active_model_key: fashionclip2_vision_512_v1" in config
    assert "onnx_model_id: Frapic/fashion-clip-onnx" in config
    assert "candidate_images_stay_in_browser: true" in config
    assert "model_key: moda_fashion_distilled_512d_v1" in config
    assert "activation: blocked_until_onnx_parity_and_in_domain_evaluation" in config


def test_moda_export_dependencies_are_not_added_to_render_runtime():
    model_requirements = (ROOT / "requirements-models.txt").read_text()
    runtime_requirements = (ROOT / "requirements.txt").read_text()
    assert "torch" in model_requirements
    assert "open_clip_torch" in model_requirements
    assert "torch" not in runtime_requirements
    assert "onnxruntime" not in runtime_requirements

def test_moda_verifier_uses_exported_backbone_preprocessing_profile():
    source = (ROOT / "models" / "verify_moda_onnx.py").read_text()
    assert "model, preprocess = load_moda(args.weights)" in source
    assert "load_test_batch(args.images, preprocess)" in source
    assert "image_transform_v2" not in source

def test_moda_and_safety_models_are_not_runtime_dependencies():
    runtime = (ROOT / "requirements.txt").read_text()
    model = (ROOT / "requirements-models.txt").read_text()
    assert "torch>=2.6" in model
    assert "open_clip_torch==4.2.2" in model
    assert "torch" not in runtime
    assert "onnxruntime" not in runtime




def test_windows_moda_runner_uses_isolated_python_and_pinned_checkpoint():
    script = (ROOT / "models" / "prepare_moda_windows.ps1").read_text(encoding="utf-8")
    assert "py -3.12 -m venv" in script
    assert ".venv-moda" in script
    assert "ComfyUI Python environment" in script
    assert "5db870476a54eb48b5c24b4e17243c953fd03056" in script
    assert "models\\export_moda_onnx.py" in script
    assert "models\\verify_moda_onnx.py" in script
    assert "if ($LASTEXITCODE -ne 0)" in script
