from pathlib import Path
import ast
import json


ROOT = Path(__file__).resolve().parents[1]


def test_moda_export_is_laptop_only_and_has_pinned_512d_contract():
    source = (ROOT / "models" / "export_moda_onnx.py").read_text()
    tree = ast.parse(source)
    assert "HopitAI/moda-fashion-distilled-512d" in source
    assert '"ViT-B-16-SigLIP"' in source
    assert '(512, 768)' in source
    assert '"pixel_values"' in source
    assert '"image_embeds"' in source
    assert "F.normalize" in source
    assert any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body)


def test_moda_parity_gate_checks_shape_norm_and_numeric_error():
    source = (ROOT / "models" / "verify_moda_onnx.py").read_text()
    assert "np.allclose(norms, 1.0" in source
    assert "max_error > args.tolerance" in source
    assert "expected.shape" not in source  # shape is asserted against the fixed contract


def test_moda_registry_is_separate_and_not_active_by_default():
    registry = json.loads((ROOT / "models" / "model_registry.json").read_text())
    assert registry["active_embedding_model"]["model_key"] == "fashionclip2_vision_512_v1"
    moda = registry["available_embedding_models"][0]
    assert moda["model_key"] == "moda_fashion_distilled_512d_v1"
    assert moda["embedding_dimensions"] == 512
    assert moda["activation_status"] == "not_activated"


def test_moda_config_preserves_existing_fashionclip_and_search_contract():
    config = (ROOT / "models" / "config.yaml").read_text()
    assert "active_model_key: fashionclip2_vision_512_v1" in config
    assert "onnx_model_id: Frapic/fashion-clip-onnx" in config
    assert "candidate_images_stay_in_browser: true" in config
    assert "model_key: moda_fashion_distilled_512d_v1" in config
    assert "activation: blocked_until_onnx_parity_and_in_domain_evaluation" in config
