"""Inspect ONNX inputs/outputs and confirm the FashionCLIP 512-dim contract."""
import argparse
import onnxruntime as ort

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
args = parser.parse_args()
session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
for item in session.get_inputs():
    print("INPUT", item.name, item.type, item.shape)
for item in session.get_outputs():
    print("OUTPUT", item.name, item.type, item.shape)
outputs = session.get_outputs()
if not any((out.name == "image_embeds" and out.shape and out.shape[-1] == 512) for out in outputs):
    raise SystemExit("Expected image_embeds with 512 output dimensions; check upstream file/version")
print("Verified FashionCLIP image embedding contract: 512 dimensions")
