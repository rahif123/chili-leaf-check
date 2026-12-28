"""Mengubah model4_dino.pt menjadi ONNX int8 untuk browser. Pakai: python ke_onnx_dino.py model4_dino.pt folder_hasil"""
import sys, types, numpy as np, torch, torch.nn as nn, onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
src, out = sys.argv[1:3]; N = 280
b = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=False, verbose=False, trust_repo=True)
h = nn.Sequential(nn.Dropout(.2), nn.Linear(768, 4)); sd = {k: v.float() for k, v in torch.load(src, map_location="cpu", weights_only=True).items()}
b.load_state_dict({k[2:]: v for k, v in sd.items() if k[0] == "b"}); h.load_state_dict({k[2:]: v for k, v in sd.items() if k[0] == "h"}); b.eval(); h.eval()
with torch.no_grad(): pos = b.interpolate_pos_encoding(torch.zeros(1, 401, 384), N, N).clone()
b.interpolate_pos_encoding = types.MethodType(lambda s, x, w, h: pos, b)  # ukuran masukan tetap, jadi cukup dihitung sekali
class W(nn.Module):
    def __init__(s): super().__init__(); s.b, s.l = b, h[1]; s.register_buffer("m", torch.tensor([.485, .456, .406])[None, :, None, None]); s.register_buffer("d", torch.tensor([.229, .224, .225])[None, :, None, None])
    def forward(s, x):
        o = s.b.forward_features((x - s.m) / s.d)
        return s.l(torch.cat([o["x_norm_clstoken"], o["x_norm_patchtokens"].mean(1)], 1)).sigmoid()
w = W().eval(); x = torch.rand(1, 3, N, N)
torch.onnx.export(w, (x,), out + "/dino_fp32.onnx", input_names=["foto"], output_names=["skor"], opset_version=18, dynamo=True, external_data=False)
quantize_dynamic(out + "/dino_fp32.onnx", out + "/dino_int8.onnx", weight_type=QuantType.QUInt8, per_channel=True)
with torch.no_grad(): r = w(x)
print("torch", r.numpy())
for f in ("fp32", "int8"): print(f, ort.InferenceSession(f"{out}/dino_{f}.onnx").run(None, {"foto": x.numpy()})[0])
