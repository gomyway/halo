"""DNSMOS P.835 (sig_bak_ovr.onnx, CPU) over wav files; one JSON line per file: OVRL, SIG, BAK (calibrated)."""
import json, sys
import numpy as np, onnxruntime, soundfile as sf
from scipy.signal import resample_poly
sess = onnxruntime.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
name = sess.get_inputs()[0].name
CAL = ((-0.06766283, 1.11546468, 0.04602535), (-0.08397278, 1.22083953, 0.0052439),
       (-0.13166888, 1.60915514, -0.39604546))
for path in sys.argv[2:]:
    x, sr = sf.read(path, dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    if sr != 16000:
        g = np.gcd(sr, 16000); x = resample_poly(x, 16000 // g, sr // g)
    x = np.pad(x.astype(np.float32), (0, max(0, 144160 - len(x))))[:144160]
    raw = sess.run(None, {name: x[None, :]})[0][0]
    print(json.dumps({"file": path, **{k: round(c[0] * r * r + c[1] * r + c[2], 3)
                                   for k, c, r in zip(("ovrl", "sig", "bak"), CAL, raw)}}), flush=True)
