"""YOLO11s person detector of the MirrorMan vision process as a TensorRT fp16 engine for this GPU (``--yolo <engine>``).

ultralytics 8.3.0 cannot build engines with TensorRT >= 10.2 (it uses the removed EXPLICIT_BATCH flag), so this script does
its steps itself: ultralytics' ONNX export (batch 1, 640 x 640) -> fp16 graph (I/O kept fp32) -> strongly typed TensorRT
engine, written with ultralytics' metadata header, so ``YOLO("<engine>")`` loads it as usual (letterbox / NMS unchanged).
Checks the boxes against the PyTorch model on frames of a video and prints both latencies.

    python scripts/export_yolo_trt.py --pt assets/vision/yolo11s.pt --out ~/.cache/mirrm/yolo11s_fp16_<gpu>.engine \
        --video /path/1.mp4
"""

from __future__ import annotations

import argparse
import functools
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch


def iou(a, b):
    x1, y1 = np.maximum(a[:2], b[:2])
    x2, y2 = np.minimum(a[2:], b[2:])
    inter = max(x2 - x1, 0) * max(y2 - y1, 0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def main() -> None:
    import onnx
    import tensorrt as trt
    from onnxconverter_common import float16
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--video", default="", help="frames for the box check / timing (optional)")
    ap.add_argument("--frames", type=int, default=300)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        pt = Path(tmp) / Path(a.pt).name
        shutil.copy(Path(a.pt).expanduser(), pt)
        model = YOLO(str(pt))
        exp = torch.onnx.export
        torch.onnx.export = functools.partial(exp, dynamo=False)  # ultralytics 8.3.0 predates torch's dynamo-default exporter
        try:
            f_onnx = model.export(format="onnx", imgsz=640, batch=1, opset=17, simplify=False, device=0, verbose=False)
        finally:
            torch.onnx.export = exp
        m = onnx.load(f_onnx)
        meta = {p.key: p.value for p in m.metadata_props}  # ultralytics stores its metadata in the ONNX
        m16 = float16.convert_float_to_float16(m, keep_io_types=True, disable_shape_infer=True)
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        parser = trt.OnnxParser(net, logger)
        if not parser.parse(m16.SerializeToString()):
            raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        cfg = builder.create_builder_config()
        cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        plan = builder.build_serialized_network(net, cfg)
        if plan is None:
            raise RuntimeError("YOLO engine build failed")
    # ultralytics' engine file format: int32 metadata length, metadata json, serialized engine
    md = {k: (eval(v) if k in ("imgsz", "names", "stride", "batch") else v) for k, v in meta.items()}  # ONNX metadata are strings
    md.update(half=True, dynamic=False, batch=1)
    js = json.dumps(md).encode()
    with open(out, "wb") as fh:
        fh.write(len(js).to_bytes(4, byteorder="little", signed=True))
        fh.write(js)
        fh.write(bytes(plan))
    print(f"[yolo-trt] wrote {out} ({out.stat().st_size / 1e6:.1f} MB)", flush=True)

    if not a.video:
        return
    import cv2

    cap = cv2.VideoCapture(a.video)
    frames = [cap.read()[1] for _ in range(a.frames)]
    frames = [f for f in frames if f is not None]
    res = {}
    for name, w in (("pytorch", Path(a.pt).expanduser()), ("tensorrt", out)):
        det = YOLO(str(w), task="detect")
        for f in frames[:10]:
            det.predict(f, device=0, half=True, classes=[0], conf=0.5, verbose=False)
        ts, boxes = [], []
        for f in frames:
            torch.cuda.synchronize()
            t = time.perf_counter()
            r = det.predict(f, device=0, half=True, classes=[0], conf=0.5, verbose=False)[0]
            b = r.boxes.xyxy.cpu().numpy()
            ts.append(time.perf_counter() - t)
            boxes.append(b[np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))] if len(b) else None)
        res[name] = (np.array(ts) * 1000, boxes)
    ious = [iou(p, q) for p, q in zip(res["pytorch"][1], res["tensorrt"][1]) if p is not None and q is not None]
    miss = sum((p is None) != (q is None) for p, q in zip(res["pytorch"][1], res["tensorrt"][1]))
    print(f"[yolo-trt] {len(frames)} frames: predict median PyTorch {np.median(res['pytorch'][0]):.2f} ms, TensorRT "
          f"{np.median(res['tensorrt'][0]):.2f} ms; largest person box IoU TensorRT vs PyTorch min {min(ious):.3f} median "
          f"{np.median(ious):.4f}; frames where only one of them found a person: {miss}", flush=True)


if __name__ == "__main__":
    main()
