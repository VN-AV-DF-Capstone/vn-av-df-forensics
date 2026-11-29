"""Chạy inference.py của VideoRetalking (cwd = repo, python của env gen_vrt), cùng tham số.

Upstream giữ nguyên; chỉ thêm đường dự phòng cho bước Croper: dlib HOG tìm mặt ở nửa đầu clip để
căn khung kiểu FFHQ, không frame nào thấy thì crop() trả None và upstream dừng bằng
"TypeError: cannot unpack non-iterable NoneType object". Ở part 1 cả 4 lỗi này rơi vào một người
(mặt nhìn thẳng, ~240 px, dlib vẫn trượt 100 % frame, crop quanh mặt cũng không giúp). Khi dlib
không thấy mặt, lấy hộp mặt từ S3FD (face_alignment, chính bộ dò upstream dùng ở các bước sau)
rồi vẫn đặt landmark bằng shape predictor 68 điểm của dlib như upstream. Frame dlib thấy mặt
giữ y như cũ. S3FD cũng trượt thì báo "Face not detected" để pipeline bỏ job vì lý do mặt.

GPEN (bước làm nét mặt) build JIT hai op CUDA fused_bias_act, upfirdn2d bằng ninja ngay lúc import.
torch 1.9 cu111 của env không build được với nvcc/gcc mới của Kaggle ("ninja: build stopped").
Upstream đã có nhánh PyTorch thuần cho cả hai op (dùng khi không có CUDA): bỏ bước build và luôn
đi nhánh đó. Phép tính như nhau (leaky ReLU cộng bias rồi nhân scale; pad, chèn 0, conv2d), chỉ
chậm hơn và lệch số thực rất nhỏ.

    python vrt_worker.py --face face.mp4 --audio audio.wav --outfile result.mp4 ...
"""

import importlib
import os
import runpy
import sys


def native_gpen_ops():
    if not os.path.isdir("third_part/GPEN/face_model/op"):
        return
    sys.path.insert(0, "third_part/GPEN")  # như inference.py, để gpen_model dùng lại module này
    import torch.nn.functional as F
    from torch.utils import cpp_extension

    build = cpp_extension.load
    cpp_extension.load = lambda *args, **kwargs: None
    try:
        op = importlib.import_module("face_model.op")
        fused_act = importlib.import_module("face_model.op.fused_act")
        firdn = importlib.import_module("face_model.op.upfirdn2d")
    finally:
        cpp_extension.load = build

    def fused_leaky_relu(input, bias, negative_slope=0.2, scale=2**0.5, device="cpu"):
        shape = (1, -1) + (1,) * (input.ndim - 2)
        return scale * F.leaky_relu(input + bias.view(shape), negative_slope=negative_slope)

    def upfirdn2d(input, kernel, up=1, down=1, pad=(0, 0), device="cpu"):
        return firdn.upfirdn2d_native(input, kernel, up, up, down, down, *pad, *pad)

    fused_act.fused_leaky_relu = op.fused_leaky_relu = fused_leaky_relu
    firdn.upfirdn2d = op.upfirdn2d = upfirdn2d


def main():
    sys.path.insert(0, os.getcwd())
    native_gpen_ops()
    import dlib
    import numpy as np
    from utils import ffhq_preprocess

    original = ffhq_preprocess.Croper.get_landmark
    detector = []

    def get_landmark(self, img_np):
        lm = original(self, img_np)
        if lm is not None:
            return lm
        if not detector:
            import torch
            from face_alignment.detection.sfd import FaceDetector

            detector.append(FaceDetector("cuda" if torch.cuda.is_available() else "cpu"))
        # img_np là RGB (Croper nhận frame RGB); S3FD của face_alignment cũng nhận RGB.
        boxes = [b for b in detector[0].detect_from_image(img_np.copy()) if b[4] > 0.5]
        if not boxes:
            return None
        x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))[:4]
        shape = self.predictor(img_np, dlib.rectangle(int(x1), int(y1), int(x2), int(y2)))
        return np.array([[p.x, p.y] for p in shape.parts()])

    ffhq_preprocess.Croper.get_landmark = get_landmark
    crop = ffhq_preprocess.Croper.crop

    def checked_crop(self, *args, **kwargs):
        result = crop(self, *args, **kwargs)
        if result is None:
            raise ValueError("Face not detected (VideoRetalking Croper: dlib và S3FD)")
        return result

    ffhq_preprocess.Croper.crop = checked_crop
    sys.argv = ["inference.py", *sys.argv[1:]]
    runpy.run_path("inference.py", run_name="__main__")


if __name__ == "__main__":
    main()
