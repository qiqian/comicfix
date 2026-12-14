"""在本机账户下安装运行依赖并校验模型。校正命令本身离线运行。"""

import hashlib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import subprocess
import sys
import urllib.request

from comicfix import HOME

MODELS = HOME / "models"
SOURCES = {
    "tinylens-base.onnx": (
        "tinylens/image-orientation-base/resolve/c508847e4f7747f8799eea1a6ed802e4fb740536/onnx/model.onnx",
        "80e2bbf34e20d2121e6076b446161d781f2628514eedbc897f9fca0a0cb832a0"),
    "paddle.onnx": (
        "PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx/resolve/7330ab7039123e46af2dc03154b9969aa412c61d/inference.onnx",
        "af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92")
}


def install(folder, requirements):
    missing = []
    for spec in requirements:
        name, expected = spec.split("==")
        try:
            if version(name) == expected:
                continue
        except PackageNotFoundError:
            pass
        missing.append(spec)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--target", str(folder),
                               "--no-deps", "--upgrade", "--disable-pip-version-check", *missing])


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def fetch(path, reference, checksum):
    if path.exists() and sha(path) == checksum:
        return
    part = path.with_suffix(".download")
    print(f"下载 {path.name}", flush=True)
    with urllib.request.urlopen("https://huggingface.co/" + reference, timeout=240) as src:
        with part.open("wb") as fp:
            while block := src.read(1024 * 1024):
                fp.write(block)
    if sha(part) != checksum:
        raise RuntimeError(f"{path.name} 下载校验失败")
    part.replace(path)


def convert(source, output):
    """保留权重，适配 Windows DirectML 的非空 Reshape 和 GELU 运算。"""
    import onnx
    from onnx import helper as h
    model = onnx.load(source)
    nodes = list(model.graph.node)
    del model.graph.node[:]
    constants = [("half", 0.5), ("one", 1.), ("cubic", 0.044715), ("coef", 0.7978845608028654)]
    for key, val in constants:
        model.graph.initializer.append(h.make_tensor(key, onnx.TensorProto.FLOAT, [], [val]))
    for node in nodes:
        if node.op_type == "Reshape":
            for attr in node.attribute:
                if attr.name == "allowzero":
                    attr.i = 0
        if node.op_type != "Gelu":
            model.graph.node.append(node)
            continue
        # 标准 GELU 的 tanh 近似，避免每层都向 CPU 回传。
        x, y = node.input[0], node.output[0]
        steps = [
            ("Mul", [x, x], "_a"), ("Mul", [y + "_a", "cubic"], "_f"),
            ("Add", [y + "_f", "one"], "_g"), ("Mul", [y + "_g", x], "_h"),
            ("Mul", [y + "_h", "coef"], "_i"), ("Tanh", [y + "_i"], "_b"),
            ("Add", [y + "_b", "one"], "_c"), ("Mul", [y + "_c", x], "_d"),
            ("Mul", [y + "_d", "half"], ""),
        ]
        for op, inputs, suffix in steps:
            model.graph.node.append(h.make_node(op, inputs, [y + suffix], name=node.name + suffix))
    onnx.save(model, output)


def main():
    if sys.version_info[:2] != (3, 13) or sys.platform != "win32":
        raise SystemExit("这套环境使用 Windows x64 与 Python 3.13")
    MODELS.mkdir(parents=True, exist_ok=True)
    sys.path.insert(2, str(HOME / "dev"))
    install(HOME / "packages", [
        "numpy==2.2.4", "scipy==1.15.2", "Pillow==12.3.0", "PyMuPDF==1.28.0", "turbojpeg==0.0.2",
        "flatbuffers==26.12.11", "protobuf==7.37.0", "packaging==26.4",
        "sympy==1.14.0", "mpmath==1.3.0",
    ])
    install(HOME / "directml", ["onnxruntime-directml==1.24.4"])
    install(HOME / "dev", ["onnx==1.23.2", "ml-dtypes==0.7.0", "typing-extensions==4.15.0"])
    from comicfix.vision import MODEL, MODEL_SHA256, Detector
    from comicfix.lettering import SOURCES as OCR_SOURCES
    from comicfix import figures
    for file, (reference, checksum) in (SOURCES | OCR_SOURCES).items():
        fetch(MODELS / file, reference, checksum)
    fetch(figures.MODEL, figures.SOURCE, figures.SHA256)
    if not MODEL.exists() or sha(MODEL) != MODEL_SHA256 or "--rebuild" in sys.argv:
        part = MODEL.with_suffix(".building")
        convert(MODELS / "tinylens-base.onnx", part)
        if sha(part) != MODEL_SHA256:
            raise RuntimeError("模型转换后校验失败")
        part.replace(MODEL)
    from PIL import Image
    detector = Detector()
    with Image.new("RGB", (224, 224), "white") as sample:
        sample.paste("black", (32, 32, 192, 96))
        detector(sample)
    print(f"本地模型已就绪，{detector.device}")


if __name__ == "__main__":
    main()
