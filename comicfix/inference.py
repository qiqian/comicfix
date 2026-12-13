"""桌面 AI 运行在单独的进程里，避免模型初始化、CPU 算子长时间占用界面线程。"""

from concurrent.futures import ProcessPoolExecutor
from contextlib import AbstractContextManager
from multiprocessing import get_context, shared_memory

from PIL import Image


def _load(device):
    global _model
    from .vision import Detector
    _model = Detector(device)
    return _model.device


def _predict(name, size, swapped, regular):
    shared = shared_memory.SharedMemory(name=name)
    try:
        with Image.frombuffer("RGB", size, shared.buf, "raw", "RGB", 0, 1) as page:
            page.info["_comic_swapped"] = swapped
            page.info["_comic_regular"] = regular
            return _model(page)
    finally:
        shared.close()


class BackgroundModel(AbstractContextManager):
    def __init__(self):
        self.pool = None
        self.buffer = None

    def load(self, device):
        self.pool = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
        self.device = self.pool.submit(_load, device).result()
        return self

    def _release(self):
        if self.buffer:
            self.buffer.close()
            self.buffer.unlink()
            self.buffer = None

    def __call__(self, page):
        if page.mode != "RGB":
            raise ValueError("AI 输入需为 RGB")
        length = 3 * page.width * page.height
        if self.buffer is None or self.buffer.size < length:
            self._release()
            self.buffer = shared_memory.SharedMemory(create=True, size=max(8 << 20, length))
        self.buffer.buf[:length] = page.tobytes()
        return self.pool.submit(_predict, self.buffer.name, page.size,
                                bool(page.info.get("_comic_swapped")),
                                bool(page.info.get("_comic_regular"))).result()

    def __exit__(self, *exc):
        try:
            if self.pool:
                self.pool.shutdown(wait=True, cancel_futures=True)
        finally:
            self._release()
