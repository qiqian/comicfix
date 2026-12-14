"""本机复核桥。窗口独占登记库时，外部进程只通过认证的本机命名管道请求窗口代办。"""

from contextlib import ExitStack
from hashlib import sha256
import json
from multiprocessing import AuthenticationError, connection
import os
from pathlib import Path
import secrets
from threading import Event, Thread, Timer
from time import monotonic, sleep

from . import HOME, LIBRARY, PROJECT
from .ledger import Workspace, key

if os.name == "nt":
    import _winapi as win


_PREFIX = r"\\.\pipe\comicfix-review-"
_BUFFER = 64 * 1024
_MAX_REQUEST = 48 * 1024
_MAX_REPLY = 16 * 1024**2
_AUTH_TIMEOUT = 2.
_REPLY_TIMEOUT = 45.
_SEND_TIMEOUT = 3.
_BUSY = "漫画校正正在运行但复核桥未就绪。若旧版窗口仍在运行，请安全停止、关闭并重新打开后重试。"


def _descriptor(home, state):
    # 密钥只放在本机用户目录中，绝不写入共享书库。
    tag = sha256(key(Path(state)).encode("utf-8")).hexdigest()[:24]
    return Path(home) / f"review-{tag}.json"


def _dump(obj, limit):
    try:
        data = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("复核消息不是有效的 JSON") from exc
    if len(data) > limit:
        raise ValueError("复核消息过大，请减少每批页数")
    return data


def _discover(path):
    try:
        with path.open("rb") as source:
            info = json.loads(source.read(513))
        # 不采用文件提供的主机名或任意路径。
        sid, secret = bytes.fromhex(info["session"]), bytes.fromhex(info["key"])
        if len(sid) == 16 and len(secret) == 32:
            return _PREFIX + sid.hex(), secret
    except (OSError, KeyError, ValueError, TypeError, RecursionError):
        pass
    return None


def _listen(name, first=False):
    flags = win.PIPE_ACCESS_DUPLEX | win.FILE_FLAG_OVERLAPPED
    if first:
        flags |= win.FILE_FLAG_FIRST_PIPE_INSTANCE
    mode = win.PIPE_TYPE_MESSAGE | win.PIPE_READMODE_MESSAGE | 0x08  # PIPE_REJECT_REMOTE_CLIENTS
    return connection.PipeConnection(win.CreateNamedPipe(
        name, flags, mode, 2, _BUFFER, _BUFFER, 1000, win.NULL))


def _accept(pipe, stopping):
    # 标准 Listener.accept() 会无限等待。使用同一套 Windows 重叠 I/O，允许空闲时退出。
    try:
        operation = win.ConnectNamedPipe(pipe.fileno(), overlapped=True)
    except OSError as exc:
        if exc.winerror in (win.ERROR_PIPE_CONNECTED, win.ERROR_NO_DATA):
            return exc.winerror == win.ERROR_PIPE_CONNECTED
        raise
    while win.WaitForSingleObject(operation.event, 100) == win.WAIT_TIMEOUT:
        if stopping.is_set():
            operation.cancel()
            break
    _, error = operation.GetOverlappedResult(True)
    return not error and not stopping.is_set()


def _connect(name):
    deadline = monotonic() + _AUTH_TIMEOUT
    flags = win.FILE_FLAG_OVERLAPPED | 0x00100000  # SECURITY_SQOS_PRESENT | SECURITY_ANONYMOUS
    while True:
        try:
            handle = win.CreateFile(name, win.GENERIC_READ | win.GENERIC_WRITE, 0, win.NULL,
                                    win.OPEN_EXISTING, flags, win.NULL)
            break
        except OSError as exc:
            if exc.winerror != win.ERROR_PIPE_BUSY or monotonic() >= deadline:
                raise
            sleep(.04)
    pipe = connection.PipeConnection(handle)
    try:
        win.SetNamedPipeHandleState(handle, win.PIPE_READMODE_MESSAGE, None, None)
        return pipe
    except OSError:
        pipe.close()
        raise


class _Channel:
    """认证使用标准库的双向挑战。业务消息只传有长度上限的 JSON。"""

    def __init__(self, pipe, stopping=None):
        self.pipe = pipe
        self.stopping = stopping

    def recv_bytes(self, maxlength, timeout=_AUTH_TIMEOUT):
        end = monotonic() + timeout
        while not self.pipe.poll(.1):
            if monotonic() >= end or (self.stopping and self.stopping.is_set()):
                raise TimeoutError("等待复核消息超时")
        return self.pipe.recv_bytes(maxlength)

    def send_bytes(self, data):
        # 每个连接只处理一条请求，挑战和短消息均可一次放入管道缓冲区。
        if len(data) <= _MAX_REQUEST:
            self.pipe.send_bytes(data)
            return
        # 客户端在等待缩略图时退出或停止读取，不能让窗口一直等在写管道上。
        timer = Timer(_SEND_TIMEOUT, self.pipe.close)
        timer.daemon = True
        timer.start()
        try:
            self.pipe.send_bytes(data)
        finally:
            timer.cancel()
            timer.join()


def _validate(method, params):
    if (method not in ("status", "next", "received", "submit", "restore", "correct", "reopen_pair")
            or type(params) is not dict):
        raise ValueError("无效的复核请求")
    if {"path", "state", "home", "library", "workspace"} & params.keys():
        raise ValueError("复核请求不接受自定义路径")


def _dispatch(workspace, library, method, params):
    from .precheck import dispatch
    result = dispatch(workspace, library, method, params)
    if type(result) is not dict:
        raise ValueError("复核结果格式错误")
    return result


class Bridge(Thread):
    def __init__(self, workspace, home, library, changed):
        super().__init__(name="comicfix-review-bridge", daemon=True)
        self.workspace, self.library, self.changed = workspace, library, changed
        self.path = _descriptor(home, workspace.state)
        self.stopping = Event()
        self.ready = Event()
        self.last_error = ""

    def stop(self):
        self.stopping.set()

    def _serve(self, client, secret):
        channel = _Channel(client, self.stopping)
        connection.deliver_challenge(channel, secret)
        connection.answer_challenge(channel, secret)
        data = channel.recv_bytes(_MAX_REQUEST)
        try:
            msg = json.loads(data)
            if type(msg) is not dict or set(msg) != {"method", "params"}:
                raise ValueError("无效的复核消息")
            method, params = msg["method"], msg["params"]
            _validate(method, params)
            if self.stopping.is_set():
                return
            result = _dispatch(self.workspace, self.library, method, params)
            if method != "status":
                self.changed()
            response = _dump({"result": result}, _MAX_REPLY)
        except Exception as exc:
            response = _dump({"error": (str(exc) or "复核请求失败")[:512]}, _MAX_REPLY)
        channel.send_bytes(response)

    def run(self):
        secret, sid = secrets.token_bytes(32), secrets.token_hex(16)
        address = _PREFIX + sid
        tmp = self.path.with_suffix("." + sid + ".tmp")
        listener = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            listener = _listen(address, first=True)
            tmp.write_bytes(_dump({"session": sid, "key": secret.hex()}, 512))
            tmp.replace(self.path)
            self.ready.set()
            while not self.stopping.is_set():
                with listener as client:
                    accepted = _accept(client, self.stopping)
                    if self.stopping.is_set():
                        break
                    listener = _listen(address)
                    if accepted:
                        try:
                            self._serve(client, secret)
                        except (OSError, EOFError, AuthenticationError, ValueError):
                            # 未通过认证、提前断开或消息超限都只影响当次连接。
                            pass
        except Exception as exc:
            self.last_error = str(exc) or type(exc).__name__
        finally:
            if listener is not None:
                listener.close()
            try:
                tmp.unlink(missing_ok=True)
                if _discover(self.path) == (address, secret):
                    self.path.unlink(missing_ok=True)
            except OSError:
                pass  # 遗留地址会在下次启动时被替换，客户端也可以回退。
            self.ready.set()


def _remote(pipe, secret, payload):
    channel = _Channel(pipe)
    try:
        connection.answer_challenge(channel, secret)
        connection.deliver_challenge(channel, secret)
        channel.send_bytes(payload)
        reply = json.loads(channel.recv_bytes(_MAX_REPLY, _REPLY_TIMEOUT))
    except (OSError, EOFError, AuthenticationError, ValueError, RecursionError) as exc:
        # 请求可能已经执行，不能切换到直连后重复提交。
        raise RuntimeError("复核连接超时或中断，请先查询最新状态再重试") from exc
    if type(reply) is dict:
        if type(reply.get("result")) is dict:
            return reply["result"]
        if type(reply.get("error")) is str:
            raise ValueError(reply["error"])
    raise RuntimeError("复核窗口返回了无效响应")


def _request(method, params, payload, state, home, library):
    path = _descriptor(home, state)
    deadline = monotonic() + .75
    while True:
        endpoint = _discover(path) if os.name == "nt" else None
        if endpoint:
            try:
                pipe = _connect(endpoint[0])
            except OSError:
                pass  # 尚未发出请求，陈旧地址可以尝试直连。
            else:
                with pipe:
                    return _remote(pipe, endpoint[1], payload)
        workspace = Workspace(Path(state))
        with ExitStack() as stack:
            try:
                stack.enter_context(workspace.use())
            except RuntimeError as exc:
                if monotonic() >= deadline:
                    raise RuntimeError(_BUSY) from exc
                sleep(.05)  # 窗口可能刚取得 run.lock，仍在启动复核桥。
                continue
            result = _dispatch(workspace, Path(library), method, params)
            _dump({"result": result}, _MAX_REPLY)
            return result


def request(method, params, *, state=PROJECT, home=HOME, library=LIBRARY):
    """窗口已打开时由窗口代办。只有在请求尚未发出时才允许回退到独占直连。"""
    _validate(method, params)
    payload = _dump({"method": method, "params": params}, _MAX_REQUEST)
    try:
        return _request(method, params, payload, state, home, library)
    except (RuntimeError, ValueError):
        raise
    except Exception as exc:
        raise RuntimeError(str(exc) or "复核请求失败") from exc
