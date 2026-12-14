"""MCP 协议测试。所有业务调用均用假数据，绝不打开用户书库。"""
import base64
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, call, patch

import comic_review_mcp as mcp


def rpc(method, params=None, request_id=1):
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}


def tool(method, **kwargs):
    return rpc("tools/call", {"name": "comic_review_" + method, "arguments": kwargs})


def invoke(method, **kwargs):
    return mcp.dispatch(tool(method, **kwargs))["result"]


def wire(msg):
    return json.dumps(msg, ensure_ascii=False).encode() + b"\n"


def status(**kwargs):
    return {"pending": 0, "in_flight": 0, "manual": 7, "kept": 3,
            "scanning": True, "scan_id": "a-1", **kwargs}


def entry(**kwargs):
    return {"token": "a_123", "decision": "keep", "layout": "panels", "join": "none",
            "reason": "下方页码正立", **kwargs}


def reopen_args(**kwargs):
    return {"scan_id": "a-1", "book": "示例[01].cbz", "names": ["0020.jpg", "0019.jpg"],
            "angles": [0, 0], "join": "horizontal", "reason": "人物衣褶似乎在中央相接", **kwargs}


class ReviewMCPTests(unittest.TestCase):
    def setUp(self):
        stub = patch.object(mcp, "_request")
        self.request = stub.start()
        self.addCleanup(stub.stop)

    def test_stdio_isolated_no_project_or_site_packages(self):
        # 隔离模式下不能导入 comicfix。握手和工具枚举必须依旧可用。
        commands = [
            rpc("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                               "clientInfo": {"name": "test", "version": "1"}}),
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            rpc("tools/list", request_id="list"),
            rpc("ping", request_id=3),
            rpc("tools/call", {"name": "other"}, 4),
            rpc("tools/call", {"name": "comic_review_next", "arguments": {"path": "xx"}}, 5),
            rpc("unrecognized", request_id=6),
        ]
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(Path(mcp.__file__).resolve())],
            input=b"".join(map(wire, commands)), timeout=10,
            capture_output=True, check=True,
        )
        self.assertEqual(proc.stderr, b"")
        replies = [json.loads(line) for line in proc.stdout.splitlines()]
        self.assertEqual([r["id"] for r in replies], [1, "list", 3, 4, 5, 6])
        hello, listing, pong, unknown, bad, missing = replies
        self.assertEqual(hello["result"]["protocolVersion"], "2025-11-25")
        self.assertIn("复核漫画", hello["result"]["instructions"])
        self.assertIn("comic_review_received", hello["result"]["instructions"])
        self.assertIn("comic_review_restore", hello["result"]["instructions"])
        self.assertIn("comic_review_correct", hello["result"]["instructions"])
        self.assertIn("comic_review_reopen_pair", hello["result"]["instructions"])
        self.assertIn("不取图、不开新轮", hello["result"]["instructions"])
        self.assertIn("60 秒", hello["result"]["instructions"])
        self.assertIn("10 分钟", hello["result"]["instructions"])
        tools = listing["result"]["tools"]
        self.assertIn("上、下半页", hello["result"]["instructions"])
        self.assertIn("横拼", hello["result"]["instructions"])
        self.assertIn("竖拼", hello["result"]["instructions"])
        submit = tools[2]["inputSchema"]["properties"]["decisions"]["items"]
        self.assertEqual(set(submit["required"]), {"token", "layout", "join", "decision", "reason"})
        self.assertEqual(set(submit["properties"]["layout"]["enum"]),
                         {"panels", "blank", "single", "half", "spread", "unclear"})
        self.assertEqual(set(submit["properties"]["join"]["enum"]),
                         {"none", "horizontal", "vertical", "both", "unclear"})
        self.assertEqual([t["name"] for t in tools],
                         ["comic_review_status", "comic_review_next", "comic_review_submit",
                          "comic_review_received", "comic_review_restore", "comic_review_correct",
                          "comic_review_reopen_pair"])
        receipt = tools[3]["inputSchema"]
        self.assertEqual(receipt["required"], ["scan_id", "tokens"])
        self.assertTrue(receipt["properties"]["tokens"]["uniqueItems"])
        restore = tools[4]["inputSchema"]
        self.assertEqual(restore["required"], ["scan_id", "tokens"])
        self.assertTrue(restore["properties"]["tokens"]["uniqueItems"])
        self.assertEqual(restore["properties"]["tokens"]["items"], receipt["properties"]["tokens"]["items"])
        self.assertEqual(restore["properties"]["target"]["enum"], ["waiting", "manual"])
        self.assertEqual(restore["properties"]["target"]["default"], "waiting")
        self.assertIn("legacy_reasons", restore["properties"])
        correct = tools[5]["inputSchema"]
        self.assertEqual(correct["required"], ["scan_id", "decisions"])
        self.assertEqual(correct["properties"]["decisions"]["items"], submit)
        self.assertEqual(correct["properties"]["legacy_reasons"], restore["properties"]["legacy_reasons"])
        self.assertIn("更正成功后仍用原 token", tools[5]["description"])
        self.assertIn("pair_clear=true", tools[5]["description"])
        reopen = tools[6]["inputSchema"]
        self.assertEqual(set(reopen["required"]), set(reopen_args()))
        self.assertEqual(set(reopen["properties"]), set(reopen_args()))
        self.assertTrue(reopen["properties"]["names"]["uniqueItems"])
        self.assertEqual(reopen["properties"]["angles"]["items"]["enum"], [0, 90, 180, 270])
        self.assertEqual(reopen["properties"]["join"]["enum"], ["horizontal", "vertical"])
        self.assertIn("用户明确指定", tools[6]["description"])
        self.assertIn("禁止用于自动复核", tools[6]["description"])
        for t in tools:
            self.assertFalse(t["inputSchema"]["additionalProperties"])
            self.assertIn("复核漫画", t["description"])
        self.assertTrue(tools[0]["annotations"]["readOnlyHint"])
        for t in tools[1:]:
            self.assertIn("scan_id", t["inputSchema"]["required"])
            self.assertFalse(t["annotations"]["readOnlyHint"])
            self.assertIn("接受修改", t["description"])
        self.assertEqual(pong["result"], {})
        self.assertEqual(unknown["error"]["code"], -32602)
        self.assertIn("参数", bad["result"]["content"][0]["text"])
        self.assertEqual(missing["error"]["code"], -32601)

    def test_protocol_discovery_and_version_negotiation(self):
        meta = {"io.modelcontextprotocol/protocolVersion": mcp.CURRENT}
        for name in ("server/discover", "tools/list"):
            self.assertEqual(mcp.dispatch(rpc(name, {"_meta": meta}))["result"]["resultType"], "complete")
        meta["io.modelcontextprotocol/protocolVersion"] = "unknown"
        msg = tool("next")
        msg["params"]["_meta"] = meta
        self.assertEqual(mcp.dispatch(msg)["error"]["code"], -32022)
        hello = mcp.dispatch(rpc("initialize", {"protocolVersion": "unknown"}))
        self.assertEqual(hello["result"]["protocolVersion"], mcp.LEGACY[0])
        self.request.assert_not_called()

    def test_joined_spread_guidance_reaches_clients_without_a_new_layout(self):
        hello = mcp.dispatch(rpc("initialize", {"protocolVersion": mcp.CURRENT}))["result"]
        tools = {t["name"]: t for t in mcp.dispatch(rpc("tools/list"))["result"]["tools"]}
        for guide in (hello["instructions"], tools["comic_review_next"]["description"],
                      tools["comic_review_submit"]["description"]):
            self.assertIn("白色接缝", guide)
            self.assertIn("连续对齐", guide)
            self.assertIn("layout=panels、join=none", guide)
            self.assertIn("普通页即使已拼好也要判断方向", guide)
            self.assertIn("layout_only=true", guide)
        self.request.assert_not_called()
        self.request.return_value = status()
        cases = [entry(reason="中缝两侧背景相接，双页已拼好"),
                 entry(token="b_321", decision="right", reason="双页已拼好，页码需右转")]
        self.assertFalse(invoke("submit", scan_id="a-1", decisions=cases)["isError"])
        self.request.assert_called_once_with("submit", {"scan_id": "a-1", "decisions": cases})

    def test_pair_guidance_and_flags_distinguish_trial_from_already_stitched(self):
        for guide in (mcp.GUIDE, mcp.TOOLS[1]["description"], mcp.TOOLS[2]["description"]):
            self.assertIn("pair=horizontal", guide)
            self.assertIn("pair_clear=true", guide)
            self.assertIn("pair_checked=true", guide)
            self.assertIn("single 和 half", guide)
            self.assertIn("人物靠边", guide)
            self.assertIn("白色接缝", guide)
        self.assertIn("pair_checked=true", mcp.ENTRY["properties"]["decision"]["description"])
        self.assertTrue(invoke("submit", scan_id="a-1", decisions=[entry(layout="half", pair_checked=True)])["isError"])
        self.request.assert_not_called()
        jpeg = base64.b64encode(b"\xff\xd8").decode()
        items = [dict(token="first", jpeg=jpeg, pair="horizontal", angles=[0, 90], split=459,
                      names=["secret.png", "book.jpg"], reason="secret"),
                 dict(token="second", jpeg=jpeg, pair="vertical", angles=[0, 0], split=321),
                 dict(token="third", jpeg=jpeg, pair_checked=True)]
        self.request.return_value = status(items=items, in_flight=3)
        result = invoke("next", scan_id="a-1")["content"]
        self.assertEqual([c["type"] for c in result], ["text"] + ["text", "image"]*3)
        self.assertNotIn("secret", str(result))
        self.assertIn("pair=horizontal angles=0,90 split=x459", result[1]["text"])
        self.assertTrue(result[1]["text"].endswith("\ntoken=first"))
        self.assertIn("pair=vertical angles=0,0 split=y321", result[3]["text"])
        self.assertEqual(result[5]["text"], "pair_checked=true\ntoken=third")
        items[0]["angles"] = [0, "secret"]
        invalid = invoke("next", scan_id="a-1")
        self.assertTrue(invalid["isError"])
        self.assertNotIn("secret", str(invalid))

    def test_pair_confirmation_is_a_strict_boolean(self):
        for invalid in (1, None, "true"):
            self.assertTrue(invoke("submit", scan_id="a-1", decisions=[entry(pair_clear=invalid)])["isError"])
        self.request.assert_not_called()
        self.request.return_value = status()
        cases = [entry(pair_clear=True)]
        self.assertFalse(invoke("submit", scan_id="a-1", decisions=cases)["isError"])
        self.request.assert_called_once_with("submit", {"scan_id": "a-1", "decisions": cases})

    def test_bad_stream_resynchronizes_and_notifications_never_act(self):
        notice = tool("submit", scan_id="a-1", decisions=[entry()])
        del notice["id"]
        src = (b"\xff\n" + b"[" * 5000 + b"\n" + b'{"id":1,"id":2}\n'
               + b"x" * (mcp.MAX_LINE * 3) + b"\n" + wire(notice) + wire(rpc("ping")))
        sink = BytesIO()
        mcp.serve(BytesIO(src), sink)
        *errors, pong = map(json.loads, sink.getvalue().splitlines())
        self.assertEqual([r["error"]["code"] for r in errors], [-32700, -32700, -32700, -32600])
        self.assertEqual(pong["result"], {})
        self.request.assert_not_called()

    def test_status_contains_counts_only(self):
        self.request.return_value = status(path="sensitive", items=[{"jpeg": "images"}], page=137)
        response = invoke("status")
        self.request.assert_called_once_with("status", {})
        self.assertEqual(len(response["content"]), 1)
        self.assertEqual(json.loads(response["content"][0]["text"]), status())

    def test_status_wait_stops_on_progress_end_or_new_round(self):
        for changed in (status(pending=1), status(scanning=False), status(scan_id="b-2")):
            self.request.reset_mock()
            self.request.side_effect = [status(), changed]
            with patch.object(mcp.time, "sleep") as sleep:
                result = invoke("status", wait_seconds=20)
            self.assertEqual(json.loads(result["content"][0]["text"]), changed)
            self.assertEqual(self.request.call_args_list, [call("status", {}), call("status", {})])
            sleep.assert_called_once()
            self.assertTrue(2 <= sleep.call_args.args[0] <= 3)

    def test_status_wait_timeout_and_early_return(self):
        self.request.return_value = status()
        now = [0.]
        with patch.object(mcp.time, "monotonic", side_effect=lambda: now[0]), \
                patch.object(mcp.time, "sleep", side_effect=lambda n: now.__setitem__(0, now[0] + n)):
            self.assertFalse(invoke("status", wait_seconds=20)["isError"])
            self.assertEqual(now[0], 20)
            self.assertTrue(7 <= self.request.call_count <= 11)
            for changed in (status(pending=1), status(scanning=False), status(busy=True)):
                self.request.return_value = changed
                invoke("status", wait_seconds=20)
                self.assertEqual(now[0], 20)

    def test_finished_scan_waits_for_other_reviewers_or_lease_expiration(self):
        for pending in (0, 1):
            settled = status(scanning=False, pending=pending)
            self.request.side_effect = [status(scanning=False, in_flight=1), settled]
            with patch.object(mcp.time, "sleep") as sleep:
                result = invoke("status", wait_seconds=20)
            sleep.assert_called_once()
            self.assertEqual(json.loads(result["content"][0]["text"]), settled)
        self.request.side_effect = None
        self.request.return_value = status(scanning=False, in_flight=2, pending=1)
        with patch.object(mcp.time, "sleep") as sleep:
            result = invoke("status", wait_seconds=20)
        sleep.assert_not_called()
        self.assertEqual(json.loads(result["content"][0]["text"])["in_flight"], 2)

    def test_empty_batch_after_concurrent_claim_is_normal(self):
        concurrent = status(scanning=False, pending=0, in_flight=2)
        self.request.return_value = dict(concurrent, items=[])
        result = invoke("next", scan_id="a-1")
        self.assertFalse(result["isError"])
        self.assertEqual(json.loads(result["content"][0]["text"]), concurrent)

    def test_image_blocks_in_order_and_tokens_in_text(self):
        items = [{"token": f"t{i}", "jpeg": base64.b64encode(b"\xff\xd8" + bytes([i])).decode()}
                 for i in range(2)]
        self.request.return_value = status(items=items, pending=2)
        response = invoke("next", scan_id="a-1")
        self.request.assert_called_once_with("next", {"limit": 4, "scan_id": "a-1"})
        blocks = response["content"]
        self.assertEqual(len(blocks), 5)
        self.assertEqual(json.loads(blocks[0]["text"]), status(pending=2))
        for i, item in enumerate(items):
            self.assertEqual(blocks[2*i + 1], {"type": "text", "text": "token=" + item["token"]})
            self.assertEqual(blocks[2*i + 2], {"type": "image", "data": item["jpeg"],
                                               "mimeType": "image/jpeg"})
            self.assertFalse(any(item["jpeg"] in b.get("text", "") for b in blocks))

    def test_submit_only_passes_validated_batch(self):
        updates = [entry(token=f"t{i}", decision=d) for i, d in enumerate(mcp.DECISIONS)]
        self.request.return_value = status()
        response = invoke("submit", scan_id="a-1", decisions=updates)
        self.request.assert_called_once_with("submit", {"scan_id": "a-1", "decisions": updates})
        self.assertFalse(response["isError"])

    def test_mark_only_reopened_thumbnails(self):
        items = [{"token": f"t{i}", "jpeg": base64.b64encode(b"\xff\xd8").decode()} for i in range(2)]
        items[0]["layout_only"] = True
        self.request.return_value = status(items=items, in_flight=2)
        result = invoke("next", scan_id="a-1")["content"]
        self.assertEqual(result[1]["text"], "layout_only=true\ntoken=t0")
        self.assertEqual(result[3]["text"], "token=t1")

    def test_batch_receipt_only_acknowledges_fully_received_images(self):
        tokens = [f"{i:064x}" for i in range(6)]
        items = [{"token": t, "jpeg": base64.b64encode(b"\xff\xd8\xff\xd9").decode()} for t in tokens]
        offered = status(in_flight=6, sending=6)
        confirmed = status(in_flight=5, sending=0, received=5, stale=1)
        self.request.side_effect = [dict(offered, items=items), dict(confirmed, items=items, tokens=tokens)]
        result = invoke("next", scan_id="a-1", limit=6)
        self.assertEqual(json.loads(result["content"][0]["text"]), offered)
        self.request.assert_called_once_with("next", {"scan_id": "a-1", "limit": 6})
        reply = invoke("received", scan_id="a-1", tokens=tokens)
        self.assertFalse(reply["isError"])
        self.request.assert_called_with("received", {"scan_id": "a-1", "tokens": tokens})
        self.assertEqual(self.request.call_count, 2)
        self.assertEqual(len(reply["content"]), 1)
        self.assertEqual(json.loads(reply["content"][0]["text"]), confirmed)

    def test_received_invalid_tokens_and_fields_do_not_call_bridge(self):
        token = "a" * 64
        for args in ({"tokens": [token]}, {"scan_id": "a-1"},
                     {"scan_id": "a-1", "tokens": [token], "path": "other"},
                     {"scan_id": "a-1", "tokens": [token], "decision": "keep"}):
            self.assertTrue(invoke("received", **args)["isError"])
        for tokens in (None, [], token, [token] * 2, [None], [True], [1], [[token]], [{}],
                       [token + "\n"], [token[:-1]], [token + "0"], ["g" * 64],
                       [f"{i:064x}" for i in range(7)]):
            self.assertTrue(invoke("received", scan_id="a-1", tokens=tokens)["isError"])
        self.request.assert_not_called()

    def test_received_no_retry_or_fallback_on_round_change_or_legacy_error(self):
        self.request.side_effect = [status(scan_id="other"), ValueError("模拟旧窗口")]
        for count in (1, 2):
            response = invoke("received", scan_id="a-1", tokens=["a" * 64])
            self.assertTrue(response["isError"])
            self.assertEqual(self.request.call_count, count)
            self.assertEqual(self.request.call_args.args[0], "received")

    def test_restore_defaults_and_original_reasons_return_only_counts_and_indices(self):
        tokens = [f"{i:064x}" for i in range(6)]
        summary = status(restored=2, stale=4, restored_indices=[1, 4], pending=2, inbox=9, sending=0)
        self.request.return_value = dict(summary, items=[{"jpeg": "secret"}], path="secret", tokens=tokens,
                                         legacy_reasons=["原判断"], submitted=3, forwarded=1, received=1)
        result = invoke("restore", scan_id="a-1", tokens=tokens)
        self.assertFalse(result["isError"])
        self.request.assert_called_once_with("restore", dict(scan_id="a-1", tokens=tokens, target="waiting"))
        block, = result["content"]
        self.assertEqual(block["type"], "text")
        self.assertEqual(json.loads(block["text"]), summary)
        args = dict(scan_id="a-1", target="manual", tokens=tokens[:2], legacy_reasons=["页" * 100, "原判断"])
        self.request.return_value = status(restored=0, stale=2, restored_indices=[])
        result = invoke("restore", **args)
        self.assertFalse(result["isError"])
        self.request.assert_called_with("restore", args)
        self.assertEqual(self.request.call_count, 2)
        self.assertEqual(json.loads(result["content"][0]["text"]), self.request.return_value)

    def test_reopen_pair_preserves_order_and_returns_counts_only(self):
        for args, changed in ((reopen_args(), 1),
                              (reopen_args(book="卷二.EPUB", names=["书/上.jpg", "书/下.jpg"],
                                           angles=[90, 270], join="vertical"), 0),
                              (reopen_args(book="书名.zip", angles=[180, 0], reason="字"*100), 1)):
            with self.subTest(args=args):
                self.request.reset_mock()
                summary = status(reopened=changed, stale=1-changed)
                self.request.return_value = dict(summary, path="secret", book=args["book"], names=args["names"],
                                                 reason=args["reason"], items=[{"jpeg": "secret"}],
                                                 restored_indices=[0], submitted=1, received=1)
                reply = invoke("reopen_pair", **args)
                self.request.assert_called_once_with("reopen_pair", args)
                self.assertFalse(reply["isError"])
                block, = reply["content"]
                self.assertEqual(block["type"], "text")
                self.assertEqual(json.loads(block["text"]), summary)

    def test_reopen_pair_requires_explicit_archive_members_and_valid_quarter_turns(self):
        valid = reopen_args()
        for key in valid:
            self.assertTrue(invoke("reopen_pair", **{k: v for k, v in valid.items() if k != key})["isError"])
        for key in ("path", "target", "tokens", "legacy_reasons"):
            self.assertTrue(invoke("reopen_pair", **reopen_args(**{key: "extra"}))["isError"])
        for key, cases in (
                ("book", (None, "", [], ".cbz", "卷一", "卷一.pdf", "a/b.cbz", r"C:\书.cbz",
                          r"..\书.zip", "D:书.epub", "*.cbz", "书\n名.cbz", "书\x00.cbz")),
                ("names", (None, [], "ab", ["a"], ["a", "b", "c"], ["a", "a"], ["", "a"], ["a", None],
                           ["a", []], ["a", "/b"], ["a", "../b"], ["a", "x/../b"], ["a", r"x\b"],
                           ["a", "C:/b"], ["a", "b/"], ["a", "b\x00"], ["a", "b\n"])),
                ("angles", (None, [], [0], [0, 90, 180], [0, False], [0, "90"], [0, 90.], [360, 0], [-90, 0])),
                ("join", (None, True, [], "both", "none", "unclear")),
                ("reason", (None, "", [], "english", "字\n字", "字"*101))):
            for value in cases:
                with self.subTest(field=key, value=value):
                    args = reopen_args(**{key: value})
                    self.assertTrue(invoke("reopen_pair", **args)["isError"])
                    with self.assertRaises(mcp.InvalidInput):
                        mcp.validate_reopen_pair(**{k: v for k, v in args.items() if k != "scan_id"})
        self.request.assert_not_called()

    def test_reopen_pair_never_retries_ambiguous_results_or_legacy_window(self):
        cases = [status(), status(reopened=1), status(stale=1), status(reopened=0, stale=0),
                 status(reopened=1, stale=1), status(reopened=True, stale=0), status(reopened=1, stale=False),
                 status(reopened=2, stale=-1), status(reopened=1, stale=0, scan_id="other"),
                 status(reopened=1, stale=0, scan_id=None), status(reopened=1, stale=0, busy=True),
                 RuntimeError("secret"), ValueError("无效的复核请求")]
        self.request.side_effect = cases
        for i in range(len(cases)):
            result = invoke("reopen_pair", **reopen_args())
            self.assertTrue(result["isError"])
            self.assertNotIn("secret", str(result))
            self.assertEqual(self.request.call_count, i+1)
        self.assertIn("安全停止后重开", result["content"][0]["text"])

    def test_restore_rejects_invalid_targets_tokens_reasons_and_extra_fields(self):
        token = "a" * 64
        args = dict(scan_id="a-1", tokens=[token])
        for bad in ({}, {"tokens": [token]}, {"scan_id": "a-1"}, dict(args, scan_id="bad id"),
                    dict(args, path="other"), dict(args, decision="keep"), dict(args, reason="错误")):
            self.assertTrue(invoke("restore", **bad)["isError"])
        for field, values in (
                ("tokens", ([], None, token, [token, token], ["g"*64], [token[:-1]], [token+"\n"],
                            [False], [[token]], [f"{i:064x}" for i in range(7)])),
                ("target", (None, "", "keep", "manual ", True, [])),
                ("legacy_reasons", (None, [], "原文", ["原文", "多余"], [None], [False], [[]],
                                    [""], ["x"], ["页\n码"], ["页" * 101]))):
            for value in values:
                with self.subTest(field=field, value=value):
                    self.assertTrue(invoke("restore", **{**args, field: value})["isError"])
        self.request.assert_not_called()

    def test_correct_sends_complete_decisions_without_restoring_or_refetching(self):
        batch = [entry(token=f"{i:064x}", decision=d) for i, d in enumerate(mcp.DECISIONS)]
        batch[0]["pair_clear"] = True
        batch[1].update(join="horizontal", layout="spread", reason="分界处人物相连")
        args = dict(scan_id="a-1", decisions=batch)
        summary = status(corrected=4, stale=1, corrected_indices=[0, 2, 3, 4])
        self.request.return_value = dict(summary, path="secret", decisions=batch, restored=4, restored_indices=[0],
                                         items=[{"jpeg": "secret"}], submitted=3)
        reply = invoke("correct", **args)
        self.request.assert_called_once_with("correct", args)
        self.assertFalse(reply["isError"])
        block, = reply["content"]
        self.assertEqual(json.loads(block["text"]), summary)
        old = dict(scan_id="a-1", decisions=[entry(token="f"*64, decision="left")], legacy_reasons=["原先判断正立"])
        self.request.return_value = status(corrected=1, stale=0, corrected_indices=[0])
        self.assertFalse(invoke("correct", **old)["isError"])
        self.request.assert_called_with("correct", old)
        self.assertEqual(self.request.call_count, 2)

    def test_correct_rejects_partial_decisions_and_mismatched_legacy_reasons(self):
        item = entry(token="a"*64)
        args = dict(scan_id="a-1", decisions=[item])
        for key in item:
            partial = {k: v for k, v in item.items() if k != key}
            self.assertTrue(invoke("correct", scan_id="a-1", decisions=[partial])["isError"])
        for overrides in (dict(target="manual"), dict(tokens=["a"*64]), dict(decisions=[item]*2),
                          dict(legacy_reasons=None), dict(legacy_reasons=["原文", "多余"]),
                          dict(legacy_reasons=["abc"]), dict(legacy_reasons=["单\n行"]), dict(legacy_reasons=[])):
            self.assertTrue(invoke("correct", **{**args, **overrides})["isError"])
        for bad in (dict(token="a"*63), dict(reason=""), dict(decision="turn"), dict(pair_clear=1),
                    dict(join="unknown"), dict(layout=None), dict(path="other")):
            self.assertTrue(invoke("correct", scan_id="a-1", decisions=[dict(item, **bad)])["isError"])
        self.request.assert_not_called()

    def test_revisions_decline_malformed_or_stale_results_without_leaks_or_retries(self):
        tokens = ["a"*64, "b"*64]
        for method, field, args in (("restore", "restored", dict(tokens=tokens)),
                                    ("correct", "corrected", dict(decisions=[entry(token=t) for t in tokens]))):
            self.request.reset_mock(side_effect=True)
            indices = field + "_indices"
            proposed = status(stale=1, **{field: 1, indices: [0]})
            cases = [status(), dict(proposed, scan_id="another"), dict(proposed, busy=True),
                     dict(proposed, stale=0, **{indices: [0, 0], field: 2})]
            for key in ("scan_id", field, "stale", indices):
                cases.append({k: v for k, v in proposed.items() if k != key})
            for key in (field, "stale"):
                cases.extend(dict(proposed, **{key: v}) for v in (True, 1., "secret", -1, 2))
            cases.extend(dict(proposed, **{indices: v})
                         for v in (None, "secret", [], [-1], [2], [False], [0.], ["secret"], [{}], [0, 1]))
            for i, result in enumerate(cases, 1):
                with self.subTest(method=method, result=result):
                    self.request.return_value = result
                    reply = invoke(method, scan_id="a-1", **args)
                    self.assertTrue(reply["isError"])
                    self.assertNotIn("secret", str(reply))
                    self.assertEqual(self.request.call_count, i)
            self.request.side_effect = ValueError("无效的复核请求")
            reply = invoke(method, scan_id="a-1", **args)
            self.assertTrue(reply["isError"])
            self.assertIn("重开漫画校正窗口", reply["content"][0]["text"])
            self.assertEqual(self.request.call_count, len(cases) + 1)

    def test_unreadable_batch_is_forwarded_and_locked_books_defer(self):
        forwarded = status(pending=3, forwarded=4)
        self.request.side_effect = [dict(forwarded, items=[]), status(pending=3, items=[], busy=True)]
        result = invoke("next", scan_id="a-1")
        self.assertFalse(result["isError"])
        self.assertEqual(len(result["content"]), 1)
        self.assertEqual(json.loads(result["content"][0]["text"]), forwarded)
        result = invoke("next", scan_id="a-1")
        self.assertFalse(result["isError"])
        self.assertEqual(len(result["content"]), 1)
        self.assertEqual(json.loads(result["content"][0]["text"]), status(pending=3, retry_after_seconds=10))
        self.assertEqual(self.request.call_count, 2)

    def test_only_empty_locked_batch_in_the_same_round_can_defer(self):
        self.request.side_effect = [status(busy=True, scan_id="other", items=[]),
                                    status(busy=True, items=[entry()]), status(busy=True, items=[])]
        for _ in range(2):
            self.assertTrue(invoke("next", scan_id="a-1")["isError"])
        self.assertTrue(invoke("submit", scan_id="a-1", decisions=[entry()])["isError"])
        self.assertEqual(self.request.call_count, 3)

    def test_invalid_fields_and_types_stop_before_bridge(self):
        self.assertTrue(invoke("next")["isError"])
        self.assertTrue(invoke("submit", decisions=[entry()])["isError"])
        self.assertTrue(invoke("status", path="any")["isError"])
        self.assertTrue(invoke("next", scan_id="a-1", path="any")["isError"])
        self.assertTrue(invoke("submit", scan_id="a-1", decisions=[entry()], path="any")["isError"])
        for limit in (None, -1, 0, 7, 2.0, True, "1", ["1"]):
            self.assertTrue(invoke("next", scan_id="a-1", limit=limit)["isError"])
        for n in (-1, True, 21, "10", []):
            self.assertTrue(invoke("status", wait_seconds=n)["isError"])
        for scan in ("", "../../", "x\n", "x" * 257):
            self.assertTrue(invoke("next", scan_id=scan)["isError"])
        for batch in (None, [], [entry()] * 7, [entry(), entry()], [{}], [entry(path="z")],
                      [entry(decision="other")], [entry(token="../")], [entry(reason="")],
                      [entry(layout=None)], [entry(layout=[])], [entry(layout="unknown")],
                      [entry(join=False)], [entry(join={})], [entry(join="sideways")],
                      [entry(reason="页" * 101)], [entry(reason="abcd")], [entry(reason="页\n码")]):
            self.assertTrue(invoke("submit", scan_id="a-1", decisions=batch)["isError"])
        self.request.assert_not_called()

    def test_errors_and_stale_round_do_not_leak_or_retry(self):
        self.request.side_effect = [
            RuntimeError("sensitive"), status(scan_id="new", items=[]),
            status(pending=2, items=[]), status(items=[{"token": "abc", "jpeg": "sensitive"}]),
        ]
        for i in range(4):
            result = invoke("next", scan_id="a-1")
            self.assertTrue(result["isError"])
            self.assertNotIn("sensitive", str(result))
            self.assertEqual(self.request.call_count, i + 1)


if __name__ == "__main__":
    unittest.main()
