"""The MCP server: JSON-RPC 2.0 over stdio, as an AI coding assistant drives it.

Round trips through the Server class (initialize, tools/list, tools/call and
the error codes), progress notifications, and the same exchange through a real
child process on stdin/stdout, which is how a client runs it. Tools that would
build or download are exercised with their effects mocked; nothing here
fetches anything.
"""
import http.server
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

C_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(C_DIR))
import mcp_server  # noqa: E402
import setup_flow  # noqa: E402


class Exchange:
    """A Server writing into a buffer, with helpers to read the replies."""

    def __init__(self):
        self.out = io.StringIO()
        self.server = mcp_server.Server(out=self.out)

    def send(self, message):
        self.server.handle_line(json.dumps(message))

    def wait_threads(self):
        for thread in self.server.threads:
            thread.join(timeout=30)

    def messages(self):
        return [json.loads(line) for line in self.out.getvalue().splitlines() if line.strip()]

    def reply(self, msg_id):
        self.wait_threads()
        for message in self.messages():
            if message.get("id") == msg_id and ("result" in message or "error" in message):
                return message
        raise AssertionError(f"no reply to {msg_id}: {self.out.getvalue()}")


def request(msg_id, method, params=None):
    message = {"jsonrpc": "2.0", "id": msg_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


class Protocol(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.dict(os.environ, {"COLI_SETUP_HOME": self.tmp.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        owner = mock.patch.object(mcp_server, "_INSTALL_PROCESS", None)
        owner.start()
        self.addCleanup(owner.stop)
        self.x = Exchange()

    def test_initialize_negotiates_the_version(self):
        self.x.send(request(1, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                              "clientInfo": {"name": "t", "version": "1"}}))
        result = self.x.reply(1)["result"]
        self.assertEqual(result["protocolVersion"], "2025-03-26")
        self.assertEqual(result["serverInfo"]["name"], "colibri")
        self.assertIn("tools", result["capabilities"])
        self.assertIn("install", result["instructions"])
        self.x.send(request(2, "initialize", {"protocolVersion": "1999-01-01"}))
        self.assertEqual(self.x.reply(2)["result"]["protocolVersion"], mcp_server.SUPPORTED_PROTOCOLS[0])

    def test_notifications_get_no_reply(self):
        self.x.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.x.send({"jsonrpc": "2.0", "method": "notifications/cancelled",
                     "params": {"requestId": 3}})
        self.assertEqual(self.x.messages(), [])

    def test_ping_and_unknown_method(self):
        self.x.send(request(1, "ping"))
        self.assertEqual(self.x.reply(1)["result"], {})
        self.x.send(request(2, "sampling/whatever"))
        self.assertEqual(self.x.reply(2)["error"]["code"], mcp_server.METHOD_NOT_FOUND)

    def test_parse_error_and_invalid_request(self):
        self.x.server.handle_line("{not json")
        self.assertEqual(self.x.messages()[-1]["error"]["code"], mcp_server.PARSE_ERROR)
        self.x.send({"id": 5, "method": "ping"})                       # no jsonrpc member
        self.assertEqual(self.x.messages()[-1]["error"]["code"], mcp_server.INVALID_REQUEST)

    def test_deeply_nested_json_does_not_end_stdio_session(self):
        deep = '[' * (sys.getrecursionlimit() * 10) + '0' + ']' * (sys.getrecursionlimit() * 10)
        ping = json.dumps(request(91, 'ping'))
        process = subprocess.run(
            [sys.executable, str(C_DIR / 'mcp_server.py')],
            input=deep + '\n' + ping + '\n', text=True, capture_output=True, timeout=10)
        self.assertEqual(process.returncode, 0, process.stderr)
        replies = [json.loads(line) for line in process.stdout.splitlines()]
        # Up to Python 3.13 the decoder stops at the recursion limit (a parse error). From
        # 3.14 its guard follows the C stack, so this depth parses and the batch holds one
        # array, an invalid request. Either way the session answers the next line.
        self.assertIn(replies[0]['error']['code'], (mcp_server.PARSE_ERROR, mcp_server.INVALID_REQUEST))
        self.assertIsNone(replies[0]['id'])
        self.assertEqual(replies[1], {'jsonrpc': '2.0', 'id': 91, 'result': {}})

    def test_batch(self):
        self.x.server.handle_line(json.dumps([request(1, "ping"), request(2, "ping")]))
        self.assertEqual({m["id"] for m in self.x.messages()}, {1, 2})

    def test_empty_batch_is_an_invalid_request(self):
        self.x.server.handle_line("[]")
        self.assertEqual(self.x.messages(), [{
            "jsonrpc": "2.0", "id": None,
            "error": {"code": mcp_server.INVALID_REQUEST, "message": "invalid request"},
        }])

    def test_tools_list(self):
        self.x.send(request(1, "tools/list"))
        tools = self.x.reply(1)["result"]["tools"]
        names = [t["name"] for t in tools]
        self.assertEqual(names, ["detect_hardware", "recommend_models", "install", "start", "stop",
                                 "status", "logs", "delegate"])
        for tool in tools:
            self.assertTrue(tool["description"])
            self.assertEqual(tool["inputSchema"]["type"], "object")
            json.dumps(tool)

    def test_status_before_setup(self):
        self.x.send(request(1, "tools/call", {"name": "status", "arguments": {}}))
        result = self.x.reply(1)["result"]
        self.assertFalse(result["isError"])
        self.assertEqual(result["structuredContent"]["configured"], False)
        self.assertEqual(json.loads(result["content"][0]["text"])["configured"], False)

    def test_tool_errors_are_results_not_protocol_errors(self):
        self.x.send(request(1, "tools/call", {"name": "start", "arguments": {}}))
        result = self.x.reply(1)["result"]
        self.assertTrue(result["isError"])
        self.assertIn("install", result["content"][0]["text"])

    def test_argument_validation(self):
        cases = [("nope", {}), ("logs", {"lines": "ten"}), ("logs", {"which": "kernel"}),
                 ("logs", {"lines": 0}), ("status", {"extra": 1}), ("install", {"port": True}),
                 ("delegate", {}), ("delegate", {"task": "x", "files": "a.txt"})]
        for number, (name, args) in enumerate(cases, 1):
            with self.subTest(name=name, args=args):
                self.x.send(request(number, "tools/call", {"name": name, "arguments": args}))
                self.assertEqual(self.x.reply(number)["error"]["code"], mcp_server.INVALID_PARAMS)

    def test_recommend_models(self):
        fake_hw = {"os": {"machine": "x86_64"}, "memory": {"total": 27 * 10**9}}
        fit = {"ram": 27 * 10**9, "ram_avail": None, "ram_gbs": 40.0, "cards": [], "integrated": None,
               "disk": "nvme", "disk_gbs": 2.0}   # setup_flow.machine_fit's, without the probe
        with mock.patch.object(mcp_server.setup_hw, "detect", return_value=fake_hw), \
             mock.patch.object(mcp_server.setup_hw, "disk_free", return_value=800 * 10**9), \
             mock.patch.object(setup_flow.setup_hw, "disk_free", return_value=800 * 10**9), \
             mock.patch.object(setup_flow, "machine_fit", return_value=fit):
            self.x.send(request(1, "tools/call", {"name": "recommend_models", "arguments": {}}))
            data = self.x.reply(1)["result"]["structuredContent"]
        self.assertEqual(data["recommended"], "flint-q3")   # 27 GB, no card: Flint UD-Q3_K_XL (about 20 tok/s on the CPU)
        self.assertTrue(all(m["fits"] for m in data["models"]))
        self.assertIn("dense part", data["fits_means"])

    def test_install_starts_a_background_job(self):
        class FakeProcess:
            pid = 4242

            def poll(self):
                return None

        with mock.patch.object(mcp_server.setup_flow, "spawn_detached",
                               return_value=FakeProcess()) as spawn:
            self.x.send(request(1, "tools/call", {"name": "install", "arguments": {
                "model": "qwen3-coder-30b", "backend": "cpu", "port": 8100}}))
            result = self.x.reply(1)["result"]
        self.assertFalse(result["isError"], result)
        command = spawn.call_args[0][0]
        self.assertEqual(command[1:4], [str(C_DIR / "coli"), "setup", "--yes"])
        for piece in ("--model", "qwen3-coder-30b", "--backend", "cpu", "--port", "8100",
                      "--background", "--no-browser"):
            self.assertIn(piece, command)
        self.assertEqual(result["structuredContent"]["job"]["pid"], 4242)
        self.assertEqual(result["structuredContent"]["install"]["pid"], 4242)
        self.assertIsNone(setup_flow.read_state(), "the fake child has not published durable state")

    def test_install_refuses_unknown_models_and_a_second_job(self):
        self.x.send(request(1, "tools/call", {"name": "install", "arguments": {"model": "gpt-9"}}))
        self.assertTrue(self.x.reply(1)["result"]["isError"])
        setup_flow._write_json(setup_flow.state_path(), {"phase": "download", "pid": os.getpid()})
        self.x.send(request(2, "tools/call", {"name": "install", "arguments": {}}))
        result = self.x.reply(2)["result"]
        self.assertTrue(result["isError"])
        self.assertIn("already running", result["content"][0]["text"])

    def test_progress_notifications_increase(self):
        def handler(args, notify):
            notify(None, None, "build")
            notify(500, 1000, "half")
            notify(400, 1000, "a smaller byte count must not go backwards")
            notify(None, None, "ready")
            return {"ok": True}

        with mock.patch.dict(mcp_server.HANDLERS, {"status": handler}):
            self.x.send(request(9, "tools/call", {"name": "status", "arguments": {},
                                                  "_meta": {"progressToken": "tok"}}))
            self.x.reply(9)
        progress = [m["params"] for m in self.x.messages()
                    if m.get("method") == "notifications/progress"]
        values = [p["progress"] for p in progress]
        self.assertEqual(len(values), 4)
        self.assertEqual(values, sorted(set(values)))
        self.assertTrue(all(p["progressToken"] == "tok" for p in progress))
        self.assertEqual(progress[1]["total"], 1000)

    def test_no_token_no_notifications(self):
        def handler(args, notify):
            notify(1, 2, "x")
            return {}

        with mock.patch.dict(mcp_server.HANDLERS, {"status": handler}):
            self.x.send(request(1, "tools/call", {"name": "status", "arguments": {}}))
            self.x.reply(1)
        self.assertFalse(any(m.get("method") for m in self.x.messages()))

    def test_logs(self):
        log = setup_flow.log_path("serve")
        os.makedirs(os.path.dirname(log))
        Path(log).write_text("\n".join(f"line {i}" for i in range(50)))
        self.x.send(request(1, "tools/call", {"name": "logs", "arguments": {"lines": 3}}))
        data = self.x.reply(1)["result"]["structuredContent"]
        self.assertEqual(data["text"], "line 47\nline 48\nline 49")

    def test_build_logs_reads_the_latest_backend_log(self):
        # The setup writes one build log per backend (setup_flow.build_log_name).
        cuda, cpu = setup_flow.log_path("build-cuda"), setup_flow.log_path("build-cpu")
        os.makedirs(os.path.dirname(cuda))
        Path(cuda).write_text("nvcc fatal: unsupported gpu architecture")
        Path(cpu).write_text("make: *** [colibri] Error 1")
        os.utime(cuda, (1, 1))
        self.x.send(request(1, "tools/call", {"name": "logs", "arguments": {"which": "build"}}))
        data = self.x.reply(1)["result"]["structuredContent"]
        self.assertEqual(data["log"], cpu)
        self.assertEqual(data["text"], "make: *** [colibri] Error 1")

    def test_a_crashing_tool_does_not_take_the_server_down(self):
        with mock.patch.dict(mcp_server.HANDLERS, {"status": lambda a, n: 1 / 0}), \
             mock.patch.object(mcp_server, "_log") as logged:
            self.x.send(request(1, "tools/call", {"name": "status", "arguments": {}}))
            result = self.x.reply(1)["result"]
        self.assertTrue(result["isError"])
        self.assertIn("ZeroDivisionError", result["content"][0]["text"])
        self.assertIn("ZeroDivisionError", logged.call_args[0][0])     # the traceback goes to stderr
        self.x.send(request(2, "ping"))
        self.assertEqual(self.x.reply(2)["result"], {})


class FakeGateway(http.server.BaseHTTPRequestHandler):
    """/v1/models and a streamed /v1/chat/completions; keeps the last request body."""
    bodies = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        data = json.dumps({"object": "list", "data": [{"id": "fake-model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        self.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for event in ({"choices": [{"delta": {"content": "Line 2 "}}]},
                      {"choices": [{"delta": {"content": "has the bug."}, "finish_reason": "stop"}]},
                      {"choices": [], "usage": {"prompt_tokens": 40, "completion_tokens": 6}}):
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


class Delegate(unittest.TestCase):
    """delegate: the files read here, sent to the gateway, only the answer back."""
    setUp = Protocol.setUp

    def gateway(self):
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeGateway)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return f"http://127.0.0.1:{httpd.server_address[1]}/v1"

    def call(self, args, msg_id=1):
        self.x.send(request(msg_id, "tools/call", {"name": "delegate", "arguments": args}))
        return self.x.reply(msg_id)["result"]

    def test_reads_the_file_and_returns_the_answer(self):
        log = Path(self.tmp.name) / "run.log"
        log.write_text("ok\nboom\n", encoding="utf-8")
        FakeGateway.bodies.clear()
        with mock.patch.object(mcp_server, "_gateway_base", return_value=self.gateway()):
            result = self.call({"task": "Which line fails?", "files": [str(log)]})
        self.assertFalse(result["isError"])
        text = result["content"][0]["text"]
        self.assertTrue(text.startswith("Line 2 has the bug."))
        self.assertIn("model fake-model", text)
        self.assertIn("answer_tokens 6", text)
        body = FakeGateway.bodies[-1]
        self.assertEqual(body["model"], "fake-model")
        self.assertFalse(body["enable_thinking"])
        self.assertIn("    2| boom", body["messages"][1]["content"])     # digest numbers the lines

    def test_refuses_files_outside_the_working_and_temp_folders(self):
        outside = os.path.join(os.path.abspath(os.sep), "colibri-delegate-outside.txt")
        result = self.call({"task": "x", "files": [outside]})
        self.assertTrue(result["isError"])
        self.assertIn("reads files under", result["content"][0]["text"])

    def models_file(self, model_dir):
        (Path(self.tmp.name) / "delegate.json").write_text(json.dumps(
            {"coder": {"dir": model_dir, "start": "launch coder", "about": "code"}}), encoding="utf-8")

    def test_model_arg(self):
        for line in ['python coli web --no-browser --model "C:\\m\\a b" --ctx 1', "coli serve --model /m/x --gpu auto",
                     "coli serve --model=/m/x"]:
            with self.subTest(line=line):
                self.assertTrue(mcp_server._model_arg(line))
        self.assertEqual(mcp_server._model_arg('x --model "C:\\m\\a b" y'), os.path.normcase(os.path.realpath("C:\\m\\a b")))
        self.assertIsNone(mcp_server._model_arg("coli serve --port 8000"))

    def test_models_from_delegate_json(self):
        self.models_file(self.tmp.name)
        self.x.send(request(1, "tools/list"))
        tool = next(t for t in self.x.reply(1)["result"]["tools"] if t["name"] == "delegate")
        self.assertIn("coder (code)", tool["inputSchema"]["properties"]["model"]["description"])
        result = self.call({"task": "x", "model": "writer"}, msg_id=2)
        self.assertTrue(result["isError"])
        self.assertIn("has: coder", result["content"][0]["text"])

    def test_a_model_already_serving_is_not_started_again(self):
        self.models_file(self.tmp.name)
        want = os.path.normcase(os.path.realpath(self.tmp.name))
        with mock.patch.object(mcp_server, "_gateway_base", return_value=self.gateway()), \
             mock.patch.object(mcp_server, "_served_dir", return_value=want), \
             mock.patch.object(mcp_server.subprocess, "Popen") as popen:
            result = self.call({"task": "x", "model": "coder"})
        self.assertFalse(result["isError"])
        popen.assert_not_called()
        self.assertIn("model coder", result["content"][0]["text"])

    def test_says_so_when_no_server_answers(self):
        with mock.patch.object(mcp_server, "_gateway_base", return_value="http://127.0.0.1:9/v1"):
            result = self.call({"task": "x"})
        self.assertTrue(result["isError"])
        self.assertIn("no colibri server answers", result["content"][0]["text"])


class StdioRoundTrip(unittest.TestCase):
    """The way a client runs it: a child process, one JSON message per line."""

    def test_over_stdin_and_stdout(self):
        with tempfile.TemporaryDirectory() as home:
            env = dict(os.environ, COLI_SETUP_HOME=home)
            process = subprocess.Popen([sys.executable, str(C_DIR / "coli"), "mcp"],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, env=env)
            lines = [request(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                               "clientInfo": {"name": "test", "version": "0"}}),
                     {"jsonrpc": "2.0", "method": "notifications/initialized"},
                     request(2, "tools/list"),
                     request(3, "tools/call", {"name": "status", "arguments": {}})]
            out, err = process.communicate("\n".join(json.dumps(m) for m in lines) + "\n",
                                           timeout=60)
        replies = [json.loads(line) for line in out.splitlines()]
        self.assertEqual([r["id"] for r in replies], [1, 2, 3])     # stdout carries JSON only
        self.assertEqual(replies[0]["result"]["serverInfo"]["name"], "colibri")
        self.assertEqual(len(replies[1]["result"]["tools"]), 8)
        self.assertFalse(replies[2]["result"]["isError"])
        self.assertIn("colibri MCP server", err)                     # diagnostics on stderr


if __name__ == "__main__":
    unittest.main()
