from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import urllib.error
import urllib.request

_HARBOR_PKG_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _install_harbor_stubs_if_missing() -> None:
    try:
        import harbor  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    harbor_mod = types.ModuleType("harbor")
    agents_mod = types.ModuleType("harbor.agents")
    agents_base_mod = types.ModuleType("harbor.agents.base")
    agents_cap_mod = types.ModuleType("harbor.agents.capabilities")
    envs_mod = types.ModuleType("harbor.environments")
    envs_base_mod = types.ModuleType("harbor.environments.base")
    models_mod = types.ModuleType("harbor.models")
    models_agent_mod = types.ModuleType("harbor.models.agent")
    models_ctx_mod = types.ModuleType("harbor.models.agent.context")
    trajectory_mod = types.ModuleType("harbor.models.trajectories.trajectory")

    class Trajectory:
        @staticmethod
        def model_validate_json(data: bytes) -> types.SimpleNamespace:
            parsed = json.loads(data)
            metrics = types.SimpleNamespace(**parsed["final_metrics"])
            return types.SimpleNamespace(final_metrics=metrics)

    @dataclass
    class AgentCapabilities:
        atif: bool = False

    @dataclass
    class AgentContext:
        n_input_tokens: int | None = None
        n_output_tokens: int | None = None
        n_cache_tokens: int | None = None
        cost_usd: float | None = None
        metadata: dict[str, object] | None = None

    @dataclass
    class ExecResult:
        stdout: str | None = None
        stderr: str | None = None
        return_code: int = 0

    class BaseEnvironment:
        async def exec(
            self,
            command: str,
            cwd: str | None = None,
            env: dict[str, str] | None = None,
            timeout_sec: int | None = None,
            user: str | int | None = None,
        ) -> ExecResult:
            raise NotImplementedError

        async def upload_file(self, source_path: Path | str, target_path: str) -> None:
            raise NotImplementedError

        async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
            raise NotImplementedError

        async def download_file(self, source_path: str, target_path: Path | str) -> None:
            raise NotImplementedError

        async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
            raise NotImplementedError

    class BaseAgent:
        capabilities = AgentCapabilities()

        def __init__(
            self,
            logs_dir: Path,
            model_name: str | None = None,
            **_kwargs: object,
        ) -> None:
            self.logs_dir = Path(logs_dir)
            self.model_name = model_name

    agents_base_mod.BaseAgent = BaseAgent  # type: ignore[attr-defined]
    agents_cap_mod.AgentCapabilities = AgentCapabilities  # type: ignore[attr-defined]
    envs_base_mod.BaseEnvironment = BaseEnvironment  # type: ignore[attr-defined]
    envs_base_mod.ExecResult = ExecResult  # type: ignore[attr-defined]
    models_ctx_mod.AgentContext = AgentContext  # type: ignore[attr-defined]
    trajectory_mod.Trajectory = Trajectory  # type: ignore[attr-defined]

    sys.modules["harbor"] = harbor_mod
    sys.modules["harbor.agents"] = agents_mod
    sys.modules["harbor.agents.base"] = agents_base_mod
    sys.modules["harbor.agents.capabilities"] = agents_cap_mod
    sys.modules["harbor.environments"] = envs_mod
    sys.modules["harbor.environments.base"] = envs_base_mod
    sys.modules["harbor.models"] = models_mod
    sys.modules["harbor.models.agent"] = models_agent_mod
    sys.modules["harbor.models.agent.context"] = models_ctx_mod
    sys.modules["harbor.models.trajectories"] = types.ModuleType("harbor.models.trajectories")
    sys.modules["harbor.models.trajectories.trajectory"] = trajectory_mod


_install_harbor_stubs_if_missing()
if str(_HARBOR_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_HARBOR_PKG_DIR))

from harbor.environments.base import BaseEnvironment, ExecResult  # noqa: E402
from harbor.models.agent.context import AgentContext  # noqa: E402
from spec_tree_harbor import HarborExecBridge, SpecTreeHarborAgent  # noqa: E402


def _find_node_24() -> str:
    env_bin = os.environ.get("SINGULARITY_NODE_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    probe = subprocess.run(
        ["bash", "-lc", f"cd {str(_REPO_ROOT)!r} && source ./env.sh && command -v node"],
        check=True,
        capture_output=True,
        text=True,
    )
    resolved = probe.stdout.strip()
    if not resolved or not Path(resolved).is_file():
        raise RuntimeError(f"Could not locate Node 24 via env.sh: {resolved!r}")
    return resolved


class FakeEnvironment(BaseEnvironment):
    """In-tmpdir container root simulation supporting exec, upload_dir, download_dir."""

    def __init__(self, container_root: Path) -> None:
        self.root = container_root
        self.root.mkdir(parents=True, exist_ok=True)
        self.exec_calls: list[dict[str, object]] = []
        self.uploads: list[tuple[str, str]] = []
        self.downloads: list[tuple[str, str]] = []

    def _map_path(self, container_path: str) -> Path:
        root_resolved = self.root.resolve()
        rel = container_path.lstrip("/")
        if not rel:
            return root_resolved
        mapped = Path(os.path.normpath(str(root_resolved / rel)))
        if mapped != root_resolved and root_resolved not in mapped.parents:
            raise ValueError(f"Container path escaped fake root: {container_path}")
        return mapped

    def _rewrite_container_paths(self, text: str) -> str:
        return re.sub(
            r"(?<![A-Za-z0-9_./-])(/tmp/spec-tree-[A-Za-z0-9_-]+|/app)(?=$|[/\s\"'=:;,)}}\]`])",
            lambda m: str(self._map_path(m.group(1))),
            text,
        )

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        src = Path(source_path)
        dst = self._map_path(target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        self.uploads.append((str(src), target_path))

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        src = Path(source_dir)
        dst = self._map_path(target_dir)
        dst.mkdir(parents=True, exist_ok=True)
        for item in src.iterdir():
            out = dst / item.name
            if item.is_symlink():
                if os.path.lexists(out):
                    out.unlink()
                os.symlink(os.readlink(item), out)
            elif item.is_dir():
                shutil.copytree(item, out, dirs_exist_ok=True, symlinks=True)
            else:
                shutil.copy2(item, out, follow_symlinks=False)
        self.uploads.append((str(src), target_dir))

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        src = self._map_path(source_path)
        dst = Path(target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(src):
            if src.is_symlink():
                if os.path.lexists(dst):
                    dst.unlink()
                os.symlink(os.readlink(src), dst)
            else:
                shutil.copy2(src, dst, follow_symlinks=False)
        self.downloads.append((source_path, str(dst)))

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        src = self._map_path(source_dir)
        dst = Path(target_dir)
        dst.mkdir(parents=True, exist_ok=True)
        if src.is_dir() and not src.is_symlink():
            for item in src.iterdir():
                out = dst / item.name
                if item.is_symlink():
                    if os.path.lexists(out):
                        out.unlink()
                    os.symlink(os.readlink(item), out)
                elif item.is_dir():
                    shutil.copytree(item, out, dirs_exist_ok=True, symlinks=True)
                else:
                    shutil.copy2(item, out, follow_symlinks=False)
        self.downloads.append((source_dir, str(dst)))

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        self.exec_calls.append({"command": command, "cwd": cwd, "env": dict(env or {})})
        host_cwd = self._map_path(cwd) if cwd else self.root
        host_cwd.mkdir(parents=True, exist_ok=True)
        host_cmd = self._rewrite_container_paths(command)
        proc_env = os.environ.copy()
        if env:
            for k, v in env.items():
                proc_env[k] = self._rewrite_container_paths(v)
        proc = await asyncio.create_subprocess_exec(
            "/bin/sh",
            "-c",
            host_cmd,
            cwd=str(host_cwd),
            env=proc_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        except BaseException:
            proc.kill()
            await proc.wait()
            raise
        return ExecResult(
            stdout=out_b.decode("utf-8", errors="replace"),
            stderr=err_b.decode("utf-8", errors="replace"),
            return_code=proc.returncode or 0,
        )


def _http_post(url: str, payload: dict[str, object], token: str) -> tuple[int, dict[str, object]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestHarborAdapter(unittest.IsolatedAsyncioTestCase):
    async def test_exec_bridge_auth_mounts_cleanup_and_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = FakeEnvironment(root / "container")
            work_dir = root / "host_work"
            input_dir = root / "host_input"
            upstream_dir = root / "host_upstream"
            child_dir = root / "host_child"
            iface_dir = root / "host_interface"
            cand_dir = root / "host_candidate"
            ver_dir = root / "host_verifier"
            logs_ver_dir = root / "host_logs_verifier"
            for d in [work_dir, input_dir, upstream_dir, child_dir, iface_dir, cand_dir, ver_dir, logs_ver_dir]:
                d.mkdir(parents=True)
            (input_dir / "seed.txt").write_text("42", encoding="utf-8")
            (upstream_dir / "up.txt").write_text("u1", encoding="utf-8")
            (child_dir / "ch.txt").write_text("c1", encoding="utf-8")
            (iface_dir / "api.md").write_text("v1", encoding="utf-8")
            (cand_dir / "out.txt").write_text("ok", encoding="utf-8")
            (ver_dir / "check.txt").write_text("v", encoding="utf-8")

            loop = asyncio.get_running_loop()
            with HarborExecBridge(env, loop, bind_root_links=False) as bridge:
                status_bad, body_bad = await asyncio.to_thread(
                    _http_post,
                    f"{bridge.url}/run",
                    {"execId": "bad1", "command": ["true"], "work": str(work_dir)},
                    "wrong-token",
                )
                self.assertEqual(status_bad, 401)
                self.assertEqual(body_bad["error"], "Unauthorized")

                status_ok, res = await asyncio.to_thread(
                    _http_post,
                    f"{bridge.url}/run",
                    {
                        "execId": "run-1",
                        "command": [
                            "/bin/sh",
                            "-c",
                            "cat /input/seed.txt /upstream/a/up.txt /children/b/ch.txt /interface/api.md /candidate/out.txt /verifier/check.txt > /work/combined.txt && echo '{\"reward\":1}' > /logs/verifier/reward.json && echo ok",
                        ],
                        "work": str(work_dir),
                        "readonly": [
                            {"source": str(input_dir), "target": "/input"},
                            {"source": str(upstream_dir), "target": "/upstream/a"},
                            {"source": str(child_dir), "target": "/children/b"},
                            {"source": str(iface_dir), "target": "/interface"},
                            {"source": str(cand_dir), "target": "/candidate"},
                            {"source": str(ver_dir), "target": "/verifier"},
                        ],
                        "writable": [
                            {"source": str(logs_ver_dir), "target": "/logs/verifier"},
                        ],
                        "env": {
                            "IN_FILE": "/input/seed.txt",
                            "OUT_DIR": "/work",
                            "LV": "/logs/verifier",
                        },
                        "timeoutMs": 5000,
                        "maxOutputBytes": 65536,
                    },
                    bridge.token,
                )
                self.assertEqual(status_ok, 200)
                self.assertEqual(res["code"], 0)
                self.assertEqual(res["cleanupConfirmed"], True)
                self.assertEqual((work_dir / "combined.txt").read_text(encoding="utf-8"), "42u1c1v1okv")
                self.assertEqual((logs_ver_dir / "reward.json").read_text(encoding="utf-8").strip(), '{"reward":1}')
                self.assertFalse((env.root / "tmp" / "spec-tree-run-1").exists())

                main_call = next(c for c in env.exec_calls if "combined.txt" in str(c["command"]))
                cmd_str = str(main_call["command"])
                env_map = main_call["env"]
                assert isinstance(env_map, dict)
                self.assertIn("/tmp/spec-tree-run-1/fs/input/seed.txt", cmd_str)
                self.assertIn("/tmp/spec-tree-run-1/fs/upstream/a/up.txt", cmd_str)
                self.assertIn("/tmp/spec-tree-run-1/fs/children/b/ch.txt", cmd_str)
                self.assertIn("/tmp/spec-tree-run-1/fs/logs/verifier/reward.json", cmd_str)
                self.assertEqual(env_map["IN_FILE"], "/tmp/spec-tree-run-1/fs/input/seed.txt")
                self.assertEqual(env_map["OUT_DIR"], "/tmp/spec-tree-run-1/fs/work")
                self.assertEqual(env_map["LV"], "/tmp/spec-tree-run-1/fs/logs/verifier")

                # Test /runtime/python3 rewrite + single-file readonly mount
                single_py = root / "single_check.py"
                single_py.write_text("print('py-ok')\n", encoding="utf-8")
                py_status, py_res = await asyncio.to_thread(
                    _http_post,
                    f"{bridge.url}/run",
                    {
                        "execId": "py-1",
                        "command": ["/runtime/python3", "/extra/check.py"],
                        "work": str(work_dir),
                        "readonly": [{"source": str(single_py), "target": "/extra/check.py"}],
                        "timeoutMs": 5000,
                    },
                    bridge.token,
                )
                self.assertEqual(py_status, 200)
                self.assertEqual(py_res["code"], 0)
                self.assertEqual(py_res["stdout"].strip(), "py-ok")
                self.assertEqual(py_res["cleanupConfirmed"], True)

                # Test /cancel on an in-flight command
                run_task = asyncio.create_task(
                    asyncio.to_thread(
                        _http_post,
                        f"{bridge.url}/run",
                        {
                            "execId": "cancel-1",
                            "command": ["/bin/sh", "-c", "sleep 10"],
                            "work": str(work_dir),
                            "timeoutMs": 10000,
                        },
                        bridge.token,
                    )
                )
                for _ in range(50):
                    await asyncio.sleep(0.02)
                    if (env.root / "tmp" / "spec-tree-cancel-1").exists():
                        break
                c_status, c_body = await asyncio.to_thread(
                    _http_post,
                    f"{bridge.url}/cancel",
                    {"execId": "cancel-1"},
                    bridge.token,
                )
                self.assertEqual(c_status, 200)
                self.assertEqual(c_body["cancelled"], True)
                r_status, r_body = await run_task
                self.assertEqual(r_status, 200)
                self.assertEqual(r_body["cancelled"], True)
                self.assertEqual(r_body["cleanupConfirmed"], True)
                self.assertFalse((env.root / "tmp" / "spec-tree-cancel-1").exists())

    async def test_agent_setup_and_run_end_to_end(self) -> None:
        node24 = _find_node_24()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = FakeEnvironment(root / "container")
            (env.root / "app" / ".git").mkdir(parents=True)
            (env.root / "app" / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (env.root / "app" / "input.txt").write_text("hello", encoding="utf-8")

            src_uri = (_REPO_ROOT / "src").as_uri()
            harness_mjs = root / "mock-cli.mjs"
            harness_mjs.write_text(
                "\n".join(
                    [
                        "import { readFileSync } from 'node:fs'",
                        "import { dirname, resolve } from 'node:path'",
                        f"import {{ SpecTreeEngine }} from '{src_uri}/engine.ts'",
                        f"import {{ readVerifierFiles }} from '{src_uri}/inputs.ts'",
                        f"import {{ createExecBridgeBackend }} from '{src_uri}/sandbox-exec.ts'",
                        f"import {{ caseDefinition }} from '{src_uri}/schema.ts'",
                        f"import {{ Store }} from '{src_uri}/store.ts'",
                        "const args = process.argv.slice(2)",
                        "const casePath = resolve(args[1])",
                        "const outIdx = args.indexOf('--out')",
                        "const outDir = resolve(args[outIdx + 1])",
                        "const spec = caseDefinition.parse(JSON.parse(readFileSync(casePath, 'utf8')))",
                        "const baseDir = dirname(casePath)",
                        "const store = new Store(outDir)",
                        "const sandbox = createExecBridgeBackend({ url: process.env.SINGULARITY_SANDBOX_EXEC_URL, token: process.env.SINGULARITY_SANDBOX_EXEC_TOKEN })",
                        "const runner = async (req) => {",
                        "  const tools = new Map(req.tools.map((t) => [t.name, t]))",
                        "  let now = Date.now()",
                        "  const events = [",
                        "    { type: 'system/message', time: now++, data: { message: { role: 'system', content: [{ type: 'text', text: req.prompt }] } } },",
                        "    { type: 'user/message', time: now++, data: { content: [{ type: 'text', text: req.assignment }] } },",
                        "    { type: 'request/header', time: now++, data: { header: { config: { model: req.model.model, reasoningEffort: req.model.effort } } } },",
                        "  ]",
                        "  const call = async (name, callArgs) => {",
                        "    const callId = 'c-' + String(now++)",
                        "    events.push({ type: 'assistant/message', time: now++, data: { message: { role: 'assistant', content: [{ type: 'tool-call', id: callId, name, arguments: JSON.stringify(callArgs) }], source: { model: req.model.model } }, usage: { inputTokens: 120, outputTokens: 30, cacheReadTokens: 40, totalTokens: 150 } } })",
                        "    const out = await tools.get(name).execute(callArgs, { signal: req.signal, concludeTurn: () => {} })",
                        "    events.push({ type: 'tool/result', time: now++, data: { message: { role: 'tool', toolCallId: callId, isError: false, content: [{ type: 'text', text: JSON.stringify(out) }] } } })",
                        "    return out",
                        "  }",
                        "  if (req.role === 'planner-expand') {",
                        "    await call('commit_leaf', { rationale: 'single cohesive module' })",
                        "  } else {",
                        "    const src = await call('read_file', { path: '/input/input.txt' })",
                        "    await call('run_command', { argv: ['/bin/sh', '-c', 'mkdir -p /work/app && printf \"%s-world\" \"$(cat /input/input.txt)\" > /work/app/output.txt'] })",
                        "    if (!src.text.includes('hello')) throw new Error('unexpected input')",
                        "    await call('submit', { handoffNote: 'wrote /work/app/output.txt' })",
                        "  }",
                        "  await req.beforeDispose?.()",
                        "  return { trace: Buffer.from(events.map((e) => JSON.stringify(e)).join('\\n') + '\\n', 'utf8') }",
                        "}",
                        "try {",
                        "  const inputsRef = store.captureEntireDirectory(resolve(baseDir, spec.inputsDir), spec.config.maxArtifactBytes, 'artifact')",
                        "  const verifierFiles = readVerifierFiles(resolve(baseDir, spec.verifier.dir), store, spec.config.maxArtifactBytes)",
                        "  const engine = new SpecTreeEngine({ store, runner, config: spec.config, method: spec.method, sandbox })",
                        "  const res = await engine.run({ name: spec.name, goal: spec.goal, outputs: spec.outputs, inputsRef, rootFeedback: spec.feedback, rootVerifier: { command: spec.verifier.command, files: verifierFiles, timeoutMs: spec.verifier.timeoutMs } })",
                        "  console.log(JSON.stringify({ storeDir: outDir, runId: res.runId, verdict: res.verdict, usage: res.usage, error: res.error }))",
                        "} finally {",
                        "  store.close()",
                        "}",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            wrapper_node = root / "fake-node.sh"
            wrapper_node.write_text(
                "\n".join(
                    [
                        "#!/bin/sh",
                        "set -eu",
                        'case "${1:-}" in',
                        f'  */src/cli.ts) shift; exec {shlex.quote(node24)} {shlex.quote(str(harness_mjs))} "$@" ;;',
                        f'  *) exec {shlex.quote(node24)} "$@" ;;',
                        "esac",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            wrapper_node.chmod(0o755)

            logs_dir = root / "logs"
            agent = SpecTreeHarborAgent(
                logs_dir=logs_dir,
                model_name="step-5",
                spec_tree_dir=_REPO_ROOT,
                node_bin=str(wrapper_node),
                mode="spec-tree",
                bind_root_links=False,
                workdir="/app",
                output_subdir="app",
                use_exec_bridge=True,
            )
            self.assertEqual(agent.name(), "spec-tree")
            self.assertEqual(agent.version(), "0.1.0")
            self.assertTrue(agent.capabilities.atif)

            await agent.setup(env)
            ctx = AgentContext()
            await agent.run("Transform /app/input.txt into /app/output.txt", env, ctx)
            spec = json.loads((logs_dir / "staging" / "case.json").read_text(encoding="utf-8"))
            self.assertEqual(spec["feedback"], "public")
            self.assertEqual(spec["config"]["models"]["planner"]["outputTokens"], 16384)
            self.assertEqual(spec["config"]["models"]["worker"]["outputTokens"], 16384)

            # Initial .git was excluded from inputs
            self.assertFalse((logs_dir / "staging" / "inputs" / ".git").exists())
            self.assertEqual((logs_dir / "staging" / "inputs" / "input.txt").read_text(encoding="utf-8"), "hello")

            # Container /app received the materialized deliverable
            self.assertEqual((env.root / "app" / "output.txt").read_text(encoding="utf-8"), "hello-world")

            # Valid ATIF trajectory exported and AgentContext metrics populated
            traj = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
            self.assertEqual(traj["schema_version"], "ATIF-v1.7")
            self.assertGreater(ctx.n_input_tokens or 0, 0)
            self.assertGreater(ctx.n_output_tokens or 0, 0)
            self.assertGreater(ctx.n_cache_tokens or 0, 0)
            self.assertEqual(ctx.metadata["verdict"], "pass")
            self.assertEqual(ctx.metadata["verification_scope"], "delivery-only")
            self.assertTrue(bool(ctx.metadata["spec_tree_run_id"]))

    async def test_exec_bridge_bind_root_links_and_cleanup(self) -> None:
        class RootMappedEnv(FakeEnvironment):
            def _rewrite_container_paths(self, text: str) -> str:
                return re.sub(
                    r"(?<![A-Za-z0-9_./-])(/tmp/spec-tree-[A-Za-z0-9_-]+|/work|/input|/logs/verifier|/app)(?=$|[/\s\"'=:;,)}}\]`])",
                    lambda m: str(self._map_path(m.group(1))),
                    text,
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = RootMappedEnv(root / "container")
            # Pre-create a real /logs/verifier directory (as Harbor containers do) — must NOT be overwritten or deleted
            real_logs = env.root / "logs" / "verifier"
            real_logs.mkdir(parents=True)
            (real_logs / "keep.txt").write_text("harbor-owned", encoding="utf-8")

            work_dir = root / "host_work"
            input_dir = root / "host_input"
            logs_ver_dir = root / "host_logs_verifier"
            for d in [work_dir, input_dir, logs_ver_dir]:
                d.mkdir(parents=True)
            (input_dir / "v.txt").write_text("native-link", encoding="utf-8")

            loop = asyncio.get_running_loop()
            with HarborExecBridge(env, loop, bind_root_links=True) as bridge:
                status, res = await asyncio.to_thread(
                    _http_post,
                    f"{bridge.url}/run",
                    {
                        "execId": "link-1",
                        "command": ["/bin/sh", "-c", "cat /input/v.txt > /work/out.txt && echo 1 > /logs/verifier/reward.txt"],
                        "work": str(work_dir),
                        "readonly": [{"source": str(input_dir), "target": "/input"}],
                        "writable": [{"source": str(logs_ver_dir), "target": "/logs/verifier"}],
                        "timeoutMs": 5000,
                    },
                    bridge.token,
                )
                self.assertEqual(status, 200)
                self.assertEqual(res["code"], 0)
                self.assertTrue(res["cleanupConfirmed"])
                self.assertEqual((work_dir / "out.txt").read_text(encoding="utf-8"), "native-link")
                self.assertEqual((logs_ver_dir / "reward.txt").read_text(encoding="utf-8").strip(), "1")
                # Created root symlinks (/work, /input) were cleaned up; real Harbor /logs/verifier stayed intact
                self.assertFalse((env.root / "work").exists())
                self.assertFalse((env.root / "input").exists())
                self.assertEqual((real_logs / "keep.txt").read_text(encoding="utf-8"), "harbor-owned")

    async def test_exec_bridge_parallel_when_bind_root_links_disabled(self) -> None:
        class BarrierEnv(FakeEnvironment):
            def __init__(self, container_root: Path) -> None:
                super().__init__(container_root)
                self.active = 0
                self.max_active = 0
                self.both_active = asyncio.Event()

            async def exec(
                self,
                command: str,
                cwd: str | None = None,
                env: dict[str, str] | None = None,
                timeout_sec: int | None = None,
                user: str | int | None = None,
            ) -> ExecResult:
                if "marker-parallel" in command:
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                    if self.active >= 2:
                        self.both_active.set()
                    try:
                        await asyncio.wait_for(self.both_active.wait(), timeout=3.0)
                        return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)
                    finally:
                        self.active -= 1
                return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = BarrierEnv(root / "container")
            work1, work2 = root / "work1", root / "work2"
            work1.mkdir()
            work2.mkdir()

            loop = asyncio.get_running_loop()
            with HarborExecBridge(env, loop, bind_root_links=False) as bridge:
                (s1, r1), (s2, r2) = await asyncio.gather(
                    asyncio.to_thread(
                        _http_post,
                        f"{bridge.url}/run",
                        {
                            "execId": "par-1",
                            "command": ["/bin/sh", "-c", "printf 'one' > /work/out.txt # marker-parallel"],
                            "work": str(work1),
                            "timeoutMs": 5000,
                        },
                        bridge.token,
                    ),
                    asyncio.to_thread(
                        _http_post,
                        f"{bridge.url}/run",
                        {
                            "execId": "par-2",
                            "command": ["/bin/sh", "-c", "printf 'two' > /work/out.txt # marker-parallel"],
                            "work": str(work2),
                            "timeoutMs": 5000,
                        },
                        bridge.token,
                    ),
                )
                self.assertEqual((s1, s2), (200, 200))
                self.assertEqual((r1["code"], r2["code"]), (0, 0))
                self.assertTrue(r1["cleanupConfirmed"] and r2["cleanupConfirmed"])
                self.assertEqual(env.max_active, 2)
                self.assertEqual((work1 / "out.txt").read_text(encoding="utf-8"), "one")
                self.assertEqual((work2 / "out.txt").read_text(encoding="utf-8"), "two")
                self.assertFalse((env.root / "tmp" / "spec-tree-par-1").exists())
                self.assertFalse((env.root / "tmp" / "spec-tree-par-2").exists())
                self.assertEqual(bridge._inflight, {})

    async def test_exec_bridge_serializes_when_bind_root_links_enabled(self) -> None:
        class SerialTrackingEnv(FakeEnvironment):
            def __init__(self, container_root: Path) -> None:
                super().__init__(container_root)
                self.active_execs: set[str] = set()
                self.max_concurrent_execs = 0
                self.first_running = asyncio.Event()

            def _rewrite_container_paths(self, text: str) -> str:
                return re.sub(
                    r"(?<![A-Za-z0-9_./-])(/tmp/spec-tree-[A-Za-z0-9_-]+|/work|/input|/app)(?=$|[/\s\"'=:;,)}}\]`])",
                    lambda m: str(self._map_path(m.group(1))),
                    text,
                )

            async def exec(
                self,
                command: str,
                cwd: str | None = None,
                env: dict[str, str] | None = None,
                timeout_sec: int | None = None,
                user: str | int | None = None,
            ) -> ExecResult:
                mk_match = re.search(r"mkdir -p .*/tmp/spec-tree-([A-Za-z0-9_-]+)", command)
                if mk_match:
                    self.active_execs.add(mk_match.group(1))
                    self.max_concurrent_execs = max(self.max_concurrent_execs, len(self.active_execs))
                if "serial-first" in command:
                    self.first_running.set()
                    await asyncio.sleep(0.15)
                res = await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)
                rm_match = re.search(r"rm -rf -- .*/tmp/spec-tree-([A-Za-z0-9_-]+)", command)
                if rm_match:
                    self.active_execs.discard(rm_match.group(1))
                return res

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = SerialTrackingEnv(root / "container")
            work1, work2, in1, in2 = root / "w1", root / "w2", root / "i1", root / "i2"
            for d in (work1, work2, in1, in2):
                d.mkdir()
            (in1 / "v.txt").write_text("first-val", encoding="utf-8")
            (in2 / "v.txt").write_text("second-val", encoding="utf-8")

            loop = asyncio.get_running_loop()
            with HarborExecBridge(env, loop, bind_root_links=True) as bridge:
                t1 = asyncio.create_task(
                    asyncio.to_thread(
                        _http_post,
                        f"{bridge.url}/run",
                        {
                            "execId": "serial-1",
                            "command": ["/bin/sh", "-c", "cat /input/v.txt > /work/out.txt # serial-first"],
                            "work": str(work1),
                            "readonly": [{"source": str(in1), "target": "/input"}],
                            "timeoutMs": 5000,
                        },
                        bridge.token,
                    )
                )
                await asyncio.wait_for(env.first_running.wait(), timeout=3.0)
                t2 = asyncio.create_task(
                    asyncio.to_thread(
                        _http_post,
                        f"{bridge.url}/run",
                        {
                            "execId": "serial-2",
                            "command": ["/bin/sh", "-c", "cat /input/v.txt > /work/out.txt # serial-second"],
                            "work": str(work2),
                            "readonly": [{"source": str(in2), "target": "/input"}],
                            "timeoutMs": 5000,
                        },
                        bridge.token,
                    )
                )
                (s1, r1), (s2, r2) = await asyncio.gather(t1, t2)
                self.assertEqual((s1, s2), (200, 200))
                self.assertEqual((r1["code"], r2["code"]), (0, 0))
                self.assertTrue(r1["cleanupConfirmed"] and r2["cleanupConfirmed"])
                self.assertEqual(env.max_concurrent_execs, 1)
                self.assertEqual((work1 / "out.txt").read_text(encoding="utf-8"), "first-val")
                self.assertEqual((work2 / "out.txt").read_text(encoding="utf-8"), "second-val")
                self.assertFalse((env.root / "work").exists())
                self.assertFalse((env.root / "input").exists())
                self.assertEqual(bridge._inflight, {})

    async def test_exec_bridge_cancel_while_waiting_on_container_lock(self) -> None:
        class GateEnv(FakeEnvironment):
            def __init__(self, container_root: Path) -> None:
                super().__init__(container_root)
                self.holder_running = asyncio.Event()
                self.release_holder = asyncio.Event()

            def _rewrite_container_paths(self, text: str) -> str:
                return re.sub(
                    r"(?<![A-Za-z0-9_./-])(/tmp/spec-tree-[A-Za-z0-9_-]+|/work|/app)(?=$|[/\s\"'=:;,)}}\]`])",
                    lambda m: str(self._map_path(m.group(1))),
                    text,
                )

            async def exec(
                self,
                command: str,
                cwd: str | None = None,
                env: dict[str, str] | None = None,
                timeout_sec: int | None = None,
                user: str | int | None = None,
            ) -> ExecResult:
                if "hold-lock" in command:
                    self.holder_running.set()
                    await self.release_holder.wait()
                return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = GateEnv(root / "container")
            work1, work2 = root / "w1", root / "w2"
            work1.mkdir()
            work2.mkdir()

            loop = asyncio.get_running_loop()
            with HarborExecBridge(env, loop, bind_root_links=True) as bridge:
                holder_task = asyncio.create_task(
                    asyncio.to_thread(
                        _http_post,
                        f"{bridge.url}/run",
                        {
                            "execId": "holder",
                            "command": ["/bin/sh", "-c", "printf 'held' > /work/out.txt # hold-lock"],
                            "work": str(work1),
                            "timeoutMs": 5000,
                        },
                        bridge.token,
                    )
                )
                await asyncio.wait_for(env.holder_running.wait(), timeout=3.0)

                waiter_task = asyncio.create_task(
                    asyncio.to_thread(
                        _http_post,
                        f"{bridge.url}/run",
                        {
                            "execId": "waiter",
                            "command": ["/bin/sh", "-c", "printf 'never' > /work/out.txt"],
                            "work": str(work2),
                            "timeoutMs": 5000,
                        },
                        bridge.token,
                    )
                )
                for _ in range(100):
                    with bridge._lock:
                        state = bridge._inflight.get("waiter")
                        ready = state is not None and state.work_task is not None
                    if ready:
                        break
                    await asyncio.sleep(0.01)
                self.assertTrue(ready)

                c_status, c_body = await asyncio.to_thread(
                    _http_post,
                    f"{bridge.url}/cancel",
                    {"execId": "waiter"},
                    bridge.token,
                )
                self.assertEqual(c_status, 200)
                self.assertEqual(c_body, {"cancelled": True})

                # Waiter must unblock immediately with HTTP 200 (not HTTP 500) while holder still holds the lock.
                w_status, w_body = await asyncio.wait_for(waiter_task, timeout=3.0)
                self.assertEqual(w_status, 200)
                self.assertIsNone(w_body["code"])
                self.assertEqual(w_body["signal"], "SIGKILL")
                self.assertEqual(w_body["stdout"], "")
                self.assertEqual(w_body["stderr"], "")
                self.assertFalse(w_body["timedOut"])
                self.assertTrue(w_body["cancelled"])
                self.assertFalse(w_body["truncated"])
                self.assertTrue(w_body["cleanupConfirmed"])
                self.assertGreaterEqual(float(w_body["elapsedMs"]), 0.0)
                self.assertFalse((env.root / "tmp" / "spec-tree-waiter").exists())

                env.release_holder.set()
                h_status, h_body = await asyncio.wait_for(holder_task, timeout=3.0)
                self.assertEqual(h_status, 200)
                self.assertEqual(h_body["code"], 0)
                self.assertFalse(h_body["cancelled"])
                self.assertTrue(h_body["cleanupConfirmed"])
                self.assertEqual((work1 / "out.txt").read_text(encoding="utf-8"), "held")
                self.assertEqual(bridge._inflight, {})

    async def test_exec_bridge_cancel_during_upload_cleans_up(self) -> None:
        class UploadGateEnv(FakeEnvironment):
            def __init__(self, container_root: Path) -> None:
                super().__init__(container_root)
                self.in_upload = asyncio.Event()

            async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
                self.in_upload.set()
                await asyncio.get_running_loop().create_future()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = UploadGateEnv(root / "container")
            work_dir = root / "work"
            work_dir.mkdir()

            loop = asyncio.get_running_loop()
            with HarborExecBridge(env, loop, bind_root_links=False) as bridge:
                run_task = asyncio.create_task(
                    asyncio.to_thread(
                        _http_post,
                        f"{bridge.url}/run",
                        {
                            "execId": "upload-cancel",
                            "command": ["/bin/sh", "-c", "echo should-not-run"],
                            "work": str(work_dir),
                            "timeoutMs": 5000,
                        },
                        bridge.token,
                    )
                )
                await asyncio.wait_for(env.in_upload.wait(), timeout=3.0)
                self.assertTrue((env.root / "tmp" / "spec-tree-upload-cancel").exists())

                c_status, c_body = await asyncio.to_thread(
                    _http_post,
                    f"{bridge.url}/cancel",
                    {"execId": "upload-cancel"},
                    bridge.token,
                )
                self.assertEqual(c_status, 200)
                self.assertEqual(c_body, {"cancelled": True})

                r_status, r_body = await asyncio.wait_for(run_task, timeout=3.0)
                self.assertEqual(r_status, 200)
                self.assertIsNone(r_body["code"])
                self.assertEqual(r_body["signal"], "SIGKILL")
                self.assertTrue(r_body["cancelled"])
                self.assertTrue(r_body["cleanupConfirmed"])
                self.assertFalse((env.root / "tmp" / "spec-tree-upload-cancel").exists())
                self.assertEqual(bridge._inflight, {})

    async def test_exec_bridge_blocks_symlink_escape_dangling_and_host_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = FakeEnvironment(root / "container")
            host_secret = root / "host_secret.env"
            host_secret.write_text("TOP_SECRET_API_KEY=do-not-leak\n", encoding="utf-8")
            host_protected_dir = root / "protected_dir"
            host_protected_dir.mkdir()
            (host_protected_dir / "precious.txt").write_text("untouched", encoding="utf-8")

            work_dir = root / "host_work"
            work_dir.mkdir()
            # Pre-existing entries in host dst:
            # 1) regular file later replaced by container symlink -> must be removed, not replaced by secret
            (work_dir / "leak.txt").write_text("stale-old", encoding="utf-8")
            # 2) pre-existing symlink to host file, symlink to host dir, and dangling symlink in dst
            (work_dir / "overwrite_file.txt").symlink_to(host_secret)
            (work_dir / "overwrite_dir").symlink_to(host_protected_dir)
            (work_dir / "stale_dangling").symlink_to(root / "does_not_exist")

            # Single-file writable mounts: one updated legitimately, one turned into symlink to host secret
            writable_ok = root / "writable_ok.txt"
            writable_ok.write_text("before", encoding="utf-8")
            writable_attack = root / "writable_attack.txt"
            writable_attack.write_text("safe-original", encoding="utf-8")

            cmd = " && ".join(
                [
                    f"rm -f /work/leak.txt && ln -s {shlex.quote(str(host_secret))} /work/leak.txt",
                    "ln -s /nonexistent/dangling/target /work/dangling",
                    f"ln -s {shlex.quote(str(host_protected_dir))} /work/dir_escape",
                    "rm -f /work/overwrite_file.txt && printf 'safe-new' > /work/overwrite_file.txt",
                    "rm -f /work/overwrite_dir && mkdir -p /work/overwrite_dir && printf 'inside' > /work/overwrite_dir/a.txt",
                    "rm -f /work/stale_dangling",
                    "printf 'after-ok' > /extra/ok.txt",
                    f"rm -f /extra/attack.txt && ln -s {shlex.quote(str(host_secret))} /extra/attack.txt",
                ]
            )

            loop = asyncio.get_running_loop()
            with HarborExecBridge(env, loop, bind_root_links=False) as bridge:
                status, res = await asyncio.to_thread(
                    _http_post,
                    f"{bridge.url}/run",
                    {
                        "execId": "sec-symlink-1",
                        "command": ["/bin/sh", "-c", cmd],
                        "work": str(work_dir),
                        "writable": [
                            {"source": str(writable_ok), "target": "/extra/ok.txt"},
                            {"source": str(writable_attack), "target": "/extra/attack.txt"},
                        ],
                        "timeoutMs": 5000,
                    },
                    bridge.token,
                )

            self.assertEqual(status, 200)
            self.assertEqual(res["code"], 0)
            self.assertTrue(res["cleanupConfirmed"])
            # Container symlinks were skipped (never dereferenced; stale host file removed)
            self.assertFalse(os.path.lexists(work_dir / "leak.txt"))
            self.assertFalse(os.path.lexists(work_dir / "dangling"))
            self.assertFalse(os.path.lexists(work_dir / "dir_escape"))
            self.assertFalse(os.path.lexists(work_dir / "stale_dangling"))
            # Host pre-existing symlinks in dst were unlinked cleanly without touching their targets
            self.assertFalse((work_dir / "overwrite_file.txt").is_symlink())
            self.assertEqual((work_dir / "overwrite_file.txt").read_text(encoding="utf-8"), "safe-new")
            self.assertEqual(host_secret.read_text(encoding="utf-8"), "TOP_SECRET_API_KEY=do-not-leak\n")
            self.assertFalse((work_dir / "overwrite_dir").is_symlink())
            self.assertEqual((work_dir / "overwrite_dir" / "a.txt").read_text(encoding="utf-8"), "inside")
            self.assertEqual((host_protected_dir / "precious.txt").read_text(encoding="utf-8"), "untouched")
            # Single-file writable mounts: legitimate update synced, symlink escape blocked
            self.assertEqual(writable_ok.read_text(encoding="utf-8"), "after-ok")
            self.assertEqual(writable_attack.read_text(encoding="utf-8"), "safe-original")

    async def test_exec_bridge_bind_root_links_hardening_and_unconditional_cleanup(self) -> None:
        class HardenedRootEnv(FakeEnvironment):
            def __init__(self, container_root: Path, *, inject_banner: bool = False) -> None:
                super().__init__(container_root)
                self.inject_banner = inject_banner

            def _rewrite_container_paths(self, text: str) -> str:
                return re.sub(
                    r"(?<![A-Za-z0-9_./-])(/tmp/spec-tree-[A-Za-z0-9_-]+|/work|/input|/extra|/stale|/app)(?=$|[/\s\"'=:;,)}}\]`])",
                    lambda m: str(self._map_path(m.group(1))),
                    text,
                )

            async def exec(
                self,
                command: str,
                cwd: str | None = None,
                env: dict[str, str] | None = None,
                timeout_sec: int | None = None,
                user: str | int | None = None,
            ) -> ExecResult:
                res = await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)
                if user == "root" and "ln -sfn" in command and res.stdout is not None:
                    prefix = str(self.root.resolve())
                    unmapped = "\n".join(
                        line[len(prefix):] if line.startswith(prefix) else line
                        for line in res.stdout.splitlines()
                    )
                    if self.inject_banner:
                        unmapped = f"Welcome to Ubuntu 24.04\n/etc/passwd\n/\n/work\n{unmapped}\n/work\n"
                    res = ExecResult(stdout=unmapped + "\n", stderr=res.stderr, return_code=res.return_code)
                return res

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = HardenedRootEnv(root / "container", inject_banner=True)
            # Pre-existing container symlinks NOT owned by spec-tree must be preserved
            opt_real = env.root / "opt" / "harbor-data"
            opt_real.mkdir(parents=True)
            (opt_real / "keep.txt").write_text("container-owned", encoding="utf-8")
            (env.root / "input").symlink_to(str(opt_real))
            (env.root / "extra").symlink_to("/opt/nonexistent-container-link")
            # Stale bridge-owned symlink SHOULD be safely updated and cleaned up
            (env.root / "stale").symlink_to("/tmp/spec-tree-old-crash/fs/stale")

            work_dir, input_dir, extra_dir, stale_dir = root / "w", root / "i", root / "e", root / "s"
            for d in (work_dir, input_dir, extra_dir, stale_dir):
                d.mkdir()
            (input_dir / "v.txt").write_text("from-input", encoding="utf-8")
            (extra_dir / "x.txt").write_text("from-extra", encoding="utf-8")
            (stale_dir / "s.txt").write_text("from-stale", encoding="utf-8")

            loop = asyncio.get_running_loop()
            with HarborExecBridge(env, loop, bind_root_links=True) as bridge:
                status, res = await asyncio.to_thread(
                    _http_post,
                    f"{bridge.url}/run",
                    {
                        "execId": "hardened-links-1",
                        "command": ["/bin/sh", "-c", "cat /input/v.txt /extra/x.txt /stale/s.txt > /work/out.txt"],
                        "work": str(work_dir),
                        "readonly": [
                            {"source": str(input_dir), "target": "/input"},
                            {"source": str(extra_dir), "target": "/extra"},
                            {"source": str(stale_dir), "target": "/stale"},
                        ],
                        "timeoutMs": 5000,
                    },
                    bridge.token,
                )
                self.assertEqual(status, 200)
                self.assertEqual(res["code"], 0)
                self.assertTrue(res["cleanupConfirmed"])
                self.assertEqual((work_dir / "out.txt").read_text(encoding="utf-8"), "from-inputfrom-extrafrom-stale")
                # Pre-existing container symlinks preserved untouched
                self.assertTrue((env.root / "input").is_symlink())
                self.assertEqual(os.readlink(env.root / "input"), str(opt_real))
                self.assertTrue((env.root / "extra").is_symlink())
                self.assertEqual(os.readlink(env.root / "extra"), "/opt/nonexistent-container-link")
                # Bridge-created links cleaned up
                self.assertFalse(os.path.lexists(env.root / "work"))
                self.assertFalse(os.path.lexists(env.root / "stale"))
                # Cleanup rm -f command strictly received deduplicated valid targets, never MOTD/untrusted lines
                cleanup_call = next(c for c in env.exec_calls if "rm -rf -- /tmp/spec-tree-hardened-links-1" in str(c["command"]))
                cleanup_cmd = str(cleanup_call["command"])
                self.assertIn("rm -f -- /work /stale || rc=$?", cleanup_cmd)
                self.assertNotIn("Welcome", cleanup_cmd)
                self.assertNotIn("/etc/passwd", cleanup_cmd)
                self.assertNotIn(" / ", cleanup_cmd)
                self.assertNotIn("/input", cleanup_cmd)
                self.assertNotIn("/extra", cleanup_cmd)

                # Now prove rm -rf -- /tmp/spec-tree-<id> STILL executes when rm -f fails on a bound link
                env.inject_banner = False
                status2, res2 = await asyncio.to_thread(
                    _http_post,
                    f"{bridge.url}/run",
                    {
                        "execId": "rm-fail-1",
                        "command": ["/bin/sh", "-c", "rm -f /stale && mkdir /stale && echo ok > /work/out2.txt"],
                        "work": str(work_dir),
                        "readonly": [{"source": str(stale_dir), "target": "/stale"}],
                        "timeoutMs": 5000,
                    },
                    bridge.token,
                )
                self.assertEqual(status2, 200)
                self.assertEqual(res2["code"], 0)
                self.assertFalse(res2["cleanupConfirmed"])
                self.assertEqual((work_dir / "out2.txt").read_text(encoding="utf-8").strip(), "ok")
                self.assertFalse(os.path.lexists(env.root / "work"))
                self.assertFalse(os.path.lexists(env.root / "tmp" / "spec-tree-rm-fail-1"))

    async def test_agent_strips_input_symlinks_and_uploads_nested_output_subdir(self) -> None:
        node24 = _find_node_24()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = FakeEnvironment(root / "container")
            app_dir = env.root / "app"
            (app_dir / ".venv" / "bin").mkdir(parents=True)
            (app_dir / "real_sub").mkdir(parents=True)
            (app_dir / "input.txt").write_text("clean", encoding="utf-8")
            # Symlinks inside container /app that would crash Store.captureEntireDirectory if not stripped
            (app_dir / "link.txt").symlink_to(str(app_dir / "input.txt"))
            (app_dir / "broken.txt").symlink_to("/nonexistent/file")
            (app_dir / "dir_link").symlink_to(str(app_dir / "real_sub"))
            (app_dir / ".venv" / "bin" / "python").symlink_to("/usr/bin/python3")

            src_uri = (_REPO_ROOT / "src").as_uri()
            harness_mjs = root / "mock-cli-nested.mjs"
            harness_mjs.write_text(
                "\n".join(
                    [
                        "import { readFileSync } from 'node:fs'",
                        "import { dirname, resolve } from 'node:path'",
                        f"import {{ SpecTreeEngine }} from '{src_uri}/engine.ts'",
                        f"import {{ readVerifierFiles }} from '{src_uri}/inputs.ts'",
                        f"import {{ createExecBridgeBackend }} from '{src_uri}/sandbox-exec.ts'",
                        f"import {{ caseDefinition }} from '{src_uri}/schema.ts'",
                        f"import {{ Store }} from '{src_uri}/store.ts'",
                        "const args = process.argv.slice(2)",
                        "const casePath = resolve(args[1])",
                        "const outDir = resolve(args[args.indexOf('--out') + 1])",
                        "const spec = caseDefinition.parse(JSON.parse(readFileSync(casePath, 'utf8')))",
                        "const baseDir = dirname(casePath)",
                        "const store = new Store(outDir)",
                        "const sandbox = createExecBridgeBackend({ url: process.env.SINGULARITY_SANDBOX_EXEC_URL, token: process.env.SINGULARITY_SANDBOX_EXEC_TOKEN })",
                        "const runner = async (req) => {",
                        "  const tools = new Map(req.tools.map((t) => [t.name, t]))",
                        "  let now = Date.now()",
                        "  const events = [",
                        "    { type: 'system/message', time: now++, data: { message: { role: 'system', content: [{ type: 'text', text: req.prompt }] } } },",
                        "    { type: 'user/message', time: now++, data: { content: [{ type: 'text', text: req.assignment }] } },",
                        "    { type: 'request/header', time: now++, data: { header: { config: { model: req.model.model, reasoningEffort: req.model.effort } } } },",
                        "  ]",
                        "  const call = async (name, callArgs) => {",
                        "    const callId = 'c-' + String(now++)",
                        "    events.push({ type: 'assistant/message', time: now++, data: { message: { role: 'assistant', content: [{ type: 'tool-call', id: callId, name, arguments: JSON.stringify(callArgs) }], source: { model: req.model.model } }, usage: { inputTokens: 10, outputTokens: 5, cacheReadTokens: 0, totalTokens: 15 } } })",
                        "    const out = await tools.get(name).execute(callArgs, { signal: req.signal, concludeTurn: () => {} })",
                        "    events.push({ type: 'tool/result', time: now++, data: { message: { role: 'tool', toolCallId: callId, isError: false, content: [{ type: 'text', text: JSON.stringify(out) }] } } })",
                        "    return out",
                        "  }",
                        "  if (req.role === 'planner-expand') {",
                        "    await call('commit_leaf', { rationale: 'single leaf' })",
                        "  } else {",
                        "    await call('run_command', { argv: ['/bin/sh', '-c', 'mkdir -p /work/sub/dir && printf \"%s-nested\" \"$(cat /input/input.txt)\" > /work/sub/dir/result.txt'] })",
                        "    await call('submit', { handoffNote: 'wrote /work/sub/dir/result.txt' })",
                        "  }",
                        "  await req.beforeDispose?.()",
                        "  return { trace: Buffer.from(events.map((e) => JSON.stringify(e)).join('\\n') + '\\n', 'utf8') }",
                        "}",
                        "try {",
                        "  const inputsRef = store.captureEntireDirectory(resolve(baseDir, spec.inputsDir), spec.config.maxArtifactBytes, 'artifact')",
                        "  const verifierFiles = readVerifierFiles(resolve(baseDir, spec.verifier.dir), store, spec.config.maxArtifactBytes)",
                        "  const engine = new SpecTreeEngine({ store, runner, config: spec.config, method: spec.method, sandbox })",
                        "  const res = await engine.run({ name: spec.name, goal: spec.goal, outputs: spec.outputs, inputsRef, rootFeedback: spec.feedback, rootVerifier: { command: spec.verifier.command, files: verifierFiles, timeoutMs: spec.verifier.timeoutMs } })",
                        "  console.log(JSON.stringify({ storeDir: outDir, runId: res.runId, verdict: res.verdict, usage: res.usage, error: res.error }))",
                        "} finally {",
                        "  store.close()",
                        "}",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            wrapper_node = root / "fake-node-nested.sh"
            wrapper_node.write_text(
                "\n".join(
                    [
                        "#!/bin/sh",
                        "set -eu",
                        'case "${1:-}" in',
                        f'  */src/cli.ts) shift; exec {shlex.quote(node24)} {shlex.quote(str(harness_mjs))} "$@" ;;',
                        f'  *) exec {shlex.quote(node24)} "$@" ;;',
                        "esac",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            wrapper_node.chmod(0o755)

            logs_dir = root / "logs"
            agent = SpecTreeHarborAgent(
                logs_dir=logs_dir,
                model_name="step-5",
                spec_tree_dir=_REPO_ROOT,
                node_bin=str(wrapper_node),
                mode="spec-tree",
                bind_root_links=False,
                workdir="/app",
                output_subdir="sub/dir",
                use_exec_bridge=True,
            )
            await agent.setup(env)
            ctx = AgentContext()
            await agent.run("Produce nested output under sub/dir", env, ctx)

            self.assertEqual(ctx.metadata["verdict"], "pass")
            # Symlinks stripped from staging/inputs before captureEntireDirectory
            staged_inputs = logs_dir / "staging" / "inputs"
            self.assertEqual((staged_inputs / "input.txt").read_text(encoding="utf-8"), "clean")
            self.assertFalse(os.path.lexists(staged_inputs / "link.txt"))
            self.assertFalse(os.path.lexists(staged_inputs / "broken.txt"))
            self.assertFalse(os.path.lexists(staged_inputs / "dir_link"))
            self.assertFalse(os.path.lexists(staged_inputs / ".venv" / "bin" / "python"))
            # Nested output_subdir uploaded to /app/sub/dir rather than flattening into /app
            self.assertEqual((env.root / "app" / "sub" / "dir" / "result.txt").read_text(encoding="utf-8"), "clean-nested")
            self.assertFalse(os.path.lexists(env.root / "app" / "result.txt"))


if __name__ == "__main__":
    unittest.main()
