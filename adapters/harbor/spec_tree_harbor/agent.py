from __future__ import annotations

import asyncio
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shlex
import shutil
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories.trajectory import Trajectory

from .exec_bridge import HarborExecBridge

_MATERIALIZE_JS = """
import { Store } from './src/store.ts';
const s = Store.openReadOnly(process.argv[1]);
try {
  const run = s.getRun(process.argv[2]);
  const root = run.rootNodeId ? s.getNode(run.rootNodeId) : null;
  if (root?.deliveryRef) {
    s.materialize(root.deliveryRef, process.argv[3]);
    process.stdout.write(JSON.stringify({ materialized: true, deliveryRef: root.deliveryRef }) + '\\n');
  } else {
    process.stdout.write(JSON.stringify({ materialized: false }) + '\\n');
  }
} finally {
  s.close();
}
""".strip()


def _validate_rel_subdir(raw: str) -> str:
    if "\x00" in raw:
        raise ValueError(f"Invalid output_subdir: {raw!r}")
    clean = raw.replace("\\", "/").strip("/")
    if not clean or clean in (".", "..") or any(part in ("", ".", "..") for part in clean.split("/")):
        raise ValueError(f"Invalid output_subdir: {raw!r}")
    return clean


def _resolve_spec_tree_dir(spec_tree_dir: str | Path | None) -> Path:
    if spec_tree_dir is not None:
        return Path(spec_tree_dir).resolve()
    env_dir = os.environ.get("SINGULARITY_SPEC_TREE_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    parents = Path(__file__).resolve().parents
    if len(parents) > 3:
        return parents[3]
    raise ValueError("Unable to infer spec_tree_dir; pass spec_tree_dir or set SINGULARITY_SPEC_TREE_DIR")


def _split_model_spec(raw: str | None) -> tuple[str | None, str | None]:
    if not raw:
        return None, None
    if "/" in raw:
        prov, mod = raw.split("/", 1)
        return (prov or None), (mod or None)
    return None, raw


def _strip_symlinks(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        kept_dirs: list[str] = []
        for name in dirnames:
            entry = base / name
            if entry.is_symlink():
                entry.unlink()
            else:
                kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in filenames:
            entry = base / name
            if entry.is_symlink():
                entry.unlink()


class SpecTreeHarborAgent(BaseAgent):
    """Thin Harbor BaseAgent wrapper driving Singularity Spec-Tree + ATIF export."""

    capabilities = AgentCapabilities(atif=True)

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        spec_tree_dir: str | Path | None = None,
        node_bin: str | None = None,
        mode: str = "spec-tree",
        workdir: str = "/app",
        output_subdir: str = "app",
        max_depth: int = 2,
        concurrency: int = 2,
        use_exec_bridge: bool = True,
        bind_root_links: bool = True,
        provider: str | None = None,
        effort: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        if mode not in ("spec-tree", "leaf-only"):
            raise ValueError(f"Invalid mode {mode!r}: expected 'spec-tree' or 'leaf-only'")
        if not workdir or not workdir.startswith("/") or "\x00" in workdir:
            raise ValueError(f"Invalid workdir {workdir!r}: expected an absolute POSIX path")
        if max_depth < 0:
            raise ValueError(f"max_depth must be >= 0, got {max_depth}")
        if concurrency < 1:
            raise ValueError(f"concurrency must be >= 1, got {concurrency}")
        self.spec_tree_dir = _resolve_spec_tree_dir(spec_tree_dir)
        self.node_bin = node_bin or os.environ.get("SINGULARITY_NODE_BIN") or "node"
        self.mode = mode
        self.workdir = workdir
        self.output_subdir = _validate_rel_subdir(output_subdir)
        self.max_depth = max_depth
        self.concurrency = concurrency
        self.use_exec_bridge = use_exec_bridge
        self.bind_root_links = bind_root_links
        split_provider, split_model = _split_model_spec(model_name)
        parsed_provider = getattr(self, "_parsed_model_provider", None) or split_provider
        self._resolved_model_name = getattr(self, "_parsed_model_name", None) or split_model
        self.provider = provider or parsed_provider or os.environ.get("SINGULARITY_PROVIDER") or "singularity-local"
        self.effort = effort

    @staticmethod
    def name() -> str:
        return "spec-tree"

    def version(self) -> str | None:
        return "0.1.0"

    def _resolve_node(self) -> str:
        node_path = Path(self.node_bin)
        if node_path.is_file():
            return str(node_path)
        found = shutil.which(self.node_bin)
        if not found:
            raise FileNotFoundError(f"Node executable not found: {self.node_bin}")
        return found

    async def setup(self, environment: BaseEnvironment) -> None:
        for rel in (("src", "cli.ts"), ("src", "store.ts"), ("scripts", "export-atif.mjs")):
            required = self.spec_tree_dir.joinpath(*rel)
            if not required.is_file():
                raise FileNotFoundError(f"Required Spec-Tree file not found: {required}")
        self._resolve_node()

    async def _run_host(
        self,
        args: list[str],
        env: dict[str, str] | None = None,
    ) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=str(self.spec_tree_dir),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out_b, err_b = await proc.communicate()
        except BaseException:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            raise
        return (
            0 if proc.returncode is None else proc.returncode,
            out_b.decode("utf-8", errors="replace"),
            err_b.decode("utf-8", errors="replace"),
        )

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        node_exe = self._resolve_node()
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        staging = self.logs_dir / "staging"
        inputs_dir = staging / "inputs"
        verifier_dir = staging / "verifier"
        delivery_dir = staging / "delivery"
        store_dir = self.logs_dir / "spec-tree-store"
        trajectory_path = self.logs_dir / "trajectory.json"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        verifier_dir.mkdir(parents=True, exist_ok=True)

        check_dir = await environment.exec(command=f"test -d {shlex.quote(self.workdir)}")
        if check_dir.return_code == 0:
            await environment.download_dir(source_dir=self.workdir, target_dir=inputs_dir)
            git_dir = inputs_dir / ".git"
            if git_dir.is_symlink() or not git_dir.is_dir():
                if os.path.lexists(git_dir):
                    git_dir.unlink()
            else:
                shutil.rmtree(git_dir)
            _strip_symlinks(inputs_dir)

        verify_sh = verifier_dir / "verify.sh"
        verify_sh.write_text(
            "\n".join(
                [
                    "#!/bin/sh",
                    "set -eu",
                    'CANDIDATE_ROOT="${CANDIDATE_DIR:-/candidate}"',
                    f'target="$CANDIDATE_ROOT"/{shlex.quote(self.output_subdir)}',
                    'if [ -d "$target" ]; then',
                    '  if [ -z "$(ls -A "$target" 2>/dev/null || true)" ]; then',
                    '    echo "Delivery directory is empty: $target" >&2',
                    "    exit 10",
                    "  fi",
                    "  exit 0",
                    "fi",
                    'if [ -s "$target" ]; then',
                    "  exit 0",
                    "fi",
                    'echo "Missing or empty delivery: $target" >&2',
                    "exit 10",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        verify_sh.chmod(0o755)

        model = self._resolved_model_name or os.environ.get("SINGULARITY_MODEL") or "step-5"
        effort = self.effort or os.environ.get("SINGULARITY_EFFORT") or ("xhigh" if model == "step-5" else "high")
        output_tokens = 16384 if model == "step-5" else 8192
        case_data = {
            "name": "harbor-task",
            "goal": instruction,
            "outputs": [self.output_subdir],
            # Harbor scores the uploaded files later. This local check only
            # establishes deliverability and cannot label private-root examples.
            "feedback": "public",
            "inputsDir": "inputs",
            "verifier": {
                "dir": "verifier",
                "command": ["/bin/sh", "/verifier/verify.sh"],
                "timeoutMs": 60_000,
            },
            "method": {"planner": "", "worker": "", "workerFiles": {}},
            "config": {
                "models": {
                    "planner": {
                        "provider": self.provider,
                        "model": model,
                        "effort": effort,
                        "contextTokens": 700000,
                        "outputTokens": output_tokens,
                        "toolCalls": 24,
                        "wallMs": 600000,
                    },
                    "worker": {
                        "provider": self.provider,
                        "model": model,
                        "effort": effort,
                        "contextTokens": 700000,
                        "outputTokens": output_tokens,
                        "toolCalls": 32,
                        "wallMs": 600000,
                    },
                },
                "budget": {"requests": 80, "tokens": 2000000, "wallMs": 900000},
                "concurrency": self.concurrency,
                "maxDepth": 0 if self.mode == "leaf-only" else self.max_depth,
                "maxFanout": 4,
                "maxRevisions": 2,
                "maxArtifactBytes": 64 * 1024 * 1024,
                "commandMs": 60000,
                "verifyTimeoutMs": 60000,
                "network": False,
                "readonly": [],
                "env": {"CANDIDATE_DIR": "/candidate"},
            },
        }
        case_path = staging / "case.json"
        case_path.write_text(json.dumps(case_data, indent=2) + "\n", encoding="utf-8")

        loop = asyncio.get_running_loop()
        proc_env = os.environ.copy()
        ctx_mgr = (
            HarborExecBridge(environment, loop, bind_root_links=self.bind_root_links)
            if self.use_exec_bridge
            else nullcontext(None)
        )
        with ctx_mgr as bridge:
            if bridge is not None:
                proc_env["SINGULARITY_SANDBOX_EXEC_URL"] = bridge.url
                proc_env["SINGULARITY_SANDBOX_EXEC_TOKEN"] = bridge.token
            code, stdout, stderr = await self._run_host(
                [
                    node_exe,
                    str(self.spec_tree_dir / "src" / "cli.ts"),
                    "run",
                    str(case_path),
                    "--out",
                    str(store_dir),
                    "--mode",
                    self.mode,
                ],
                env=proc_env,
            )

        try:
            result = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"spec-tree cli.ts failed (exit={code}): {stderr.strip() or stdout.strip()}"
            ) from exc
        if not isinstance(result, dict):
            raise RuntimeError(f"spec-tree output must be a JSON object (exit={code}): {stdout.strip()}")

        run_id = result.get("runId")
        verdict = result.get("verdict")
        if not isinstance(run_id, str) or not run_id:
            raise RuntimeError(f"spec-tree output missing runId: {stdout}")

        if delivery_dir.exists():
            shutil.rmtree(delivery_dir)
        mat_code, mat_out, mat_err = await self._run_host(
            [
                node_exe,
                "--input-type=module",
                "-e",
                _MATERIALIZE_JS,
                str(store_dir),
                run_id,
                str(delivery_dir),
            ],
            env=os.environ.copy(),
        )
        if mat_code != 0:
            raise RuntimeError(f"Failed to materialize delivery: {mat_err.strip() or mat_out.strip()}")
        try:
            mat_info = json.loads(mat_out)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid materialization output: {mat_out.strip()}") from exc
        if not isinstance(mat_info, dict):
            raise RuntimeError(f"Materialization output must be a JSON object: {mat_out.strip()}")
        if mat_info.get("materialized"):
            delivered = delivery_dir / self.output_subdir
            if delivered.is_dir() and not delivered.is_symlink():
                if "/" in self.output_subdir:
                    target_dir = f"{self.workdir.rstrip('/')}/{self.output_subdir}"
                    mk_res = await environment.exec(command=f"mkdir -p {shlex.quote(target_dir)}")
                    if mk_res.return_code != 0:
                        raise RuntimeError(
                            f"Failed to create delivery directory {target_dir}: {mk_res.stderr or mk_res.stdout}"
                        )
                    await environment.upload_dir(source_dir=delivered, target_dir=target_dir)
                else:
                    await environment.upload_dir(source_dir=delivered, target_dir=self.workdir)
            elif delivered.is_file() and not delivered.is_symlink():
                upload_stage = staging / "upload-stage"
                if upload_stage.exists():
                    shutil.rmtree(upload_stage)
                target_file = upload_stage / self.output_subdir
                target_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(delivered, target_file)
                await environment.upload_dir(source_dir=upload_stage, target_dir=self.workdir)

        atif_code, atif_out, atif_err = await self._run_host(
            [
                node_exe,
                str(self.spec_tree_dir / "scripts" / "export-atif.mjs"),
                str(store_dir),
                run_id,
                "--out",
                str(trajectory_path),
            ],
            env=os.environ.copy(),
        )
        if atif_code != 0:
            if verdict == "error":
                raise RuntimeError(str(result.get("error") or "Spec-Tree run ended with verdict=error"))
            raise RuntimeError(f"export-atif.mjs failed: {atif_err.strip() or atif_out.strip()}")

        if not trajectory_path.is_file():
            raise RuntimeError(f"export-atif.mjs did not write trajectory file: {trajectory_path}")
        trajectory = Trajectory.model_validate_json(trajectory_path.read_bytes())
        metrics = trajectory.final_metrics
        if metrics is not None:
            context.n_input_tokens = metrics.total_prompt_tokens
            context.n_output_tokens = metrics.total_completion_tokens
            context.n_cache_tokens = metrics.total_cached_tokens
        context.metadata = {
            "spec_tree_run_id": run_id,
            "store_dir": str(store_dir),
            "verdict": verdict,
            "verification_scope": "delivery-only",
        }

        if verdict == "error":
            raise RuntimeError(str(result.get("error") or "Spec-Tree run ended with verdict=error"))
