from __future__ import annotations

import asyncio
from concurrent.futures import CancelledError as FutureCancelledError, Future
from contextlib import suppress
from dataclasses import dataclass
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shlex
import shutil
import stat
import tempfile
import threading
import time
from typing import Any

from harbor.environments.base import BaseEnvironment

_VALID_EXEC_ID = re.compile(r"^[A-Za-z0-9_-]+$")
_RUNTIME_BINS: dict[str, str] = {"/runtime/python3": "python3", "/runtime/node": "node"}
MountSpec = tuple[str, str, bool]


@dataclass
class _InflightExec:
    started: float
    future: Future[dict[str, Any]] | None = None
    work_task: asyncio.Task[dict[str, Any]] | None = None
    exec_task: asyncio.Task[Any] | None = None
    cancel_requested: bool = False
    cleaning_up: bool = False


def _build_result(
    started: float,
    *,
    code: int | None = None,
    signal_name: str | None = None,
    stdout: str = "",
    stderr: str = "",
    timed_out: bool = False,
    cancelled: bool = False,
    truncated: bool = False,
    cleanup_confirmed: bool = True,
) -> dict[str, Any]:
    return {
        "code": code,
        "signal": signal_name,
        "stdout": stdout,
        "stderr": stderr,
        "timedOut": timed_out,
        "cancelled": cancelled,
        "truncated": truncated,
        "elapsedMs": max(0.0, (time.monotonic() - started) * 1000.0),
        "cleanupConfirmed": cleanup_confirmed,
    }


def _normalize_target(target: str) -> str:
    if not target or not target.startswith("/") or "\x00" in target:
        raise ValueError(f"Invalid virtual mount target: {target!r}")
    parts = [p for p in PurePosixPath(target).parts if p != "/"]
    if ".." in parts or "." in parts:
        raise ValueError(f"Virtual mount target cannot contain '.' or '..': {target!r}")
    return "/" + "/".join(parts) if parts else "/"


def _parse_mounts(payload: dict[str, Any]) -> list[MountSpec]:
    mounts: list[MountSpec] = [("/work", str(payload["work"]), True)]
    for field, writable in (("writable", True), ("readonly", False)):
        entries = payload.get(field, [])
        if not isinstance(entries, list):
            raise ValueError(f"{field} must be a list of mount entries")
        for entry in entries:
            if not isinstance(entry, dict) or "target" not in entry or "source" not in entry:
                raise ValueError(f"Each {field} mount must have 'target' and 'source'")
            mounts.append((_normalize_target(str(entry["target"])), str(entry["source"]), writable))
    return sorted(mounts, key=lambda m: len(m[0]))


def _build_prefix_regex(targets: list[str]) -> re.Pattern[str] | None:
    if not targets:
        return None
    escaped = "|".join(re.escape(t) for t in sorted(targets, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9_./-])({escaped})(?=$|[/\s\"'=:;,)}}\]`])")


def _rewrite_value(text: str, pattern: re.Pattern[str] | None, mapping: dict[str, str]) -> str:
    rewritten = _RUNTIME_BINS.get(text, text)
    if rewritten == text:
        for src, dst in _RUNTIME_BINS.items():
            rewritten = rewritten.replace(src, dst)
    return pattern.sub(lambda m: mapping[m.group(1)], rewritten) if pattern is not None else rewritten


def _clip_outputs(stdout: str, stderr: str, max_bytes: int) -> tuple[str, str, bool]:
    out_b, err_b = stdout.encode("utf-8", errors="replace"), stderr.encode("utf-8", errors="replace")
    if len(out_b) + len(err_b) <= max_bytes:
        return stdout, stderr, False
    out_take = min(len(out_b), max_bytes)
    err_take = min(len(err_b), max(0, max_bytes - out_take))
    return out_b[:out_take].decode("utf-8", errors="replace"), err_b[:err_take].decode("utf-8", errors="replace"), True


def _is_regular_file(path: Path) -> bool:
    return os.path.lexists(path) and not path.is_symlink() and stat.S_ISREG(os.lstat(path).st_mode)


def _remove_path(path: Path) -> None:
    if not os.path.lexists(path):
        return
    if path.is_symlink() or not path.is_dir():
        path.unlink()
    else:
        shutil.rmtree(path)


def _sync_downloaded_dir(src: Path, dst: Path) -> None:
    if dst.is_symlink():
        dst.unlink()
    dst.mkdir(parents=True, exist_ok=True)
    for item in list(dst.iterdir()):
        src_item = src / item.name
        if not os.path.lexists(src_item) or src_item.is_symlink():
            _remove_path(item)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_symlink():
            _remove_path(target)
            continue
        st = os.lstat(item)
        if stat.S_ISDIR(st.st_mode):
            if os.path.lexists(target) and (target.is_symlink() or not target.is_dir()):
                target.unlink()
            _sync_downloaded_dir(item, target)
        elif stat.S_ISREG(st.st_mode):
            _remove_path(target)
            shutil.copy2(item, target, follow_symlinks=False)
        else:
            _remove_path(target)


def _build_link_cmd(target: str, remote_path: str) -> str:
    tq, rq, pq = shlex.quote(target), shlex.quote(remote_path), shlex.quote(str(PurePosixPath(target).parent))
    link = f"mkdir -p {pq} && ln -sfn {rq} {tq} && printf '%s\\n' {tq}"
    return (
        f"if [ ! -e {tq} ] && [ ! -L {tq} ]; then {link}; "
        f'elif [ -L {tq} ]; then case "$(readlink {tq} 2>/dev/null || true)" in /tmp/spec-tree-*) {link} ;; esac; fi'
    )


class HarborExecBridge:
    """HTTP bridge exposing a Harbor BaseEnvironment to ExecBridgeSandbox."""

    def __init__(
        self, environment: BaseEnvironment, loop: asyncio.AbstractEventLoop, token: str | None = None, bind_root_links: bool = True
    ) -> None:
        self.environment = environment
        self.loop = loop
        self.token = token or secrets.token_urlsafe(32)
        self.bind_root_links = bind_root_links
        self.url: str = ""
        self._lock = threading.Lock()
        self._container_lock = asyncio.Lock()
        self._inflight: dict[str, _InflightExec] = {}
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> HarborExecBridge:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def start(self) -> str:
        if self._server is not None:
            return self.url
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def _send_json(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("Request body must be a JSON object")
                return data

            def _authorized(self) -> bool:
                auth = self.headers.get("Authorization", "")
                return auth.startswith("Bearer ") and hmac.compare_digest(auth[7:], bridge.token)

            def do_POST(self) -> None:  # noqa: N802
                if not self._authorized():
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
                    return
                try:
                    payload = self._read_json()
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                if self.path == "/run":
                    try:
                        self._send_json(HTTPStatus.OK, bridge._handle_run(payload))
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    except Exception as exc:
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                elif self.path == "/cancel":
                    exec_id = payload.get("execId")
                    if not isinstance(exec_id, str) or not _VALID_EXEC_ID.match(exec_id):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid execId"})
                        return
                    self._send_json(HTTPStatus.OK, {"cancelled": bridge._handle_cancel(exec_id)})
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        self._server = server
        self.url = f"http://127.0.0.1:{server.server_address[1]}"
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def close(self) -> None:
        with self._lock:
            inflight_ids = list(self._inflight.keys())
        for exec_id in inflight_ids:
            self._handle_cancel(exec_id)
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _cancel_task_threadsafe(self, task: asyncio.Task[Any], fut: Future[dict[str, Any]] | None) -> None:
        try:
            self.loop.call_soon_threadsafe(task.cancel)
        except RuntimeError:
            if fut is not None:
                fut.cancel()

    def _handle_cancel(self, exec_id: str) -> bool:
        with self._lock:
            state = self._inflight.get(exec_id)
            if state is None:
                return False
            state.cancel_requested = True
            cleaning_up, exec_task, work_task, fut = state.cleaning_up, state.exec_task, state.work_task, state.future
        if cleaning_up:
            return True
        if exec_task is not None:
            self._cancel_task_threadsafe(exec_task, fut)
        elif work_task is not None:
            self._cancel_task_threadsafe(work_task, fut)
        elif fut is not None:
            fut.cancel()
        return True

    def _handle_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        exec_id, command, work = payload.get("execId"), payload.get("command"), payload.get("work")
        if not isinstance(exec_id, str) or not _VALID_EXEC_ID.match(exec_id):
            raise ValueError("execId must match ^[A-Za-z0-9_-]+$")
        if not isinstance(command, list) or not command or not all(isinstance(c, str) for c in command):
            raise ValueError("command must be a non-empty list of strings")
        if not isinstance(work, str) or not work:
            raise ValueError("work must be a non-empty path")
        mounts = _parse_mounts(payload)

        state = _InflightExec(started=time.monotonic())
        with self._lock:
            if exec_id in self._inflight:
                raise ValueError(f"Duplicate inflight execId: {exec_id}")
            fut = asyncio.run_coroutine_threadsafe(self._run_remote(exec_id, payload, mounts, state), self.loop)
            state.future = fut
            self._inflight[exec_id] = state
        try:
            return fut.result()
        except FutureCancelledError:
            return _build_result(state.started, signal_name="SIGKILL", cancelled=True, cleanup_confirmed=True)
        finally:
            with self._lock:
                self._inflight.pop(exec_id, None)

    async def _run_remote(
        self, exec_id: str, payload: dict[str, Any], mounts: list[MountSpec], state: _InflightExec
    ) -> dict[str, Any]:
        async def _run() -> dict[str, Any]:
            if self.bind_root_links:
                async with self._container_lock:
                    return await self._run_remote_exec(exec_id, payload, mounts, state)
            return await self._run_remote_exec(exec_id, payload, mounts, state)

        with self._lock:
            if state.cancel_requested:
                return _build_result(state.started, signal_name="SIGKILL", cancelled=True, cleanup_confirmed=True)
            work_task = asyncio.create_task(_run())
            state.work_task = work_task
        try:
            return await work_task
        except asyncio.CancelledError:
            if not work_task.done():
                work_task.cancel()
                with suppress(asyncio.CancelledError):
                    return await work_task
            return _build_result(state.started, signal_name="SIGKILL", cancelled=True, cleanup_confirmed=True)

    async def _cleanup_remote(
        self, remote_root: str, bound_links: list[str], fallback_links: dict[str, str] | None = None
    ) -> bool:
        try:
            cleanup_cmds: list[str] = ["rc=0"]
            needs_root = False
            if bound_links:
                needs_root = True
                cleanup_cmds.append("rm -f -- " + " ".join(shlex.quote(p) for p in bound_links) + " || rc=$?")
            elif fallback_links:
                needs_root = True
                for target, remote_path in fallback_links.items():
                    if target != "/":
                        tq, rq = shlex.quote(target), shlex.quote(remote_path)
                        cleanup_cmds.append(
                            f'if [ -L {tq} ] && [ "$(readlink {tq} 2>/dev/null || true)" = {rq} ]; then rm -f -- {tq} || rc=$?; fi'
                        )
            cleanup_cmds.extend([f"rm -rf -- {shlex.quote(remote_root)} || rc=$?", "exit $rc"])
            rm_res = await self.environment.exec(command="; ".join(cleanup_cmds), user="root" if needs_root else None)
            return rm_res.return_code == 0
        except Exception:
            return False

    async def _run_remote_exec(
        self, exec_id: str, payload: dict[str, Any], mounts: list[MountSpec], state: _InflightExec
    ) -> dict[str, Any]:
        with self._lock:
            if state.cancel_requested:
                return _build_result(state.started, signal_name="SIGKILL", cancelled=True, cleanup_confirmed=True)

        remote_root = f"/tmp/spec-tree-{exec_id}"
        remote_fs = f"{remote_root}/fs"
        remote_map = {t: (f"{remote_fs}{t}" if t != "/" else remote_fs) for t, _, _ in mounts}
        timeout_sec = max(0.05, float(payload.get("timeoutMs", 60_000)) / 1000.0)
        max_output_bytes = int(payload.get("maxOutputBytes", 1024 * 1024))

        code: int | None = None
        signal_name: str | None = None
        raw_stdout = raw_stderr = ""
        timed_out = cancelled = container_touched = links_attempted = False
        cleanup_confirmed = True
        bound_links: list[str] = []

        try:
            mount_entries: list[tuple[str, Path, bool, bool]] = []
            mkdir_paths: list[str] = []
            for target, host_src, writable in mounts:
                host_path = Path(host_src)
                if not host_path.exists():
                    raise FileNotFoundError(f"Mount source path does not exist: {host_src}")
                is_file = host_path.is_file()
                mount_entries.append((target, host_path, writable, is_file))
                rt = remote_map[target]
                mkdir_paths.append(str(PurePosixPath(rt).parent) if is_file else rt)
            container_touched = True
            mk_res = await self.environment.exec(command="mkdir -p " + " ".join(shlex.quote(p) for p in dict.fromkeys(mkdir_paths)))
            if mk_res.return_code != 0:
                raise RuntimeError(f"Failed to create remote dirs: {mk_res.stderr or mk_res.stdout}")

            for target, host_path, _, is_file in mount_entries:
                if is_file:
                    await self.environment.upload_file(source_path=host_path, target_path=remote_map[target])
                else:
                    await self.environment.upload_dir(source_dir=host_path, target_dir=remote_map[target])

            if self.bind_root_links:
                link_cmds = [_build_link_cmd(target, remote_map[target]) for target, _, _ in mounts if target != "/"]
                if link_cmds:
                    links_attempted = True
                    link_res = await self.environment.exec(command="; ".join(link_cmds), user="root")
                    valid_targets = {t for t in remote_map if t != "/"}
                    if link_res.return_code == 0 and link_res.stdout:
                        bound_links = list(dict.fromkeys(line for raw in link_res.stdout.splitlines() if (line := raw.strip()) in valid_targets))

            bound_set = set(bound_links)
            rewrite_map = {k: v for k, v in remote_map.items() if k not in bound_set}
            pattern = _build_prefix_regex(list(rewrite_map.keys()))
            mapped_cmd = [_rewrite_value(arg, pattern, rewrite_map) for arg in payload["command"]]
            mapped_env = {str(k): _rewrite_value(str(v), pattern, rewrite_map) for k, v in (payload.get("env") or {}).items()}
            effective_cwd = "/work" if "/work" in bound_set else remote_map["/work"]

            shell_cmd = " ".join(shlex.quote(arg) for arg in mapped_cmd)
            stdin_val = payload.get("stdin")
            if isinstance(stdin_val, str):
                shell_cmd = f"{shell_cmd} < /dev/null" if stdin_val == "" else f"printf '%s' {shlex.quote(stdin_val)} | {shell_cmd}"

            exec_task = asyncio.create_task(
                self.environment.exec(
                    command=shell_cmd, cwd=effective_cwd, env=mapped_env, timeout_sec=max(1, int(-(-timeout_sec // 1)))
                )
            )
            with self._lock:
                if state.cancel_requested:
                    exec_task.cancel()
                else:
                    state.exec_task = exec_task

            try:
                res = await asyncio.wait_for(exec_task, timeout=timeout_sec)
                code, raw_stdout, raw_stderr = res.return_code, res.stdout or "", res.stderr or ""
            except asyncio.TimeoutError:
                timed_out, signal_name = True, "SIGKILL"
            except asyncio.CancelledError:
                cancelled, signal_name = True, "SIGKILL"
            finally:
                with self._lock:
                    state.exec_task = None
                    cancel_after_exec = state.cancel_requested
                if not exec_task.done():
                    exec_task.cancel()
                    with suppress(BaseException):
                        await exec_task

            if not timed_out and not cancelled and cancel_after_exec:
                cancelled, signal_name, code = True, "SIGKILL", None

            if not timed_out and not cancelled:
                for target, host_path, writable, is_file in mount_entries:
                    if not writable:
                        continue
                    with tempfile.TemporaryDirectory(prefix="spec-tree-dl-") as tmp_dl:
                        if is_file:
                            dl_file = Path(tmp_dl) / "file"
                            await self.environment.download_file(source_path=remote_map[target], target_path=dl_file)
                            if _is_regular_file(dl_file):
                                if host_path.is_symlink():
                                    host_path.unlink()
                                shutil.copy2(dl_file, host_path, follow_symlinks=False)
                        else:
                            dl_dir = Path(tmp_dl) / "dir"
                            await self.environment.download_dir(source_dir=remote_map[target], target_dir=dl_dir)
                            if os.path.lexists(dl_dir) and not dl_dir.is_symlink() and dl_dir.is_dir():
                                _sync_downloaded_dir(dl_dir, host_path)
        except asyncio.CancelledError:
            cancelled, signal_name, code = True, "SIGKILL", None
        finally:
            if container_touched:
                with self._lock:
                    state.cleaning_up = True
                    state.exec_task = None
                fallback = remote_map if links_attempted and not bound_links else None
                cleanup_task = asyncio.create_task(self._cleanup_remote(remote_root, bound_links, fallback))
                while True:
                    try:
                        cleanup_confirmed = await asyncio.shield(cleanup_task)
                        break
                    except asyncio.CancelledError:
                        if cleanup_task.done():
                            cleanup_confirmed = False
                            break

        stdout, stderr, truncated = _clip_outputs(raw_stdout, raw_stderr, max_output_bytes)
        return _build_result(
            state.started,
            code=code, signal_name=signal_name, stdout=stdout, stderr=stderr,
            timed_out=timed_out, cancelled=cancelled, truncated=truncated, cleanup_confirmed=cleanup_confirmed,
        )
