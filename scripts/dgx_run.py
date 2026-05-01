#!/usr/bin/env python
"""
Reusable SSH/SFTP dispatcher for driving DGX Spark from Windows.

Upload whitelisted source dirs, run a remote command, optionally download
result paths back to the Windows repo. Used by every Phase 1-5 run.
"""
import argparse
import os
import stat
import sys
from pathlib import Path

import paramiko

HOST = os.environ.get("DGX_HOST", "dgx.internal")
USER = os.environ.get("DGX_USER", "researcher")
PASS = os.environ.get("DGX_PASS")
REMOTE_ROOT = "/home/researcher/cs6384_hallucination/project"

if not PASS:
    sys.exit("DGX_PASS env var is not set. Export it (or use SSH key auth) before running.")

UPLOAD_DIRS = ["src", "scripts", "tests"]


def _sftp_mkdir_p(sftp, remote_dir: str) -> None:
    parts = remote_dir.strip("/").split("/")
    cur = ""
    for p in parts:
        cur = f"{cur}/{p}"
        try:
            sftp.stat(cur)
        except FileNotFoundError:
            sftp.mkdir(cur)


def _upload_dir(sftp, local_dir: Path, remote_dir: str) -> int:
    n = 0
    for root, dirs, files in os.walk(local_dir):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        rel_root = Path(root).relative_to(local_dir)
        rd = f"{remote_dir}/{rel_root.as_posix()}" if str(rel_root) != "." else remote_dir
        _sftp_mkdir_p(sftp, rd)
        for f in files:
            if f.endswith(".pyc"):
                continue
            lp = Path(root) / f
            rp = f"{rd}/{f}"
            sftp.put(str(lp), rp)
            n += 1
    return n


def _download(sftp, remote_path: str, local_path: Path) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        st = sftp.stat(remote_path)
    except FileNotFoundError:
        print(f"[dgx_run] remote missing: {remote_path}")
        return
    if stat.S_ISDIR(st.st_mode):
        local_path.mkdir(parents=True, exist_ok=True)
        for entry in sftp.listdir(remote_path):
            _download(sftp, f"{remote_path}/{entry}", local_path / entry)
    else:
        sftp.get(remote_path, str(local_path))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", required=True, help="remote shell command (bash -lc)")
    ap.add_argument("--download", action="append", default=[],
                    help="remote path (relative to REMOTE_ROOT) to SFTP back; repeatable")
    ap.add_argument("--no-upload", action="store_true", help="skip source upload")
    ap.add_argument("--timeout", type=int, default=7200, help="command timeout (s)")
    args = ap.parse_args()

    local_root = Path(__file__).resolve().parents[1]

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, username=USER, password=PASS, timeout=30)

    try:
        if not args.no_upload:
            sftp = client.open_sftp()
            try:
                _sftp_mkdir_p(sftp, REMOTE_ROOT)
                total = 0
                for d in UPLOAD_DIRS:
                    lp = local_root / d
                    if not lp.exists():
                        continue
                    n = _upload_dir(sftp, lp, f"{REMOTE_ROOT}/{d}")
                    print(f"[dgx_run] uploaded {n} files in {d}/")
                    total += n
                print(f"[dgx_run] uploaded {total} files total")
            finally:
                sftp.close()

        # Write command to a remote script to avoid quoting headaches.
        import uuid, io
        script_name = f"/tmp/dgx_run_{uuid.uuid4().hex[:8]}.sh"
        sftp = client.open_sftp()
        script_body = f"#!/usr/bin/env bash\nset -o pipefail\ncd {REMOTE_ROOT} 2>/dev/null || true\n{args.cmd}\n"
        with sftp.open(script_name, "w") as rf:
            rf.write(script_body)
        sftp.chmod(script_name, 0o755)
        sftp.close()

        wrapped = f"bash -l {script_name}"
        # Avoid UnicodeEncodeError on Windows cp1252 stdout (tqdm uses ▉ etc.)
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        print(f"[dgx_run] RUN via {script_name}:\n--- script ---\n{script_body}--- end ---")
        stdin, stdout, stderr = client.exec_command(wrapped, timeout=args.timeout, get_pty=False)
        # Stream stdout
        for line in iter(stdout.readline, ""):
            if not line:
                break
            try:
                sys.stdout.write(line)
            except UnicodeEncodeError:
                sys.stdout.write(line.encode("utf-8", "replace").decode("ascii", "replace"))
            sys.stdout.flush()
        rc = stdout.channel.recv_exit_status()
        err = stderr.read().decode("utf-8", errors="replace")
        if err:
            try:
                sys.stderr.write(err)
            except UnicodeEncodeError:
                sys.stderr.write(err.encode("utf-8", "replace").decode("ascii", "replace"))
        print(f"[dgx_run] exit={rc}")

        if args.download:
            sftp = client.open_sftp()
            try:
                for rp in args.download:
                    remote = f"{REMOTE_ROOT}/{rp}"
                    local = local_root / rp
                    print(f"[dgx_run] DL {remote} -> {local}")
                    _download(sftp, remote, local)
            finally:
                sftp.close()
        return rc
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
