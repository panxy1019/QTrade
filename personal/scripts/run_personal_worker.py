"""One isolated personal software-queue operation; signing key from stdin only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def require(condition: bool,message: str) -> None:
    if not condition:
        raise ValueError(message)


def isolate_environment(value: dict,source_root: Path) -> None:
    """Bind dependency writes before importing any project or native modules."""
    def path(raw: str) -> Path:
        result = Path(raw)
        require(result.is_absolute() and not any(p.is_symlink() for p in (result,*result.parents)),
                "PERSONAL_WORKER_RUNTIME_PATH")
        return result.resolve()

    runtime = path(value["runtime_root"])
    require(runtime.is_dir(),"PERSONAL_WORKER_RUNTIME_MISSING")
    for roots in (value["read_only_roots"],value["protected_roots"],[str(source_root)]):
        require(type(roots) is list and roots,"PERSONAL_WORKER_ROOT_INVENTORY")
        for raw in roots:
            retained = path(raw)
            require(not runtime.is_relative_to(retained) and not retained.is_relative_to(runtime),
                    "PERSONAL_WORKER_RUNTIME_OVERLAP")
    io_root = path(str(runtime/"worker-io"))
    io_root.mkdir(exist_ok=True)
    directories = {name:path(str(io_root/name)) for name in ("home","cache","config","data","temp","work")}
    for directory in directories.values():
        directory.mkdir(exist_ok=True)
    # Retain only OS bootstrap and locale settings. Never inherit dependency,
    # service, tracking, credentials, home/cache/temp or Python search settings.
    allowed = {key:val for key,val in os.environ.items() if key.upper() in
               {"SYSTEMROOT","WINDIR","COMSPEC","PATHEXT","LANG","LC_ALL","LC_CTYPE","TZ"}}
    search = [str(Path(sys.executable).parent),os.defpath]
    if os.name == "nt":
        search.insert(1,str(Path(os.environ["SYSTEMROOT"])/"System32"))
    os.environ.clear()
    os.environ.update(allowed,PATH=os.pathsep.join(search),LIVE_TRADING_ENABLED="false",PYTHONDONTWRITEBYTECODE="1",
        HOME=str(directories["home"]),USERPROFILE=str(directories["home"]),
        APPDATA=str(directories["config"]),LOCALAPPDATA=str(directories["cache"]),
        XDG_CACHE_HOME=str(directories["cache"]),XDG_CONFIG_HOME=str(directories["config"]),
        XDG_DATA_HOME=str(directories["data"]),MPLCONFIGDIR=str(directories["cache"]/"matplotlib"),
        TMP=str(directories["temp"]),TEMP=str(directories["temp"]),TMPDIR=str(directories["temp"]),
        JOBLIB_TEMP_FOLDER=str(directories["temp"]))
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[name] = "2"
    os.chdir(directories["work"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope",required=True,type=Path)
    parser.add_argument("--scope-sha256",required=True)
    parser.add_argument("--spool",required=True,type=Path)
    parser.add_argument("--runs",required=True,type=Path)
    parser.add_argument("--operation",required=True,choices=("work-once","status","cancel"))
    parser.add_argument("--job-id")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    source_root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(source_root/"src"),str(source_root)]
    require(args.scope.is_absolute() and not any(p.is_symlink() for p in (args.scope,*args.scope.parents)),"PERSONAL_WORKER_SCOPE_PATH")
    data = args.scope.read_bytes()
    require(hashlib.sha256(data).hexdigest() == args.scope_sha256,"PERSONAL_WORKER_SCOPE_PIN")
    value = json.loads(data)
    require(set(value) == {"schema_version","runtime_root","read_only_roots","protected_roots"} and
            value["schema_version"] == "qtrade.personal-software-worker-scope.v1","PERSONAL_WORKER_SCOPE_FIELDS")
    isolate_environment(value,source_root)
    secret = sys.stdin.readline(4096).rstrip("\r\n")
    require(len(secret) >= 32,"PERSONAL_WORKER_STDIN_SIGNING_KEY_REQUIRED")
    from qtrade.research.personal.prepared_storage import StorageScope
    from qtrade.research.personal.jobs import PersonalQueue

    scope = StorageScope(Path(value["runtime_root"]),tuple(Path(p) for p in value["read_only_roots"]),
                         tuple(Path(p) for p in value["protected_roots"]))
    queue = PersonalQueue(args.spool,args.runs,scope,secret)
    if args.operation == "work-once":
        require(args.job_id is None,"PERSONAL_WORKER_ONCE_NO_JOB_OVERRIDE")
        result = queue.worker_once()
    else:
        require(args.job_id is not None,"PERSONAL_WORKER_JOB_ID_REQUIRED")
        result = queue.status(args.job_id) if args.operation == "status" else queue.cancel(args.job_id)
    print(json.dumps({"operation":args.operation,"result":result,"live_trading_enabled":False}))


if __name__ == "__main__":
    main()
