"""Run only explicit signed diagnostic requests; no rolling training or recovery."""
from __future__ import annotations
import argparse
from pathlib import Path
import os
import signal
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--profile-sha256', required=True)
    parser.add_argument('--private-identity', type=Path, required=True)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(source / 'src'), str(source)]
    from qtrade.research.data_versions import file_hash
    from qtrade.research.personal.fees import require
    from qtrade.research.personal_regulatory_service import (
        api_environment, load_private_identity, load_service_profile, require_api_interpreter,
    )
    profile = load_service_profile(args.profile, args.profile_sha256)
    require_api_interpreter(profile)
    require(profile.body['source_sha256'].get('scripts/run_personal_replay_daemon.py') == file_hash(Path(__file__)) and
            profile.body['source_sha256'].get('src/qtrade/research/personal_regulatory_worker.py') ==
            file_hash(source / 'src/qtrade/research/personal_regulatory_worker.py'), 'PERSONAL_DAEMON_SOURCE_PINS')
    identity = load_private_identity(profile, args.private_identity)
    environment = api_environment(profile, identity)
    for name in ['api-home', 'api-cache', 'api-temp']: (profile.runtime_root / name).mkdir(exist_ok=True)
    os.environ.clear(); os.environ.update(environment)
    from qtrade.research.personal_regulatory_worker import ReplaySupervisor
    supervisor = ReplaySupervisor(profile, args.private_identity)
    def stop(*_): supervisor.stop_requested = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    supervisor.run(once=args.once)


if __name__ == '__main__': main()
