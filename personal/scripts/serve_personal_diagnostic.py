"""Serve the standalone personal diagnostic API/static build on loopback only."""
from __future__ import annotations
import argparse
from pathlib import Path
import os
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--profile-sha256', required=True)
    parser.add_argument('--private-identity', type=Path, required=True)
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
    require(profile.body['source_sha256'].get('scripts/serve_personal_diagnostic.py') == file_hash(Path(__file__)),
            'PERSONAL_SERVER_LAUNCHER_SOURCE_PIN')
    identity = load_private_identity(profile, args.private_identity)
    environment = api_environment(profile, identity)
    for name in ['api-home', 'api-cache', 'api-temp']: (profile.runtime_root / name).mkdir(exist_ok=True)
    os.environ.clear(); os.environ.update(environment)
    from qtrade.api.personal_research import create_app
    import uvicorn
    app = create_app(profile, args.private_identity)
    uvicorn.run(app, host=profile.body['listen_host'], port=profile.body['listen_port'],
                access_log=False, proxy_headers=False, timeout_keep_alive=5)


if __name__ == '__main__': main()
