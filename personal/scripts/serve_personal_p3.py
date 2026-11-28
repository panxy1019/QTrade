"""Serve the retained personal research API plus explicit P3 read-only views."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--profile-sha256", required=True)
    parser.add_argument("--private-identity", type=Path, required=True)
    parser.add_argument("--p3-root", type=Path, required=True)
    parser.add_argument("--p4-root", type=Path)
    parser.add_argument("--news-root", type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(source / "src"), str(source)]
    from qtrade.research.data_versions import file_hash
    from qtrade.research.personal.fees import require
    from qtrade.research.personal_regulatory_service import (
        api_environment,
        load_private_identity,
        load_service_profile,
        require_api_interpreter,
    )

    profile = load_service_profile(args.profile, args.profile_sha256)
    require_api_interpreter(profile)
    require(
        profile.body["source_sha256"].get("scripts/serve_personal_p3.py")
        == file_hash(Path(__file__)),
        "P3_SERVER_SOURCE_PIN",
    )
    news_view_source = "src/qtrade/research/personal_premarket_news_web.py"
    require(
        profile.body["source_sha256"].get(news_view_source) == file_hash(source / news_view_source),
        "PREMARKET_NEWS_VIEW_SOURCE_PIN",
    )
    identity = load_private_identity(profile, args.private_identity)
    environment = api_environment(profile, identity)
    for name in ("api-home", "api-cache", "api-temp"):
        (profile.runtime_root / name).mkdir(exist_ok=True)
    os.environ.clear()
    os.environ.update(environment)
    import uvicorn

    from qtrade.api import research_workflow as auth
    from qtrade.api.personal_research import create_app
    from qtrade.research.personal_p3_web import install_routes
    from qtrade.research.personal_premarket_news_web import install_news_route

    app = create_app(profile, args.private_identity)
    install_routes(app, args.p3_root, authorize=auth.actor, p4_root=args.p4_root)
    roots = (
        profile.source_root, profile.runtime_root, args.p3_root,
        *profile.scope.read_only_roots, *profile.scope.protected_roots,
    )
    install_news_route(
        app, args.news_root, authorize=auth.actor,
        isolated_from=roots if args.p4_root is None else (*roots, args.p4_root),
    )
    uvicorn.run(
        app,
        host=profile.body["listen_host"],
        port=profile.body["listen_port"],
        access_log=False,
        proxy_headers=False,
        timeout_keep_alive=5,
    )


if __name__ == "__main__":
    main()
