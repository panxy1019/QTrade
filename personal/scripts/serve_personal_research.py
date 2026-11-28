"""Validate a proposed personal identity; this revision cannot start a service.

No default contract, credentials, account, archive, experiment or port is supplied.
The old general HTTP/worker uses an incompatible 1M/Top20 economic contract. A
future launch entry needs separately reviewed personal economic/API integration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.personal.runtime import configure_personal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity-contract", type=Path, required=True)
    parser.add_argument("--identity-contract-sha256", required=True)
    parser.add_argument("--secrets-file", type=Path, required=True)
    args = parser.parse_args()
    identity = configure_personal(contract=args.identity_contract,
                                  contract_sha256=args.identity_contract_sha256,
                                  secrets_file=args.secrets_file)
    print(json.dumps({
        "state": "VALIDATED_IDENTITY_ONLY", "namespace": identity.namespace,
        "service_started": False, "research_submission_allowed": False,
        "economic_api_integration": "REQUIRED_BEFORE_A_NEW_LAUNCH_ENTRY",
        "live_trading_enabled": False,
    }))


if __name__ == "__main__":
    main()
