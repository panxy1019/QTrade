"""Closed, JSON-exportable task compilation and an importable native Dataset."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from qlib.data.dataset import Dataset  # type: ignore[import-not-found]

from qtrade.research import combinatorial_execution as adapters

from . import components


class PreparedResearchDataset(Dataset):  # type: ignore[misc]
    """Native Dataset interface over one physically checked immutable preparation.

    Recorder serialization stores controlled paths and the specification only.
    Loading this trusted, locally produced dataset reuses the exported processor
    state.  It never silently refits normalization during inference.
    """

    def __init__(
        self,
        dataset_root: str,
        preparation_root: str,
        spec: dict[str, Any],
        output_root: str,
        source_revision: str,
        processor_root: str | None = None,
    ) -> None:
        super().__init__()
        self.dataset_root, self.preparation_root = dataset_root, preparation_root
        self.spec, self.output_root = spec, output_root
        self.source_revision, self.processor_root = source_revision, processor_root
        self._load()

    def _load(self) -> None:
        from . import data, label_registry, processor_registry
        from .runner import require, source_hashes

        self.bundle = data.load_bundle(
            Path(self.dataset_root),
            Path(self.preparation_root),
            self.spec,
        )
        self.bundle = label_registry.apply_bundle(self.bundle, self.spec, Path(self.dataset_root))
        self.feature_spec = data.feature_spec(self.spec, self.bundle)
        self.views = data.prepare_views(self.bundle, self.spec)
        restored = Path(self.processor_root) if self.processor_root else None
        self.inference, self.training, self.norm = processor_registry.native_datasets(
            self.views,
            self.feature_spec,
            restored,
        )
        self.runtime = components.model(self.spec["model_id"]).adapter.runtime()
        self.identity = components.model_identity(
            self.bundle,
            self.feature_spec,
            self.views,
            self.runtime,
            source_hashes(),
            adapters._numeric_environment(),
        )
        self.identity["feature_set_id"] = self.spec["feature_set_id"]
        self.identity["preparation_sha256"] = self.spec["preparation_sha256"]
        require(self.identity["factor_ids"] == self.feature_spec["factor_ids"], "FEATURE_ORDER")

    def materialize_compatibility_inputs(self) -> None:
        """Read-only analysis projections keep their existing parquet contract."""
        from .runner import require

        output = Path(self.output_root) / "inputs"
        require(not output.exists(), "INPUT_PROJECTION_MUST_BE_NEW")
        output.mkdir()
        self.bundle["factors"].to_parquet(output / "factors.parquet")
        if "label_fields_bytes" in self.bundle:
            with (output / "eligibility-labels.parquet").open("xb") as handle:
                handle.write(self.bundle["label_fields_bytes"])
        else:
            shutil.copyfile(Path(self.bundle["input_root"]) / "eligibility-labels.parquet",
                            output / "eligibility-labels.parquet")
        shutil.copyfile(Path(self.bundle["input_root"]) / "execution-status.parquet",
                        output / "execution-status.parquet")
        materialization = {
            "schema_version": "qtrade.qlib-core-inputs.v1",
            "dataset_id": self.spec["dataset_id"],
            "contract_sha256": self.spec["dataset_contract_sha256"],
            "preparation_sha256": self.spec["preparation_sha256"],
            "feature_set_id": self.spec["feature_set_id"],
            "factor_ids": self.feature_spec["factor_ids"],
            "factor_refs": self.bundle["factor_refs"],
            "source_revision": self.source_revision,
            "label_basis": "ORIGINAL_FLOAT64_HFQ_NEXT_CLOSE_RETURN",
            "feature_projection": "ORDERED_SELECTED_COLUMNS_UNCHANGED_VALUES",
            "price_fill_performed": False,
        }
        if "feature_binding" in self.bundle:
            materialization["feature_binding"] = self.bundle["feature_binding"]
        if "label_binding" in self.bundle:
            materialization.update(label_binding=self.bundle["label_binding"],
                                   label_id=self.bundle["label_binding"]["recipe"]["id"],
                                   label_basis=self.bundle["label_binding"]["recipe"]["label_basis"])
        adapters._write(
            output / "materialization.json",
            materialization,
        )

    def prepare(self, *args: Any, **kwargs: Any) -> Any:
        if not hasattr(self, "inference"):
            self._load()
        return self.inference.prepare(*args, **kwargs)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "dataset_root": self.dataset_root,
            "preparation_root": self.preparation_root,
            "spec": self.spec,
            "output_root": self.output_root,
            "source_revision": self.source_revision,
            "processor_root": str(Path(self.output_root) / "model"),
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
