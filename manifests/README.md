# Reproducibility manifests

This directory contains small, publication-safe records for experiments whose
raw data and generated outputs are intentionally excluded from Git.

`paper1_freeze.yaml` records the frozen Paper 1 evidence, source-product
identifiers, dataset checksums, and the checksums of the detailed local freeze
manifests. The detailed manifests remain under `outputs/` locally and are not
redistributed because that directory can contain derived data and large
experiment artefacts.

Use these records together with the tracked configurations and the data-source
instructions in the project README. A checksum identifies a local artefact; it
does not grant redistribution rights for the underlying ICOS/ObsPack data.
