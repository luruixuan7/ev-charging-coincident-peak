# Released dates and calendar conventions

The date values in the public primary dataset are shifted labels for confidentiality. They are not literal collection dates. The released span is 2024-08-30 to 2025-08-31; the analysis uses the 365 labels from 2024-09-01 to 2025-08-31.

Month, hour, sequence order and time differences are preserved. Weekday-sensitive analyses must use scripts/lib/data.py::calendar_weekday rather than the weekday of the displayed label. A fixed calendar phase supplied with this release preserves the source weekday classes without publishing the source-year labels. Public external datasets retain their own dates and are not subject to this correction.

All energy, price, session and activity values are unchanged. Existing forecast arrays are unchanged. The released panel's date labels and primary result date labels are aligned with the public CSVs. This update does not claim new model training or a new scientific result.

The original manuscript link remains https://figshare.com/s/eb4552a43f5b1e2217fa . The item and its private share token have not been replaced.
