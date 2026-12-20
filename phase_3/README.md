# Phase III – Data Visualization

The final report and submission materials are available in `outputs/phase_3/`.

- `Kosova.pbix` – Interactive Power BI Desktop report with the embedded semantic model and municipality map.
- `Investimet.pdf` – Static analytical report generated with Python and Matplotlib.
- `Kosova_PowerBI.pdf` – PDF export of the interactive Power BI report.
- `PVDH_Faza_III_Prezantimi.pptx` – Presentation covering the methodology, findings and interactive demonstration.

## Reproducing the static analysis

Install the dependencies listed in `requirements.txt` and run the following command from the repository root:

```bash
python phase_3/build_revision.py
```

The regenerated outputs are saved in `outputs/phase_3_regenerated/`. The script uses the archived inputs in `phase_3/inputs/`, which preserve the exact Phase II dataset used for the submitted report, including 124,262 source records and 7,806 flagged records. The compressed CSV contains the original dataset without modifications. The Phase II dataset in the repository root contains 7,296 flagged records. The archived inputs ensure that the submitted results can be reproduced. The input folder also includes the reviewed monthly anomaly cases, sector dictionary, municipality crosswalk and geographic boundaries required by the static plots.

`build_revision.py` generates the aggregated data and initial Power BI project, then calls `static_revision.py` to produce the Matplotlib visualizations. The final Power BI report, including the custom municipality map, report theme and page layout adjustments, is saved in `Kosova.pbix`.
