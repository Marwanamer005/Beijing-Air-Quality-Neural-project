# report/

| File | What it is |
|---|---|
| `report.pdf` | the technical report (IEEE two-column layout, 9 pages including references) |
| `report.html` | the source of the PDF; edit this, then rebuild |
| `report_editable.docx` | the same text as a Word file, for teammates who want to edit in Word (single column) |
| `figures/` | the figures used in the report, copied from `results/figures/` |
| `build_report.js` | rebuilds `report.pdf` from `report.html` |
| `slides.pdf` | the discussion slides (to add) |

Before submitting: fill in the member names in the title and in the contributions table (Table XI), and the "Experiments run" column.

Rebuild the PDF (needs Node.js and Playwright: `npm i playwright` then `npx playwright install chromium`):

    node report/build_report.js report/report.html report/report.pdf

Or open `report.html` in Chrome and print to PDF (Letter, margins "Default", background graphics on).
