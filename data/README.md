# data/

## Source

Beijing Multi-Site Air Quality, UCI Machine Learning Repository, dataset 501:
https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data
(Zhang et al., 2017; licence CC BY 4.0).

Hourly readings from 12 monitoring stations, 1 March 2013 to 28 February 2017:
420,768 rows, 18 columns (6 pollutants, 6 weather variables, date parts, station).

## Get the data

    python data/download_data.py

This downloads the zip from UCI and puts the 12 files
`PRSA_Data_<Station>_20130301-20170228.csv` in `data/raw/`.
If the download fails, get the zip from the link above by hand and extract the 12 CSV files into `data/raw/`.

## Folders

| Folder | What is in it | In git? |
|---|---|---|
| `raw/` | the 12 original station CSVs, never edited | no (`.gitignore`) |
| `raw/five_cities/` | the 5 CSVs of UCI dataset 394 "PM2.5 Data of Five Chinese Cities" (https://archive.ics.uci.edu/dataset/394), used only by `src/transfer.py` | no |
| `interim/` | `clean.csv`, written by `notebooks/milestone2_Cleaning_Splits.ipynb` | no (45 MB, rebuilt by the notebook) |

The train / validation / test boundaries are in `configs/split.json`:
train up to 2016-02-29 23:00, validation up to 2016-08-31 23:00, test after that.
