# Data notes

## Dataset

The project includes `raw/ames_housing.csv`, a local copy of the Ames Housing sales data. It contains 2,930 rows and 83 CSV columns: the documented sale/property fields plus a blank-named export index. The cleaning workflow drops that export index and retains the 82 documented fields.

The assessment workspace supplied this CSV. The original source published the Ames Housing data and its documentation through the Journal of Statistics Education archive. The archive identifies De Cock as the contributor and describes the 2,930-observation, 82-variable dataset. The source paper states that the residential sales came from the Ames City Assessor's Office, covers 2006–2010, and retains unusual values rather than excluding them as outliers. [Official JSE data archive](https://jse.amstat.org/jse_data_archive.htm) · [Original tab-separated data](https://jse.amstat.org/v19n3/decock/AmesHousing.txt) · [Original spreadsheet](https://jse.amstat.org/v19n3/decock/AmesHousing.xls).

The source dataset and field definitions are attributed to:

De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. *Journal of Statistics Education, 19*(3). https://doi.org/10.1080/10691898.2011.11889627

Original article: [Taylor & Francis](https://www.tandfonline.com/doi/abs/10.1080/10691898.2011.11889627)  
Variable documentation: [Ames data documentation](https://jse.amstat.org/v19n3/decock/DataDocumentation.txt)

The JSE data-user policy permits use of data sets in teaching with attribution. The supplied file was accessed for this assessment on 12 December 2026; cite the dataset name, contributor, JSE archive, and access date in the submitted report. See the [JSE data-user policy](https://jse.amstat.org/jse_users.htm).

## Missing data

The data documentation describes many feature-specific codes. For fields such as alley, pool, fence, fireplace, garage, and basement, a blank can indicate the feature is absent. Preserve that distinction from a genuinely unknown measurement. The supplied CSV has blank cells; the pipeline leaves them visible and records their frequency rather than imputing them globally.

## Local files

| Path | Description |
|---|---|
| `raw/ames_housing.csv` | Supplied CSV; never modified by the workflow. It has 2,930 rows and 83 CSV columns, including an export index. |
| `processed/ames_housing_clean.csv` | Generated analysis copy with the export index and `Order`/`PID` identifiers omitted. It retains the 80 documented analytical fields. |

The supplied CSV's original local download date and conversion path were not included. The source publication and official source-data links above document its upstream provenance. The raw file's identifiers are retained only in the untouched input; the processed analysis copy omits them.
