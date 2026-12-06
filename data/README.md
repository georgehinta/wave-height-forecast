# Data

The data isn't in this repo. It's public hourly buoy data from NOAA's National Data Buoy Center:
https://www.ndbc.noaa.gov/data/historical/stdmet/

`pipeline/1_download_buoy_data.py` downloads it for the 7 stations and 3 years set in `pipeline/config.py`
(41010, 42020, 44025, 46001, 46026, 46050, 51001 for 2022 to 2024). The raw downloads are about 12 MB.
The later steps write cleaned and feature files into this folder, and those add up to about 750 MB.
