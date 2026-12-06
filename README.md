# Wave Height Forecast

Predicts the wave height one hour ahead at 7 NOAA ocean buoys, using the readings the buoys already report. This was my final project for CMPT 353 (Computational Data Science) at SFU in summer 2025.

![Predicted vs actual wave height for every hour of the 2024 test year](results/scatter_plot.png)

## Results

The model trained on 2022 and 2023 and was tested on all of 2024, a year it never saw.

- Linear regression: **RMSE 0.155 m**, MAE 0.095 m, **R² 0.983** on 2024.
- Adding squared terms and interactions for the top variables scored about the same (RMSE 0.154 m), so I kept the simpler model.
- Waves are clearly bigger in winter. An ANOVA across seasons gave p < 0.001, and the biggest 5% of waves (above 4.02 m) were mostly in December and January.
- The report in `report/` quotes R² 0.86 and RMSE 0.42 m. Those came from an earlier run, before I tightened up the code. The numbers above are what the code in this repo produces.
- **A check I added later (December 2026):** waves change slowly, so I compared the model with simply guessing "same as an hour ago". On the same 2024 rows that guess gets RMSE 0.192 m and the model gets 0.150 m, so the model cuts the error by about a fifth. Most of the high R² comes from that slow change, and the features add the rest.

## What I did

This was a solo project. I wrote the whole pipeline in Python, from downloading the data to the final statistics, and the report in `report/`.

## How it works

Eight numbered scripts in `pipeline/`, run in order:

1. **Download** the hourly weather and wave files for 7 buoys (Atlantic, Pacific, Gulf of Alaska and Hawaii) for 2022 to 2024.
2. **Clean** them. Column names change between years, NOAA marks missing values with codes like `99.0` and `MM`, and some readings are physically impossible (I kept waves between 0 and 30 m and wind between 0 and 75 m/s).
3. **Fill gaps** per station. Up to 72% of some columns were missing. Directions use circular interpolation, so 350° and 10° average to 0° instead of 180°.
4. **Explore** the data: distributions, correlations, and patterns by station and season.
5. **Build features:** values from 1 to 24 hours ago, rolling averages and extremes over 3 to 24 hours, how fast things are changing, and the hour and day of the year as sine and cosine.
6. **Train** on 2022 and 2023. I validated by time (train on earlier data, test on later data) and never with random splits. Neighbouring hours are almost identical, so a random split would leak the answer into training.
7. **Evaluate** on 2024.
8. **Extra analysis:** seasonal tests, a chi-squared test on when extreme waves happen, cross-validation across time periods and permutation feature importance.

![Wave height by month, season, hour and year](results/advanced/seasonal_patterns.png)

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python pipeline/1_download_buoy_data.py --csv
python pipeline/2_clean_buoy_data.py
python pipeline/3_impute_missing_data.py
python pipeline/4_exploratory_analysis.py
python pipeline/5_feature_engineering.py
python pipeline/6_train_model.py
python pipeline/7_evaluate_predictions.py
python pipeline/8_advanced_analysis.py
```

Run the scripts from the repo root. Step 1 downloads about 12 MB from NOAA, and the whole run took about 5 minutes on my PC. Later steps write large files into `data/` (see [data/README.md](data/README.md)). Charts and reports go to `results/`. On Windows, run `set PYTHONUTF8=1` first so the text reports keep their ² and ± signs.

## What broke and what I'd do next

- My first plan was to compare random forest and k-nearest neighbours too. With all the lag and rolling features the training data got too big to train them in the time I had, so I stayed with linear models.
- The model underestimates the biggest waves (above about 6 m). They're rare in the training data, and a straight line can't bend for them.
- The top features in the importance chart are short-term water temperature, not wind. I think water temperature mostly tells the model which station and season it's looking at, and that's worth checking before trusting the chart.
- Next I'd cut the feature set down so tree models fit, and use nearby stations together instead of treating each buoy on its own.

---

Python · pandas · scikit-learn · statsmodels · matplotlib · seaborn · CMPT 353, Summer 2025 · Data: [NOAA National Data Buoy Center](https://www.ndbc.noaa.gov/)

How AI was used: Claude helped me structure the code.

MIT License, see [LICENSE](LICENSE).
