# Pipeline integrity risk screen

Which US onshore pipeline systems are most likely to have an integrity failure next year? This project answers that from public PHMSA data, then ranks every system on a 5 × 5 risk matrix the way a risk-based inspection programme would.

**Live tool:** https://chinwokem123-sketch.github.io/pipeline-integrity-risk/
**Memo (5 pages):** [Pipeline_Integrity_Memo.pdf](Pipeline_Integrity_Memo.pdf)

![Risk matrix and 2025 check](figures/fig_risk_matrix.png)

## What I found

- **Gas pipe wears out with age.** Pipe laid before 1940 has 0.32 integrity incidents per 1,000 mile-years. 1990s pipe has 0.03.
- **Liquid lines follow a bathtub curve.** Pipe laid in the 2010s fails about twice as often as 2000s pipe (0.43 vs 0.20).
- **Coating matters.** Bare gas pipe corrodes externally about 9 times faster than coated pipe (95% interval 4.3 to 17).
- **The model beats mileage, but history does most of the work.** In the test years 2020 to 2023, the model's top 10% of systems held 71.1% of next-year integrity incidents. Ranking by mileage alone gets 62.5%. A model given only size and past incidents does as well (71.5%). Pipe condition data on its own adds 5.6 points.
- **It holds up on unseen data.** For 2025, which it never saw, the model predicted 262 incidents and 264 were reported. Systems in its "very high" band had 0.87 incidents per 1,000 miles, against 0.31 to 0.39 in the other bands.

![Failure rate by decade installed](figures/fig_failure_by_decade.png)

## Method

| | |
|---|---|
| Unit | One operator, in one state, for one system type (hazardous liquid or gas transmission), in one year |
| Data | PHMSA incident flagged files, and annual reports for 2010 to 2025 |
| Target | Integrity incidents next year: corrosion, pipe or weld material failure, equipment failure |
| Features | Miles, miles by decade installed, bare and unprotected miles, diameter, HCA and class 3–4 exposure, in-line inspection miles, repairs, leaks, products carried, operator size, past incidents |
| Model | scikit-learn `HistGradientBoostingRegressor`, Poisson loss, incident rate per mile weighted by miles |
| Validation | Train on years up to 2019, test on 2020 to 2023. Bootstrap by operator. Out-of-time check on 2025 |
| Risk matrix | Likelihood = chance of at least one incident. Consequence = share of miles near high consequence areas |

## Limits

- The model ranks operator and state systems, not pipe segments. Segment and in-line inspection data are not public.
- All the data is self-reported by operators. Liquid incidents are reported from 5 gallons, a much lower threshold than for gas.
- Station equipment failures make up most liquid incidents and are only loosely linked to pipe features.
- The tool shows operators as shuffled labels, with mileage rounded. Because the source reports are public, systems can still be traced. The ranking is model output, not a judgment of any operator.

## Rerun it

1. Download three files from PHMSA:
   - the Pipeline Incident Flagged Files
   - Hazardous Liquid Annual Data, 2010 to present
   - Gas Transmission & Gathering Annual Data, 2010 to present
2. Unzip all three into one folder.
3. Install the requirements and run the script:

```
pip install -r requirements.txt
python pipeline_model.py --data /path/to/that/folder --out outputs
```

Loading the annual reports takes a few minutes. The script rebuilds every figure, table and number in the memo, and writes the tool's data to `outputs/app/risk_data.json`.

## Why this transfers beyond oil and gas

The same reasoning applies to fleet reliability work in defence:

- failures counted per mile, per flight hour or per operating hour
- bathtub and wear-out curves
- the effect of coatings and cathodic protection
- likelihood and consequence matrices of the MIL-STD-882E kind

The memo has a short section on this.

---
Chinweokem Richard Ahaneku · Data: US DOT PHMSA (public domain) · Code: MIT licence
