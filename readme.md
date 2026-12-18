# Predictive maintenance for jet engines (NASA C-MAPSS FD001)

When should a jet engine come in for overhaul? I predict how many cycles each engine has left from its sensor data, then turn that into an overhaul rule and compare its cost with fixed schedules.

## Results

| Step | Result |
| --- | --- |
| Baseline (linear regression, 12 sensors) | Test RMSE 22.9 cycles |
| XGBoost, 30-cycle trend features, 14 sensors | Test RMSE 16.7 cycles |
| Overhaul when predicted RUL < 20 | 0 failures in 100 engines, 22 cycles wasted per engine |
| Against the best fixed schedule (every 120 cycles) | About 35% lower cost, 86 cycles wasted per engine |

Costs assume an unplanned failure costs 10 times a planned overhaul.

## Data

NASA C-MAPSS, subset FD001: 100 engines run to failure at one operating condition, with high-pressure compressor (HPC) wear as the fault. Download [CMAPSSData.zip](https://data.nasa.gov/docs/legacy/CMAPSSData.zip) and put `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` in `data/`.

Saxena, A., Goebel, K., Simon, D. and Eklund, N. (2008). *Damage propagation modeling for aircraft engine run-to-failure simulation*. International Conference on Prognostics and Health Management.

## Approach

1. **FMEA** of the HPC: fouling, tip erosion, tip clearance growth and foreign object damage, ranked by risk priority number (`reports/`).
2. **Explore** (`01_explore`): dropped 7 flat sensors and linked each trending sensor to the physics of compressor wear.
3. **Baseline** (`02_baseline`): linear regression with RUL capped at 125.
4. **Gradient boosting** (`03_gradient_boosting`): rolling means and slopes per sensor, then a window and sensor experiment chosen on validation engines.
5. **Maintenance decision** (`04_maintenance_decision`): out-of-fold predictions for all 100 engines, then predictive, fixed and run-to-failure rules compared on cost.

## Limits

The rule covers gradual wear only. Sudden damage gives no warning trend and still needs inspections. FD001 has one operating condition, so the other subsets would need per-condition normalisation.

## Run it

```
pip install -r requirements.txt
jupyter notebook
```
Then run the notebooks in order, 01 to 04.
