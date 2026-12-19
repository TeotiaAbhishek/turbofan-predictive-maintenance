# Predictive maintenance for jet engines

When should a jet engine come in for overhaul? Too early wastes good engine life. Too late risks a failure in service, which costs far more.

In this project I use NASA's C-MAPSS turbofan data to predict how many cycles each engine has left, then turn that prediction into an overhaul rule. I compare its cost with fixed-interval schedules.

## Results

| Step | Result |
| --- | --- |
| Baseline, linear regression | Test RMSE 22.9 cycles |
| XGBoost with 30-cycle trend features, tuned with grouped CV | Test RMSE 16.0 cycles |
| Overhaul when predicted RUL drops below 20 | No failures in 100 engines, 22 cycles of life wasted per engine |
| Best fixed schedule, every 120 cycles | 86 cycles wasted per engine, about 35% higher cost |

The cost figures assume an unplanned failure costs 10 times as much as a planned overhaul.

![Cost of each overhaul threshold](reports/threshold_cost.png)

## The data

I used subset FD001: 100 training engines run until they fail, and 100 test engines that stop at some point before failure. There's one operating condition and one fault, which is wear in the high-pressure compressor (HPC). Each engine has 21 sensor readings per cycle.

To run the notebooks, download [CMAPSSData.zip](https://data.nasa.gov/docs/legacy/CMAPSSData.zip) and put `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` in a `data/` folder.

Source: Saxena, A., Goebel, K., Simon, D. and Eklund, N. (2008). *Damage propagation modeling for aircraft engine run-to-failure simulation*. International Conference on Prognostics and Health Management.

## How I approached it

### 1. Failure modes first

Before looking at the data, I did a simple FMEA on the HPC to work out which kinds of wear matter most.

| Failure mode | RPN |
| --- | --- |
| Fouling (dirt build-up on blades) | 168 |
| Foreign object damage | 144 |
| Blade tip erosion | 126 |
| Tip clearance growth | 126 |

Fouling, erosion and clearance growth all build up slowly, so they should show up as trends in the sensors. Foreign object damage is sudden, and no trend model will catch it.

### 2. Exploring the sensors (`01_explore`)

Seven sensors stay flat for the whole of FD001, so I dropped them. The other 14 drift as the engine wears. As the compressor loses efficiency, outlet temperature (T30) rises and the control system spins the shafts faster to keep up thrust.

![Sensor trends for 10 engines](reports/sensor_trends.png)

### 3. Baseline (`02_baseline`)

Linear regression on 12 sensors, with RUL capped at 125 cycles. Early in an engine's life the sensors look the same whatever the true RUL is, so the cap stops the model chasing numbers it can't see. Test RMSE was 22.9 cycles.

### 4. Gradient boosting (`03_gradient_boosting`)

I added a 30-cycle rolling mean and slope for each sensor, then compared LightGBM and XGBoost on 20 held-out engines. XGBoost did slightly better, so I tuned it with 5-fold cross-validation split by engine. No engine is ever in both the training and validation folds. Test RMSE came down to 16.0 cycles.

Both models lean most on the 30-cycle average of T30. That makes sense: a worn compressor heats the air more for the same pressure rise.

![Predicted against actual RUL](reports/pred_vs_actual.png)

### 5. The maintenance decision (`04_maintenance_decision`)

A good RMSE doesn't tell an operator when to bring an engine in. So I made out-of-fold predictions for every cycle of all 100 training engines and tested three kinds of rule:

- overhaul when predicted RUL drops below a threshold
- overhaul every engine at a fixed cycle count
- never overhaul, and let every engine fail

Below 10 cycles was cheapest, but at below 5 ten engines failed, and that's too close for a model that's usually off by about 16 cycles. I chose below 20. It costs about 6% more than below 10 and leaves a 20-cycle buffer.

## Limits

- The 10:1 cost ratio is my assumption. A real operator would use its own numbers.
- The XGBoost settings were tuned on the same folds used for the maintenance rule, so the costs may be a little optimistic.
- Only gradual wear is covered. Sudden damage like a bird strike still needs inspections.
- FD001 has one operating condition. The other subsets would need the sensors normalised for each flight condition first.

## Running it

```
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in order, 01 to 04.
