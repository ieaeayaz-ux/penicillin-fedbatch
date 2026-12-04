# Penicillin fed-batch: batch diagnosis and a calibrated kinetic model

Analysis of 100 batches from **IndPenSim**, a validated simulation of an industrial 100 m³ *Penicillium chrysogenum* fed-batch process (Goldrick et al., 2015; 2019). The data are simulated, not plant records; the simulator was built and validated on historical data from an industrial penicillin process.

The project answers three questions:

1. **Why do some batches fail?** Sugar accumulates and production stops after about 150 h. In 22 of 25 failed batches the precursor PAA builds up first.
2. **Can a small mechanistic model describe the good batches?** Yes. A four-parameter model calibrated on 21 batches predicts 9 unseen batches with median R² 0.93, and a residual analysis locates its 10 % under-prediction.
3. **What limits feeding more sugar?** Within ±40 % feed, the model predicts penicillin in proportion to sugar. The binding constraint is broth volume, not oxygen transfer.

## Data

[IndPenSim dataset, Mendeley Data](https://data.mendeley.com/datasets/pdnjz7zz5x/2): 100 batches, 113,935 rows, 39 process variables and 2,200 Raman wavelengths. The data are not in this repository (2.6 GB); download the dataset and place the CSV in `data/`.

| Batches | Control strategy | n |
|---|---|---|
| 1–30 | Fixed recipe | 30 |
| 31–60 | Operator controlled | 30 |
| 61–90 | Raman-based (PAT) control of the sugar feed | 30 |
| 91–100 | Process faults | 10 |

Two data issues were found and handled:
- Batches are split where time resets, and the split matches the batch numbers in the file (0 mismatches).
- One header, "0 - No Raman spec, 1-Raman spec recorded, 2-PAT control", was split at its commas, so from column 33 onward each column name sits two places to the right of its data. The correct mapping is in `step3_groups_and_figures.py`.

## 1. Batch performance

![Penicillin by control strategy](figures/fig1_penicillin_by_group.png)
![Penicillin per batch](figures/fig2_penicillin_mass_per_batch.png)

| Group | Median penicillin per batch | Std | kg penicillin per m³ sugar feed |
|---|---|---|---|
| Recipe | 2,187 kg | 699 kg | 108 |
| Operator | 1,597 kg | 691 kg | 93 |
| Raman control | 2,323 kg | 163 kg | 134 |
| Fault | 833 kg | 895 kg | 66 |

Raman control mainly removes failed batches. Its median is only 6 % above the recipe, but its spread is four times smaller and it converts sugar 23 % more efficiently.

## 2. Why recipe and operator batches fail

![High vs low batches](figures/fig3_high_vs_low_batches.png)

Recipe and operator batches were split into high (>2,000 kg, n = 30) and low (<1,500 kg, n = 25).

| After 100 h | High | Low | Raman control |
|---|---|---|---|
| Sugar S (g/L) | 0.2 | 15.6 | 0.001 |
| Penicillin peak | 217 h | 154 h | 222 h |
| Lost after the peak | 82 kg | 707 kg | 37 kg |

In low batches, sugar accumulates although less is fed, uptake and oxygen demand fall, and about 40 % of the peak penicillin is lost to hydrolysis and dilution.

**What comes first?** In 22 of 25 low batches, offline PAA passes 2,000 before sugar starts to accumulate (mean 141 h vs 152 h) and before penicillin peaks. Fifteen recipe batches received identical PAA and sugar feeds yet ended between 700 and 2,743 kg, so the difference is how fast the cells use PAA, not how much is fed. This points to a feedback loop: production slows, PAA accumulates and inhibits the cells, sugar uptake stops. Caveats: PAA is sampled about every 12 h, so "first" means about one sample earlier; the PAA and NH₃ values (thousands) do not match their g/L label and are only compared between batches; and this is a correlation in simulated data, not a proof.

## 3. Kinetic model

States: biomass X, sugar S and penicillin P. Sugar feed, oil feed, volume, dumped broth and dissolved oxygen are taken from each batch.

$$\mu = \mu_{\max}\,\frac{S}{K_S + S}\,\frac{C_O}{K_O + C_O} \qquad q_P = q_{P,\max}\,\frac{S}{K_P + S + S^2/K_I}$$

$$\frac{dX}{dt} = \mu X - D X \qquad \frac{dP}{dt} = q_P X - k_h P - D P$$

$$\frac{dS}{dt} = -\left(\frac{\mu}{Y_{X/S}} + \frac{q_P}{Y_{P/S}} + m_S\right) X + \frac{F_s S_f}{V} - D S \qquad \mathrm{OUR} = \left(\frac{\mu}{Y_{X/O}} + \frac{q_P}{Y_{P/O}} + m_O\right) X$$

with the dilution rate $D = (dV/dt + F_{\mathrm{removed}})/V$. Fixed values are in `src/config.py`.

**Hydrolysis from the data.** After the peak in failed batches, sugar is high, so the Haldane term makes $q_P \approx 0$ and $k_h = -d\ln P/dt - D$. Median over 1,714 hours: **k_h = 0.0026 h⁻¹** (IQR 0.0025–0.0026).

**Calibration.** μmax, q_P,max, Y_X/S and Y_X/O were fitted on 21 Raman-control batches and tested on the other 9 (random split, seed 42). Raman batches were used because they never collapse; the PAA-driven failure is outside the model.

| Parameter | Pooled fit | Per-batch spread (21 single-batch fits) |
|---|---|---|
| q_P,max | 0.0116 g/(g·h) | CV 6 % |
| Y_X/S (apparent) | 1.32 g/g | CV 9 % |
| Y_X/O | 1.14 g/g | CV 30 % |
| μmax | 0.17 h⁻¹ | at the upper bound in 8 of 21 batches |

- **Uncertainty is per batch.** Jacobian intervals were rejected: with about 4,000 autocorrelated hourly residuals they came out at ±0.1 %.
- **μmax is not identifiable on its own.** Sugar stays far below K_S, so μ ≈ (μmax/K_S)·S and a single batch only determines the ratio.
- **Y_X/S = 1.32 is an apparent yield.** IndPenSim also feeds about 6,000 L of oil per batch. On a degree-of-reduction basis (triolein vs glucose, 2.71 g glucose per g oil), oil adds about 1.45 times the sugar's carbon, so the true yield is about 1.32 / 2.45 ≈ **0.54 g/g**. Adding the oil directly to S was tested and rejected: it raised S in the Haldane term, μmax hit its bound and test R² fell to 0.86.

![Test batches](figures/fig4_test_batches.png)
![Final titre](figures/fig5_final_titre.png)

| Set | n | Median R² (P) | Mean error, final penicillin |
|---|---|---|---|
| Calibration | 21 | 0.93 | −9.6 % |
| Test | 9 | 0.93 | −10.4 % |
| High recipe/operator | 30 | 0.90 | −9.0 % |
| Low recipe/operator | 25 | 0.68 | +114 % |
| Fault | 10 | −1.15 | +224 % |

Test and calibration scores match, so the model is not overfitted. It transfers to recipe and operator batches with a different feeding policy. It over-predicts failed and fault batches by design: the gap is the product lost to mechanisms it does not contain.

## 4. Where the 10 % under-prediction comes from

![Bias diagnosis](figures/fig6_bias_diagnosis.png)

- The whole gap forms between 50 and 100 h (−0.1 → −2.3 g/L) and then stays at about −3.3 g/L.
- The specific production rate implied by the data falls from about 0.015 to 0.010 g/(g·h) between 50 and 125 h while sugar stays nearly constant (below 0.005 g/L in 5,829 of 5,840 hours). A constant q_P,max with sugar-only Haldane kinetics cannot follow this, consistent with the declining productivity of ageing hyphae that IndPenSim simulates and this model omits.
- Early biomass is over-predicted (+1.4 g/L, 0–50 h), consistent with an apparent yield set by the later sugar-plus-oil phase.
- Because sugar almost never exceeds 0.005 g/L under Raman control, these batches cannot test the shape of the Haldane curve (K_P, K_I).

## 5. Feed experiments and the oxygen limit

The calibrated model was run on all 30 Raman batches with the sugar feed scaled from −20 % to +40 %, and with the same total sugar shifted before or after 120 h. Volume and dilution are recalculated for each feed.

To test oxygen transfer, kLa was calculated from the data for every hour, $k_La = \mathrm{OUR}/(C^* - C_O)$. C* was taken as the highest DO in the first 5 h, and the per-batch median kLa is 330–820 h⁻¹. DO then became a fourth model state:

$$\frac{dC_O}{dt} = k_La\,(C^* - C_O) - \mathrm{OUR} - D\,C_O$$

On the measured feed, the model reproduces DO with an RMSE of 0.85 mg/L.

![Oxygen limit](figures/fig8_oxygen_limit.png)

| Feed | Change in penicillin | Lowest DO (mg/L) | Max volume (m³) |
|---|---|---|---|
| −20 % | −20.9 % | 8.1 | 93.7 |
| Measured | 0 | 6.6 | 95.6 |
| +20 % | +21.0 % | 5.2 | 97.4 |
| +40 % | +42.4 % | 3.7 | 99.3 |

- **Volume, not oxygen, is the binding constraint.** Even at +40 %, DO stays above the lowest value the real batches reached (2.7 mg/L), and volume reaches 99.3 of 100 m³.
- **This replaces an earlier, wrong conclusion.** Step 8 used OUR thresholds and suggested oxygen would limit. Those thresholds reflected how the batches happened to run, not what the vessel can transfer (`figures/fig7_feed_experiments.png`).
- **Front-loading (−18 %) vs back-loading (+1 %) is not a recommendation.** The model omits the higher productivity of young hyphae (section 4), which biases it against early feeding.

## Limitations

- Simulated data; every feed result is a model prediction. The direct test would be running IndPenSim itself at +20 % feed.
- PAA, oil uptake and hyphal ageing are not modelled; the model is not intended for failed batches.
- kLa keeps the measured profile. The viscosity rise from extra biomass (28 → 69 cP over a batch) would lower kLa, so the real oxygen headroom is smaller.
- K_S, K_O, K_P, K_I, Y_P/S, Y_P/O, m_S, m_O and the feed sugar concentration (600 g/L) are fixed assumptions. DO never fell low enough to fit K_O, and the oxygen conclusion depends on it.
- The OUR column is labelled g/min but is used as g/(L·h). The fitted oxygen yield (1.14 g/g) and the kLa values support this, but the unit is not documented.

## Run it

```
pip install -r requirements.txt
python step1_inspect_data.py          # find the CSV, split batches
python step2_extract_and_label.py     # process columns -> data/process.pkl, label check
python step3_groups_and_figures.py    # fix the shifted labels, fault onsets, fig 1-2
python step4_why_batches_fail.py      # high vs low batches, fig 3
python step5_cause_or_effect.py       # PAA vs sugar timing
python step6_calibrate_model.py       # k_h, calibration, test, fig 4-5 (5-20 min, uses all cores but one)
python step7_diagnose_bias.py         # residual analysis, fig 6
python step8_feed_experiments.py      # feed scenarios, fig 7
python step9_oxygen_limit.py          # kLa, DO as a state, fig 8
```

The model is in `src/model.py`, with parameters and the calibration split in `src/config.py`. All tables are written to `results/`.

## References

- Goldrick, S., Ştefan, A., Lovett, D., Montague, G., Lennox, B. (2015). The development of an industrial-scale fed-batch fermentation simulation. *Journal of Biotechnology* 193, 70–82. https://doi.org/10.1016/j.jbiotec.2014.10.029
- Goldrick, S., Duran-Villalobos, C. A., Jankauskas, K., Lovett, D., Farid, S. S., Lennox, B. (2019). Modern day monitoring and control challenges outlined on an industrial-scale benchmark fermentation process. *Computers & Chemical Engineering* 130, 106471. https://doi.org/10.1016/j.compchemeng.2019.05.037
- Bajpai, R. K., Reuss, M. (1980). A mechanistic model for penicillin production. *Journal of Chemical Technology and Biotechnology* 30, 332–344. https://doi.org/10.1002/jctb.503300140
- Birol, G., Ündey, C., Çınar, A. (2002). A modular simulation package for fed-batch fermentation: penicillin production. *Computers & Chemical Engineering* 26, 1553–1565.
