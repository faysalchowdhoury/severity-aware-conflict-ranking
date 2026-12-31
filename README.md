# severity-aware-conflict-ranking

Does ranking intersection locations by **potential collision severity** as well as TTC change
which locations come first? Tested on real vehicle trajectories from two signalised arterials.

Built on the TTC/PET engine from
[safety-ssam-conflict-diagrams](https://github.com/faysalchowdhoury/safety-ssam-conflict-diagrams),
copied into `src/ssam/`.

## Data

NGSIM [Vehicle Trajectories and Supporting Data](https://data.transportation.gov/d/8ect-6jqj)
(US DOT / FHWA, CC BY-SA 3.0): Lankershim Boulevard, Los Angeles, and Peachtree Street, Atlanta,
two recording periods each. `run.py` downloads the files; they are not redistributed here. The
derived tables and figures in this repository carry the same licence attribution.

**Analyse each recording period separately.** Vehicle IDs restart between periods, and the two
Peachtree periods have overlapping `Global_Time` values. Analysed together, vehicles from
different times of day appear on the road at once and produce conflicts that never happened.

## Score

`zone score = sum over conflicts of TTC weight x (Delta-V)^k`

- TTC weight: 1, +1 if TTC < 1.0 s, +1 more if TTC < 0.5 s. `k = 0` is this score alone.
- Delta-V: half the relative speed vector (equal masses, plastic impact), so speed and angle both count.
- Braking cases: both vehicles brake at 4 or 8 m/s2 for the whole TTC.
- `k` is a sensitivity parameter, not a fitted injury model.

Conflicts (TTC <= 1.5 s, PET <= 5 s where observed) within 250 ft of an intersection centre are
assigned to that intersection, then to a quadrant, stop-bar area or upstream zone. Pairs whose
headings differ by more than 150 degrees are removed (see Data quality).

## Results

2,585 conflicts (1,742 Lankershim, 843 Peachtree), position smoothing 5 frames:

| Scoring | Top zone changes | Top-5 zones shared with TTC only | Rank correlation | Top zone holds in bootstrap |
|---|---|---|---|---|
| TTC only | (baseline) | 5 | 1.00 | 100% |
| k=1, no braking | no | 3 | 0.96 | 91% |
| k=2, no braking | yes | 3 | 0.87 | 41% |
| k=4, no braking | yes | 2 | 0.66 | 34% |
| k=2, 4 m/s2 | yes | 2 | 0.79 | 48% |
| k=2, 8 m/s2 | yes | 2 | 0.75 | 65% |

- TTC only gives a stable first place. Squaring Delta-V moves it, but the new first place is
  much less certain.
- With `k >= 2` the first place also differs from TTC only at smoothing 0 and 11
  (`outputs/sensitivity.csv`). Which zone takes over depends on `k`, braking and smoothing.
- Median Delta-V: crossing 4.8 m/s (only 26 conflicts), lane-change 2.5 m/s, rear-end 1.8 m/s.

![Rank change](assets/fig4_severity_rank_change.png)

![Conflict diagrams](assets/fig1_conflict_diagram.png)

![TTC vs PET](assets/fig2_ttc_pet_distribution.png)

![Ranked locations and treatment estimate](assets/fig3_countermeasure_impact.png)

The treatment factors in the last figure are crash-reduction values applied to conflicts, a
step with no published equivalence. Treat them as screening placeholders.

## Data quality

- 152 pairs with headings more than 150 degrees apart were removed (40 Lankershim, 112 Peachtree).
  Many sit in lines between opposing lanes, which points to tracking or heading errors. The filter
  would also remove a real conflict at such an angle. With them put back, severity weighting still
  moves the first place (`outputs/sensitivity_with_head_on.csv`).
- About 2,000 encounters with already-overlapping footprints are excluded. NGSIM positions are
  noisy, and no conflict here was checked against video.
- Side streets were recorded only near each junction, so their conflicts are under-counted.

## Limitations

- No injury-risk curve: occupant age, belt use, impact side and vehicle mass are not modelled.
- The braking rule is crude (no reaction time, unchanged paths, leader also brakes). It is not
  the Extended Delta-V of Laureshyn et al. (2017).
- Short recording periods (about 15-17 minutes each); no crash data for validation.
- No pedestrians or cyclists.
- Zone names assume +y is north.

## Run

```bash
pip install -r requirements.txt
pytest tests
python run.py    # downloads about 2.5 million rows on first run; takes several minutes
```
