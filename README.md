# Forecasting Time-to-Impact from Fall-Risk Models for Assistive Robotics

Code of the paper by **Martin Vogel** and **Tomohiro Shibata**, Kyushu Institute of Technology, accepted at the *2027 International Conference on Artificial Life and Robotics* (ICAROB 2027), session GS22.

**A fall alarm says that a fall has started. It does not say when the body will hit the ground.** An airbag only needs the alarm to be early enough. An exoskeleton that stiffens at contact, or a robot that must judge whether it can still intervene, also needs the time that is left. This work asks whether a model trained only to flag falls already carries that information.

![Three falls: true and forecast time to impact, with 90% intervals](figures/figure3_examples.png)

*Three falls chosen in advance by their error. The forecast follows the remaining time during most of the fall, but near the ground it stays at about 200 to 300 ms.*

## The idea

1. **A fall-risk model** reads 2D body pose from a camera: a directed graph network encodes each frame, a Mamba state-space model follows them in time (about 2.4 M parameters). It is trained with one binary target: *falling* or not.
2. **The model is frozen.** A linear probe (ridge regression) reads the time left before impact from its hidden state.
3. **The truth comes from a sensor, not from the labels.** The impact is the peak of the belt acceleration; the annotated "fallen" label starts a median of 0.9 s later.
4. **Simple rules are the real test.** The forecast is compared with a constant, the typical duration of a fall, a countdown from the alarm, and explicit body kinematics.

Everything is causal, and every subject is tested by a model that never saw them. We do not predict falls before they start.

## Main results

UP-Fall, 17 subjects, 254 staged falls, side camera, mean over three training seeds. Mean absolute error on the time to impact:

| | Whole fall | After the alarm, 200–600 ms left |
|---|---|---|
| Best constant (median) | 293 ms | 146 ms |
| Countdown from the alarm (optimised) | – | 168 ms |
| **Probe on the hidden state** | **172 ms** | **110 ms** |
| **Head on hidden state + kinematics** | – | **85 ms** |

- **Alarm**: at least 200 ms before impact in 86 % of the falls (87, 91 and 81 % for the three seeds), for a target of 5 false alarms per hour (observed: 4.3, 3.8 and 9.5).
- **Hidden state or kinematics?** Not significantly different overall. The hidden state is better 200 to 400 ms before impact, the kinematics in the last 200 ms. Using both lowers the error.

## What it cannot do yet

- **The 90 % intervals are too wide for precise timing**: about 570 ms after the alarm, 450 ms with the head.
- **In a simulated timed action, most actions still start too early.** 28.5 to 31 % start 250 to 350 ms before impact with a forecast, against 21 % with a fixed delay after the alarm.
- **Between 200 and 600 ms before impact, a well-chosen constant does as well as the probe** (128 against 130 ms).
- The falls are staged by young adults in one room. Nothing was tested with an exoskeleton or a robot.

## Using the code

The code expects a GPU. The commands are run from the root of the repository. Comments and messages are in French.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt        # mamba-ssm needs CUDA to build
```

1. **Data.** Download [UP-Fall](https://doi.org/10.3390/s19091988) from its authors: images of cameras 1 (side) and 2 (front), and the sensor CSV files. Nothing is redistributed here.
2. **Pose**: `python3 preprocessing/extract_upfall_keypoints.py` (YOLO26x-pose; weights from Ultralytics).
3. **Paired dataset**: `python3 preprocessing/build_upfall_paired.py --cameras 1,2 --T 15 --out data/upfall_T15`
4. **Training**, one of the four folds:
   ```bash
   python3 training/train.py --data_dir data/upfall_T15 --modality 2d --camera 1 --kpts_norm window \
       --target falling --test_subjects 2,4,15,16 --val_subjects 11 --seed 42
   ```
   The other folds (test / validation): 1,5,9,13 / 7; 3,6,10,14 / 12; 7,8,11,12,17 / 3. Seeds 43 and 44: `bash tools/run_train_seeds_cam1.sh`.
5. **Whole analysis for one seed**: `bash tools/run_chaine_graine.sh 42`
6. **Numbers of the paper**: `python3 results/intrafold/chiffres_papier_intrafold.py`. For each subject, every threshold, countdown, interval and delay is set on the *other* test subjects of the same fold. This script also checks itself against the logs of earlier runs, which are not included here, so it needs adapting to run elsewhere.

| Folder | Content |
|---|---|
| `flt/`, `models/`, `configs/` | data loading, choice of the subject in the image, the model and its settings |
| `preprocessing/`, `training/`, `evaluation/` | from the images to the alarms |
| `tools/` | forecasts, baselines, intervals, statistics, latency |
| `results/intrafold/` | final numbers and figure 3 |

Trained weights are not included. The full chain was run on the laboratory machine only.

## Citation

```bibtex
@inproceedings{vogel2027timetoimpact,
  author    = {Vogel, Martin and Shibata, Tomohiro},
  title     = {Forecasting Time-to-Impact from Fall-Risk Models for Assistive Robotics},
  booktitle = {Proc. 2027 Int. Conf. on Artificial Life and Robotics (ICAROB2027)},
  year      = {2027},
  note      = {GS22}
}
```

The fall-risk model comes from: M. Vogel and T. Shibata, *From Detection to Estimation: Continuous Fall Risk for Assistive Robotics*, RESTCON 2026, pp. 104–112.

## License

The code is released under the [MIT License](LICENSE). It does not cover the UP-Fall data nor the packages the code depends on. In particular, the pose extraction uses Ultralytics YOLO, which has its own license.
