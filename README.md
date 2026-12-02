# M33174 Spider Kinematics — Group 8

Part 1 uses a genetic algorithm (GA) to generate walking gaits for an eight-legged spider. Part 2 trains a NumPy neural network (NN) on those gaits to predict joint angles at a requested walking speed. Both parts can be played in Webots using the supplied spider model.

*We used AI to generate this README from our project files to help explain how to run the code and report the results accurately.*

## Run the project

Open a terminal in the project root, the folder containing this README. Use Python 3 and install the dependencies. For playback, speed measurement and the physics benchmark, use Webots R2025a. If the scripts cannot find Webots, set the `WEBOTS_EXE` environment variable to the full path of its executable.

```bash
python -m pip install -r ga-part1-python/requirements.txt
python ga-part1-python/run_part1.py          # Generate the reference GA gait and plots
python -m part2_nn.predict 0.30              # Export a gait at 0.30 metres per cycle
python -m part2_nn.nn_plots                  # Redraw the figures and tables from saved NN results
python -m part2_nn.benchmark                 # Run the Webots comparison
```

The saved model is `part2_nn/models/speed_model.npz` and the measured gaits are in `data/ga_gaits/`. The prediction command writes `outputs/nn_speed_0.300/best_gait.csv`. In the NN world, use `nn_speed_0.300` as the robot's first `controllerArgs` value to play it. The measured speeds range from about 0.151 to 0.336 m/cycle.

| Webots demo | World to open and play |
|---|---|
| Reference GA gait | `ga-part1-python/Webots GA/worlds/spider_ga.wbt` |
| Saved NN gait at 0.290 m/cycle | `webots/worlds/spider.wbt` |

Run these self-checks from the same folder to check the CSV input, kinematics, dataset and NumPy network.

```bash
python -m part2_nn.measure_speeds --check
python -m part2_nn.kinematics
python -m part2_nn.speed_data
python -m part2_nn.nn
```

## Part 1 — Genetic algorithm

Each chromosome holds 24 joint angles in radians. The leg order is L1, L2, L3, L4, R4, R3, R2, R1, with coxa, femur and tibia angles grouped for each leg. The GA searches for a pose at each of 300 frames. Fitness rewards tracking the foot targets and penalizes floor penetration and large changes from the previous pose.

`ga-part1-python/ga.py` contains the search and its settings. Most candidates start near the previous pose to promote continuity. The rest are sampled across the joint limits to retain variety. The GA uses two-candidate tournaments, single-point crossover at leg boundaries with a 65% probability, bounded joint mutation with an 8% probability per angle, and one elite. Crossover keeps the three angles that place each foot together. A final refinement reduces the jump from the last frame to the first.

The reference run passed all ten checks. Its largest joint change across the cycle join went from 2.051° to 0.337°. The full GA achieved higher final fitness than both reduced versions in all 15 matched trials across three poses and five seeds. The reduced versions disabled mutation or crossover. See `ga-part1-python/results/test_report.csv`, `gait_metrics.csv` and `operator_comparison.csv` in the same results folder.

## Part 2 — Neural network

The GA sweep produces ten stride lengths. Eight gaits are included in `data/ga_gaits/` for fitting and testing. Strides 0.52 and 0.56 were excluded from this dataset because their measured speeds were too close to neighboring gaits. Each training CSV contains the 24 Webots motor names and 300 rows of angles in radians. Webots measures each gait's forward distance over four cycles and records its speed in metres per cycle. `cycle.json` specifies a 4.8-second cycle starting in the first pose.

| Setting | Final model |
|---|---|
| Architecture | 3 inputs, two hidden layers of 16, 24 outputs |
| Inputs | Sine and cosine of phase, plus normalized measured speed |
| Outputs | 24 joint angles, scaled using the motor limits |
| Activations and loss | Tanh in the hidden and output layers, mean squared error |
| Training | NumPy backpropagation and mini-batch Adam at 0.001, batch size 64 |
| Final fit | 1,310 epochs on 2,100 frames from seven gaits |
| Held-out gait | `stride_0.40`, measured at 0.25175 m/cycle |

Sine and cosine give a continuous phase input at the cycle join. A 10% output scaling margin keeps the training values inside tanh's range. Predictions are converted back to radians and clipped to the motor limits. Three whole-gait validation folds test prediction at unseen speeds within the gait family. The final test gait stays separate from model selection. The 744-parameter model was selected because its validation RMSE of 0.271° was within 2% of the larger model's 0.268°.

The NN had lower mean validation RMSE than linear interpolation between neighboring gaits, **0.271° vs 0.289°**. Interpolation predicted the held-out angles more closely, **0.183° vs 0.226°**. In Webots, the NN covered **95%** of the GA's forward distance on the held-out gait and **98%** on average across eight gaits, seven of which were used for fitting. For seven intermediate requests, measured speed was within about 5% of the requested speed. See `outputs/nn_speed/baseline.txt` and `outputs/nn_speed/benchmark.txt`. A Webots run of the interpolation baseline at the held-out speed would extend the comparison from angle error to walking performance.

## Rebuild the training data and model

Use a working copy so the supplied evidence stays available for comparison.

1. Run `python ga-part1-python/run_part1.py --sweep`. The CSVs and timing metadata go to `ga-part1-python/results/stride_family/`.
2. To rebuild the same dataset, copy `cycle.json` and the eight stride CSVs for 0.24, 0.28, 0.32, 0.36, 0.40, 0.44, 0.48 and 0.60 into `data/ga_gaits/`. Run `python -m part2_nn.measure_speeds` to write `speeds.json` and `physics_check.txt`.
3. To retrain, run `python -m part2_nn.train_speed`. This is optional with the shipped dataset and took about 20 minutes in the reference setup. It replaces the saved model, `experiments.json` and `summary.txt`. Run measurement and training again if you change the gait angles or playback settings. The `--quick` option writes a separate model and results for testing the pipeline.
4. Rerun the NN commands in [Run the project](#run-the-project). Use `python -m part2_nn.predict 0.29` to regenerate the default Webots demo. For the library comparison, install PyTorch in the same Python environment and run `python -m part2_nn.compare_pytorch`. The comparison uses the same initial weights and batches. The saved results show matching gradients and final training loss.

## Figures

All commands run from the project root.

| Figure | Command | What it shows |
|---|---|---|
| `ga-part1-python/results/ga_evaluation.png` | `python ga-part1-python/run_part1.py` | Best and mean fitness by generation in the initial search |
| `ga-part1-python/results/gait_pose.png` | `python ga-part1-python/run_part1.py` | A 3D pose showing stance and swing legs |
| `ga-part1-python/results/frame_errors.png` | `python ga-part1-python/run_part1.py` | Final-pose fitness and foot tracking error across 300 frames |
| `ga-part1-python/results/operator_comparison.png` | `python ga-part1-python/run_part1.py` | Full GA, no mutation and no crossover |
| `outputs/nn_speed/loss_curves.png` | `python -m part2_nn.nn_plots` | Training loss and validation-fold loss |
| `outputs/nn_speed/lr_sweep.png` | `python -m part2_nn.nn_plots` | Validation error by learning rate |
| `outputs/nn_speed/experiments.png` | `python -m part2_nn.nn_plots` | Validation and test errors by configuration |
| `outputs/nn_speed/predicted_vs_target.png` | `python -m part2_nn.nn_plots` | Held-out joint angles for the GA target, NN and blend |
| `outputs/nn_speed/poses.png` | `python -m part2_nn.nn_plots` | GA and NN poses at four phases |
| `outputs/nn_speed/pytorch_comparison.png` | `python -m part2_nn.compare_pytorch` | NumPy and PyTorch training curves |

The GA uses fixed random seeds. Keep the model and measured dataset together when reproducing the saved results. Retraining can differ slightly with different numerical libraries. Include the group's agreed contribution sheet with the coursework submission.
