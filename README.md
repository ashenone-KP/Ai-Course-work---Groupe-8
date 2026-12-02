# M33174 spider coursework

Group 8 uses a genetic algorithm (GA) to generate spider gaits and a NumPy neural network (NN) to predict gaits at different speeds.

## Run the project

Run these commands from the `Group 8 - Course Work` folder, with Python 3 and Webots R2025a. The Webots commands look for Webots in `%LOCALAPPDATA%\Programs\Webots`; if yours is somewhere else, set `WEBOTS_EXE` first, for example `$env:WEBOTS_EXE = "C:\Program Files\Webots\msys64\mingw64\bin\webots.exe"`. `compare_pytorch` needs PyTorch installed separately.

```bash
python -m pip install -r ga-part1-python/requirements.txt
python ga-part1-python/run_part1.py           # Reference gait, GA checks and plots
python ga-part1-python/run_part1.py --sweep   # Ten strides in results/stride_family/
python -m part2_nn.measure_speeds --check     # CSV validation self-check
python -m part2_nn.kinematics                # Geometry self-check
# python -m part2_nn.measure_speeds           # Optional, needs Webots. Rewrites speeds.json; then run train_speed.
python -m part2_nn.speed_data                 # Dataset self-check
python -m part2_nn.nn                         # Network and gradient self-checks
# python -m part2_nn.train_speed              # Optional, about 20 min. Replaces the saved model and experiments.json.
python -m part2_nn.nn_plots                   # Redraw the NN plots and tables
python -m part2_nn.predict 0.30               # Network gait for 0.30 m/cycle (saved in outputs/nn_speed_0.300/)
python -m part2_nn.benchmark                  # Needs Webots (a few minutes). Walks the GA and NN gaits and writes benchmark.txt
python -m part2_nn.compare_pytorch             # Compare NumPy and PyTorch
```

The ZIP includes the trained model and experiment results, so prediction, plotting and the benchmark can run with the supplied data and without retraining.

## Watch the gaits

- **GA:** Open `ga-part1-python/Webots GA/worlds/spider_ga.wbt` in Webots and press Play.
- **NN:** Open `webots/worlds/spider.wbt` and press Play. The default plays `nn_speed_0.290`. Set the first `controllerArgs` value to the name of another prediction folder in `outputs/` to play that gait.

## Data and design

The sweep writes ten gaits. Eight are used for fitting and evaluation in `data/ga_gaits/`. The sweep preserves strides 0.52 and 0.56, whose measured speeds were too close to other gaits for the NN dataset.

For retraining with a different set of gaits, use at least six from the same family and set the test gait and the three validation gaits at the top of `part2_nn/speed_data.py`. Each CSV starts with the 24 motor names, followed by 300 rows of joint angles in radians. Leg order is L1, L2, L3, L4, R4, R3, R2, R1. Each leg uses hip, thigh and knee. Keep the playback period and starting pose in `data/ga_gaits/cycle.json`. After editing a gait CSV or playback settings, run `measure_speeds` and then `train_speed`, even if the filenames stayed the same.

- **Phase:** Sine and cosine keep the end and start of the walking cycle close together.
- **Validation:** Random-frame validation puts similar frames from the same speed in both splits. Holding out whole gaits tests whether the NN predicts an unseen speed.
- **Output scaling:** The joint-angle targets use a 10% scaling margin so a motor limit corresponds to a value inside tanh's output range. Predictions are converted back to radians and clipped to the motor limits.
- **Model choice:** The final model has layers of 3, 16, 16 and 24 units. It uses tanh, mean squared error and Adam at 0.001. Its 0.271° validation RMSE was within 2% of the larger model's 0.268°, so the 744-parameter network was selected.

## Figures and results

Run the commands below from the project root.

| Saved figure | Command | What it shows |
|---|---|---|
| `ga-part1-python/results/ga_evaluation.png` | `python ga-part1-python/run_part1.py` | Best and mean fitness during the first search |
| `ga-part1-python/results/frame_errors.png` | `python ga-part1-python/run_part1.py` | Final fitness and foot error across the gait |
| `ga-part1-python/results/operator_comparison.png` | `python ga-part1-python/run_part1.py` | Full GA versus runs without mutation or crossover |
| `ga-part1-python/results/gait_pose.png` | `python ga-part1-python/run_part1.py` | Spider pose with stance and swing legs |
| `outputs/nn_speed/loss_curves.png` | `python -m part2_nn.nn_plots` | Training loss and validation-fold loss |
| `outputs/nn_speed/lr_sweep.png` | `python -m part2_nn.nn_plots` | Error across learning rates |
| `outputs/nn_speed/experiments.png` | `python -m part2_nn.nn_plots` | Validation and held-out errors by configuration |
| `outputs/nn_speed/predicted_vs_target.png` | `python -m part2_nn.nn_plots` | Held-out joint angles for the GA, NN and blend |
| `outputs/nn_speed/poses.png` | `python -m part2_nn.nn_plots` | GA and NN poses at four phases |
| `outputs/nn_speed/pytorch_comparison.png` | `python -m part2_nn.compare_pytorch` | NumPy and PyTorch training curves |

- `baseline.txt`: averaged over the 3 validation gaits the network beats the blend (0.271° vs 0.289°), but only because of stride 0.48. The blend is better on 0.28, 0.36 and the test gait (0.183° vs 0.226°). See "What could be better".
- `benchmark.txt` shows the NN covered 98% of the GA's forward distance on average across eight gaits, seven used in training. It covered 95% on the held-out gait. At seven intermediate speeds, measured speed was within about 5% of the requested speed. Foot sliding was lower for the NN on all eight matched gaits.
- `joint_speeds.txt` reports peak commanded joint speed of 0.31-0.39 rad/s for the NN and 1.28-1.59 rad/s for the GA.

## What could be better

The network isn't better than the simple blend everywhere. On the validation gaits it wins on stride 0.48 (0.414° vs 0.494°) but loses on 0.28 (0.194° vs 0.175°) and 0.36 (0.204° vs 0.198°), and the blend is also better on the test gait (0.183° vs 0.226°). We think this is because the GA gaits change very smoothly from one speed to the next, so mixing the two nearest gaits is already very close, while the network has to fit all seven gaits with one small set of weights. All of these errors are under half a degree, and in Webots the network's gaits still walked 95-103% of the GA's distance with less foot sliding. In between the GA speeds the robot walked 0-5% slower than the speed we asked for, and outside the training speeds (0.151-0.336 m/cycle) the network is only guessing.

To improve it we would make more GA gaits so there are more speeds to learn from, train with several random seeds instead of one (which would also make the 2% tie rule more reliable), and use the benchmark results to correct the small speed error.

## Reproducing results

The GA uses fixed seeds, so it makes the same gaits every time (we used NumPy 2.5.4, Matplotlib 3.11.2 and Webots R2025a). The saved model in `part2_nn/models/speed_model.npz` gives exactly the included predictions. If you retrain, the numbers can come out very slightly different on another computer.
