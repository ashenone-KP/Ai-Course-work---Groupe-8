# M33174 spider coursework: GA and neural network

Group 8's spider coursework. Part 1 is a genetic algorithm (GA) (`ga-part1-python/`), which evolves walking gaits. Part 2 trains a multilayer neural network on those gaits, so the GA generates the data and the network becomes the controller, as the brief asks. The network is a multilayer perceptron written from scratch in numpy (forward pass, backpropagation, Adam and SGD, early stopping); PyTorch is used only to check it.

The GA's gaits become the network's training set: the input is `[sin phase, cos phase, speed]` and the output is the 24 joint angles, so given any speed the network produces a whole gait.

Each part is checked two ways. The GA scores its poses mainly on foot positions (how closely the feet follow its planned walking pattern, plus floor penetration and smoothness), and each of its gaits is then walked in Webots physics as a check (`measure_speeds`, saved as `data/ga_gaits/physics_check.txt`). The network is scored on how far its feet are from the GA's, a foot-position measure like the GA's own, and is then walked in the same physics next to the GA's gaits (`benchmark`).

```
ga-part1-python/        Part 1, the GA: ga.py (the GA: fitness, selection, crossover, mutation, elitism,
                        one search per frame), run_part1.py (walking pattern, checks, operator comparison,
                        plots; one gait), webots_mapping.py (the same GA on the Webots legs),
                        sweep_strides.py (the gait family for Part 2), and its own Webots world and
                        playback controller in "Webots GA/"
data/ga_gaits/          the GA's gaits (<name>.csv: 300 frames x 24 motor angles) + speeds.json (measured)
                        + physics_check.txt (each GA gait walked in Webots: the GA's validation in physics)
part2_nn/nn.py          the MLP: forward, MSE, hand-written backprop, SGD/Adam, early stopping, gradient check
part2_nn/measure_speeds.py  check each GA gait and walk it in Webots -> speeds.json, physics_check.txt
part2_nn/speed_data.py  the dataset: GA gaits -> (phase, speed) -> 24 angles; test/validation chosen automatically
part2_nn/train_speed.py experiments (leave-one-speed-out) + final model -> part2_nn/models/speed_model.npz
part2_nn/predict.py     the network as the controller: speed -> a whole gait (best_gait.csv)
part2_nn/benchmark.py   network gaits vs the GA's gaits: foot distance (cm), then walked in Webots; plus speeds the GA has no gait for
part2_nn/nn_plots.py    figures: loss curves, learning-rate sweep, experiments, predicted vs target, poses; joint_speeds.txt
part2_nn/compare_pytorch.py  the same network in PyTorch with the same weights and batches
part2_nn/kinematics.py  the Webots robot: motor names and limits, forward kinematics, pose plot
part2_nn/webots.py      save a gait; walk gaits headless in Webots and read back distance, sliding, tilt, heading
webots/                 the Webots world (spider.wbt), the SpiderOctopod proto (the GA's world uses it too), and two controllers:
                        gait_measure (walks a gait, prints what happened) and gait_player (plays one to watch)
outputs/nn_speed/       the network's results and figures (summary.txt, benchmark.txt, pytorch_comparison.txt, PNGs)
ga-part1-python/results/  the GA's results and figures (checks, metrics, operator comparison, fitness and pose
                        plots, fitness and foot error for all 300 frames in frame_errors.png, all 10 stride gaits and their Webots walk in stride_family/)
```

## How to run
Unzip the submission and run these from the folder that contains `Group 8 - Course Work/`. If you cloned or downloaded the repository from GitHub instead, its folder has a different name: `cd` into it and start from `cd ga-part1-python`. You need Python 3 with numpy and matplotlib. PyTorch is only needed for the comparisons, and Webots R2025a for anything that walks a gait (set `WEBOTS_EXE` if Webots isn't in its default install folder). The repository has everything Webots needs in `webots/`. The network uses only the GA's output gaits in `data/ga_gaits/`, none of the GA's code.

```bash
cd "Group 8 - Course Work/ga-part1-python"
pip install -r requirements.txt
python run_part1.py                        # Part 1: the GA's own run (stride 0.44): checks, plots, operator comparison -> results/
python sweep_strides.py                    # the GA at 10 strides (~1.5 min) -> results/stride_family/ (copy all but stride_0.52 and 0.56 to data/ga_gaits/)
cd ..
python -m part2_nn.nn                      # network self-check, including the gradient check
python -m part2_nn.measure_speeds          # (needs Webots) GA gaits: check them, walk them in Webots -> speeds + physics check
python -m part2_nn.speed_data              # dataset self-check
python -m part2_nn.kinematics              # forward kinematics checked against the robot model
python -m part2_nn.train_speed             # experiments + final model (~20 min on 16 cores)
python -m part2_nn.nn_plots                # figures -> outputs/nn_speed/
python -m part2_nn.benchmark               # (needs Webots) network vs GA gaits in Webots -> outputs/nn_speed/benchmark.txt
python -m part2_nn.predict 0.30            # a gait for any speed (m per cycle) -> outputs/nn_speed_0.300/
python -m part2_nn.compare_pytorch         # (needs PyTorch) the same network in PyTorch
```

## Graphs
Every graph is drawn by the code from its own results; the copies in the submission are the output of the last run, and rerunning the command overwrites them.

| Graph | Made by | Shows |
|---|---|---|
| `ga-part1-python/results/ga_evaluation.png` | `python run_part1.py` | best and average fitness over the generations of the first frame's search |
| `ga-part1-python/results/frame_errors.png` | `python run_part1.py` | fitness and foot error of every one of the gait's 300 frames |
| `ga-part1-python/results/operator_comparison.png` | `python run_part1.py` | full GA vs no mutation vs no crossover, 15 matched trials |
| `ga-part1-python/results/gait_pose.png` | `python run_part1.py` | a 3D pose of the spider, standing and swinging legs coloured |
| `outputs/nn_speed/loss_curves.png` | `python -m part2_nn.nn_plots` | training loss of the final network and validation loss of its 3 folds |
| `outputs/nn_speed/lr_sweep.png` | `python -m part2_nn.nn_plots` | error against learning rate, Adam and SGD + momentum |
| `outputs/nn_speed/experiments.png` | `python -m part2_nn.nn_plots` | error of every configuration tried (activation, layers, batch, L2) |
| `outputs/nn_speed/predicted_vs_target.png` | `python -m part2_nn.nn_plots` | network vs GA joint angles (and the blend baseline) at the unseen test speed |
| `outputs/nn_speed/poses.png` | `python -m part2_nn.nn_plots` | 3D spider poses, GA gait vs network output |
| `outputs/nn_speed/pytorch_comparison.png` | `python -m part2_nn.compare_pytorch` | loss curves of our numpy network and the same network in PyTorch |

`nn_plots` reads the saved model and `outputs/nn_speed/experiments.json`, so it redraws the network graphs in seconds without retraining; `train_speed` rewrites both first.

There are two Webots worlds, both using the robot in `webots/protos/`:
- `ga-part1-python/Webots GA/worlds/spider_ga.wbt` plays the GA's own gait (stride 0.44, written by `run_part1.py`) with its `ga_playback` controller.
- `webots/worlds/spider.wbt` plays the network's gaits (below).

To watch a network gait, open `webots/worlds/spider.wbt` in Webots. Its robot runs `gait_player` on `nn_speed_0.290`, a network gait at a speed the GA has no gait for (between its 0.277 and 0.310), played at the GA gaits' 4.8 s per cycle and started in its first pose (`start=pose`). Change `controllerArgs` to another folder in `outputs/` (after `python -m part2_nn.predict <speed>`), or to the path of any gait file, such as `["../../../data/ga_gaits/stride_0.44.csv" "4.8" "start=pose"]` for the GA's own gait.

## The GA's gaits
`data/ga_gaits/` holds the group's Part 1 output: 8 gaits from the GA, made by running it at several stride lengths (`ga-part1-python/sweep_strides.py`). `data/ga_gaits/cycle.json` says how they are played: 4.8 s per cycle, starting in the first pose.

The sweep makes 10 strides, from 0.24 to 0.60, and all 10 pass the main run's checks. Strides 0.52 and 0.56 were left out: they walk within 0.01 m per cycle of a neighbour (0.48 and 0.60), so they would give the network near-identical speeds with different targets. The 8 kept gaits walk from 0.151 to 0.336 m per cycle.

The final network is 3 -> 16 -> 16 -> 24 (tanh, Adam at 0.001). 16x16 and 128x128 scored within 2% of each other in model selection (0.271° and 0.268°), so `train_speed` keeps the smaller one (744 weights instead of 20,120). On the test speed it never saw it gets 0.23° RMSE; a straight-line blend of the two neighbouring GA gaits gets 0.18° (`outputs/nn_speed/summary.txt`): these gaits change almost linearly with stride, so a blend is hard to beat there. Scored the same way as the network on the three validation speeds (blending only each fold's training gaits), the blend averages 0.289° against the network's 0.271° (`outputs/nn_speed/baseline.txt`): the blend is better at two of the three speeds, and the network wins clearly at the third, where the neighbouring gaits are far apart (0.277 to 0.336 m per cycle). What the network adds is one controller for any phase and speed, including speeds the GA has no gait for. Its feet are 0.34 cm from the GA's on average, it walks 98% of the GA's distance in Webots (95% at the test speed), and between the GA's speeds it walks within -5% to 0% of the speed asked for (`benchmark`). Its joints also move more smoothly: peak joint speed 0.31-0.39 rad/s against the GA gaits' 1.28-1.59 rad/s (`outputs/nn_speed/joint_speeds.txt`), and its feet slide less.

To retrain on a new set of gaits:
1. Put the gaits in `data/ga_gaits/`, one `<name>.csv` per gait. Each file has a header row of the 24 motor names, then 300 rows of motor angles in radians, legs in the order L1 L2 L3 L4 R4 R3 R2 R1, each (hip, thigh, knee). Add a `cycle.json` if they are played differently from 2 s per cycle with a standing start. You need at least 6 gaits from one family at different speeds.
2. Run `python -m part2_nn.measure_speeds`. It checks each file and stops with a clear message if the format is wrong. It then walks each gait in Webots and saves the measured speeds, warning about gaits that fell, idle legs, or two gaits at nearly the same speed. Each speed is saved with a fingerprint of its gait's angles and of `cycle.json`, and the trained model keeps a fingerprint of the whole dataset, so editing a gait without re-measuring stops training and `benchmark` with a message instead of reusing an old speed.
3. Rerun everything from `train_speed` down. The test and validation speeds are chosen from the gaits present (`speed_data.choose_splits`), so nothing else needs editing.

## Reproducing the results
The GA uses fixed seeds and gives the same gaits on any machine with the same NumPy random streams: run on two different computers, `sweep_strides.py` and `run_part1.py` produced byte-identical gaits and operator comparisons. `requirements.txt` lists the tested versions (numpy 2.5.4, matplotlib 3.11.2); a much newer NumPy may change its random streams and so the gaits.

Webots physics is deterministic for a given version, so `measure_speeds` and `benchmark` repeat exactly with Webots R2025a. The trained network is committed (`part2_nn/models/speed_model.npz`), so `predict`, `benchmark`, `nn_plots` and `compare_pytorch` reproduce the numbers above without retraining.

Retraining with `train_speed` can differ in the last decimal places on another computer, because the maths library may add numbers in a different order and those differences grow over training. Model selection treats scores within 2% of the best as tied and keeps the smallest network, so a difference in the last decimal places does not change the choice (16x16 is 1.2% above the best, inside the 2% band). Timings depend on the machine and on how many threads the maths library uses, so the training times in `pytorch_comparison.txt` are not a fair speed comparison.

