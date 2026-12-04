# Neural network optimisers from scratch (Julia)

I wrote Gradient Descent, Momentum and ADAM by hand in Julia and compared them, first on simple 2D functions and then on training a small neural network.

## What it does

### Part 1: optimisers on 2D functions

All three optimisers start at (-2, 0.15) with learning rate 0.05 and take 100 steps on three quadratics with a minimum of 0 at (0, 0):

- **f₁ = 0.01x² + 10y²**: very steep in y and very flat in x
- **f₂ = 0.025(x + y)² + 5(x − y)²**: a long narrow valley at 45°
- **f₃ = 10x² + 10y²**: perfectly round

Final value of the function after 100 steps (lower is better):

| Function | Gradient Descent | Momentum | ADAM |
|---|---|---|---|
| f₁ (stretched) | 0.0327 | 0.0054 | **5.4 × 10⁻⁶** |
| f₂ (rotated) | 0.0314 | **4.3 × 10⁻⁵** | 0.0781 |
| f₃ (round) | **0** | 7.3 × 10⁻⁵ | 0.0012 |

Each optimiser wins on a different function:

- **ADAM** wins on f₁ because it gives x and y their own step size, so the flat x direction still gets big steps.
- **Momentum** wins on f₂ because it builds up speed along the valley.
- **Plain gradient descent** wins on f₃ because with this learning rate one step lands exactly on the minimum.

### Part 2: training a neural network

A network with 1 input, 6 tanh hidden units and 1 linear output learns y = x² on [-1, 1] (41 points, MSE loss). The forward pass, backpropagation and all three optimiser updates are written by hand, with no ML libraries. Every optimiser starts from the same weights and trains for 2000 epochs at learning rate 0.01.

| Optimiser | Final MSE loss |
|---|---|
| Gradient Descent | 0.0972 |
| Momentum | 0.0021 |
| **ADAM** | **0.0000142** |

The starting loss is 0.140, so after 2000 epochs gradient descent has barely moved. It still predicts an almost flat line.

**Learning rate sensitivity** (final loss after 2000 epochs):

| Learning rate | GD | Momentum | ADAM |
|---|---|---|---|
| 0.001 | 0.102 | 0.0972 | 0.00059 |
| 0.01 | 0.0972 | 0.0021 | 0.000014 |
| 0.1 | 0.0020 | 0.000024 | 0.000040 |
| 0.3 | 0.00041 | **0.0000098** | 0.000035 |
| 1.0 | 0.378 | diverges | 0.0096 |
| 3.0 | diverges | diverges | 0.0978 |

- ADAM gives a good result across the widest range of learning rates.
- With a tuned learning rate (0.3), Momentum gets the lowest loss of all.

**Training budget:** ADAM is ahead at almost every epoch. The exception is a short stretch around epochs 31–36, where Momentum briefly takes the lead before ADAM pulls away.

## Graphs

**Function learned by each optimiser** compared with the true y = x²:

![Learned functions](figures/learned_function.png)

**Final loss compared with learning rate.** Lines stop where the optimiser diverged:

![Learning rate sensitivity](figures/learning_rate_sensitivity.png)

**Paths on the rotated valley f₂.** Momentum zig-zags but gets to the minimum, while gradient descent and ADAM stall partway along the valley:

![Trajectories on f2](figures/rotated_quadratic_trajectories.png)

## How the code is organised

```
src/
  optimisers_2d.jl   GD, Momentum and ADAM on the three 2D functions + contour plots
  nn_optimisers.jl   the neural network, backprop, the three optimiser updates and the experiments
figures/             the graphs used in this README
```

## Setup and running

You need [Julia](https://julialang.org/downloads/) (I used 1.13) and the Plots package:

```bash
julia -e 'using Pkg; Pkg.add("Plots")'
```

Then, from the repo folder:

```bash
julia src/optimisers_2d.jl   # prints final points/values, saves contour plots to output/
julia src/nn_optimisers.jl   # prints losses for every experiment, saves plots to output/
```

## What I learned

- **No optimiser is best everywhere.** Which one wins depends on the shape of the function: ADAM suits directions with very different steepness, Momentum suits long valleys, and on a round bowl plain GD is already perfect.
- **ADAM's per-parameter step size is what makes it robust.** It is why ADAM worked across the widest range of learning rates, and why it struggled when the valley was rotated away from the axes.
- **The learning rate matters as much as the optimiser.** Momentum went from one of the worst to the best just by raising the learning rate, and too high a rate made both GD and Momentum blow up.
- **"Best after 2000 epochs" is not the same as "best early on".** The ranking briefly changed during training.
- **Writing backprop and the updates by hand** made it clear that backprop only gives you the gradient. The optimiser is a separate step that decides what to do with it.
