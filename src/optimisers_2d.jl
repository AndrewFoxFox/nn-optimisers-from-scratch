# Gradient Descent, Momentum and ADAM on three 2D quadratics, to see how the shape
# of the function changes which one does best.
# Same start (-2, 0.15), learning rate 0.05 and 100 steps for all of them.
# Gradients are used as they are (not normalised).
#
# Run:  julia src/optimisers_2d.jl   (saves a contour plot per function in output/)

using LinearAlgebra
using Plots

gr()

# ---------- optimisers ----------

abstract type DescentMethod end

struct GradientDescent <: DescentMethod
    learning_rate
end

mutable struct Momentum <: DescentMethod
    learning_rate
    momentum_decay # beta
    momentum # current velocity
end

mutable struct Adam <: DescentMethod
    learning_rate
    decay_v # beta1
    decay_s # beta2
    epsilon
    counter # number of steps taken so far
    v # running average of the gradient
    s # running average of the squared gradient
end

Momentum(learning_rate, beta) = Momentum(learning_rate, beta, zeros(2))
Adam(learning_rate, beta1, beta2, epsilon) = Adam(learning_rate, beta1, beta2, epsilon, 0, zeros(2), zeros(2))

function step!(self::GradientDescent, df, current_point)
    learning_rate, gradient = self.learning_rate, df(current_point[1], current_point[2])
    return current_point - learning_rate * gradient
end

function step!(self::Momentum, df, current_point)
    learning_rate, momentum_decay = self.learning_rate, self.momentum_decay
    momentum, gradient = self.momentum, df(current_point[1], current_point[2])
    self.momentum = momentum_decay * momentum .- learning_rate * gradient
    return current_point .+ self.momentum
end

function step!(self::Adam, df, current_point)
    learning_rate, decay_v = self.learning_rate, self.decay_v
    decay_s, epsilon = self.decay_s, self.epsilon
    counter = self.counter
    s, v = self.s, self.v

    gradient = df(current_point[1], current_point[2])

    v[:] = decay_v * v .+ (1 - decay_v) * gradient
    s[:] = decay_s * s .+ (1 - decay_s) * gradient .* gradient

    self.counter = counter += 1
    v_hat = v ./ (1 - decay_v^counter) # bias correction
    s_hat = s ./ (1 - decay_s^counter)

    return current_point .- learning_rate * v_hat ./ (sqrt.(s_hat) .+ epsilon)
end

# take `steps` steps from `start` and keep every point so the path can be plotted
function trajectory(method, start, steps, df)
    points = [start]
    for _ in 1:steps
        push!(points, step!(method, df, points[end]))
    end
    return first.(points), last.(points)
end

# ---------- test functions ----------
# (name, f, gradient, x range for the plot, y range for the plot)

cases = [
    ("f1_stretched", (x, y) -> 0.01x^2 + 10y^2,
        (x, y) -> [0.02x, 20y],
        range(-2.5, 0.5, length=100), range(-0.3, 0.3, length=100)),
    ("f2_rotated", (x, y) -> 0.025(x + y)^2 + 5(x - y)^2,
        (x, y) -> [0.05(x + y) + 10(x - y), 0.05(x + y) - 10(x - y)],
        range(-2.5, 0.5, length=100), range(-2, 0.5, length=100)),
    ("f3_round", (x, y) -> 10x^2 + 10y^2,
        (x, y) -> [20x, 20y],
        range(-2.5, 2.5, length=100), range(-0.3, 0.3, length=100)),
]

start = [-2.0, 0.15]
steps = 100
mkpath("output")

for (name, f, df, xs, ys) in cases
    println("== ", name)
    methods = [
        (GradientDescent(0.05), "Gradient Descent", "red"),
        (Momentum(0.05, 0.9), "Momentum", "blue"),
        (Adam(0.05, 0.9, 0.999, 1e-8), "ADAM", "purple"),
    ]

    plt = contour(xs, ys, (x, y) -> f(x, y), cbar=false, color=:turbo, lw=1, title=name)

    for (method, label, colour) in methods
        px, py = trajectory(method, start, steps, df)
        plot!(plt, px, py, linecolor=colour, label=label, linewidth=2)
        println(rpad(label, 18), "final point = (", round(px[end], digits=4), ", ", round(py[end], digits=4),
                "), f = ", f(px[end], py[end]))
    end

    savefig(plt, joinpath("output", name * ".png"))
end
