# Train a small neural network (1 input -> 6 tanh hidden units -> 1 linear output)
# to fit y = x^2 on [-1, 1], using Gradient Descent, Momentum and ADAM, then compare:
#   1. loss curves and the learned functions (learning rate 0.01, 2000 epochs)
#   2. how the final loss changes with the learning rate
#   3. which optimiser is ahead at different training budgets
#
# Run:  julia src/nn_optimisers.jl   (saves plots in output/)

using LinearAlgebra
using Plots
using Printf

const PARAMS = (:W1, :b1, :W2, :b2)

# ---------- network ----------

mutable struct Net
    W1::Matrix{Float64} # 6 x 1
    b1::Vector{Float64} # 6
    W2::Matrix{Float64} # 1 x 6
    b2::Vector{Float64} # 1
end

# Fixed starting weights so every optimiser starts from the same place
function start_net()
    W1 = reshape([-0.45, 0.35, -0.15, 0.55, -0.30, 0.20], 6, 1)
    b1 = [0.10, -0.10, 0.05, -0.05, 0.08, -0.08]
    W2 = reshape([0.30, -0.25, 0.20, -0.15, 0.10, 0.25], 1, 6)
    b2 = [0.20]
    return Net(W1, b1, W2, b2)
end

hidden(net, X) = tanh.(net.W1 * X .+ net.b1)
predict(net, X) = net.W2 * hidden(net, X) .+ net.b2
mse(net, X, Y) = sum((predict(net, X) .- Y) .^ 2) / length(Y)

# Gradient of the MSE with respect to each parameter (chain rule, output layer first)
function grads(net, X, Y)
    h = hidden(net, X)
    err = (2 / size(X, 2)) .* (net.W2 * h .+ net.b2 .- Y) # dLoss / dOutput
    d_hidden = (net.W2' * err) .* (1 .- h .^ 2) # back through tanh
    return Dict(
        :W1 => d_hidden * X',
        :b1 => vec(sum(d_hidden, dims=2)),
        :W2 => err * h',
        :b2 => vec(sum(err, dims=2)),
    )
end

# ---------- optimiser updates (gradients are not normalised) ----------

zeros_like(net) = Dict(k => zeros(size(getfield(net, k))) for k in PARAMS)

function gd_update!(net, g, state, lr)
    for k in PARAMS
        setfield!(net, k, getfield(net, k) - lr * g[k])
    end
end

function momentum_update!(net, g, state, lr; beta=0.9)
    for k in PARAMS
        state[:v][k] = beta * state[:v][k] - lr * g[k] # velocity
        setfield!(net, k, getfield(net, k) + state[:v][k])
    end
end

function adam_update!(net, g, state, lr; beta1=0.9, beta2=0.999, epsilon=1e-8)
    state[:t] += 1
    t = state[:t]
    for k in PARAMS
        state[:m][k] = beta1 * state[:m][k] + (1 - beta1) * g[k] # average gradient
        state[:s][k] = beta2 * state[:s][k] + (1 - beta2) * g[k] .^ 2 # average squared gradient
        m_hat = state[:m][k] / (1 - beta1^t) # bias correction
        s_hat = state[:s][k] / (1 - beta2^t)
        setfield!(net, k, getfield(net, k) - lr * m_hat ./ (sqrt.(s_hat) .+ epsilon))
    end
end

new_state(::typeof(gd_update!), net) = Dict{Symbol,Any}()
new_state(::typeof(momentum_update!), net) = Dict{Symbol,Any}(:v => zeros_like(net))
new_state(::typeof(adam_update!), net) = Dict{Symbol,Any}(:m => zeros_like(net), :s => zeros_like(net), :t => 0)

# losses[e] is the loss at the start of epoch e
function train(update!, X, Y; lr=0.01, epochs=2000)
    net = start_net()
    state = new_state(update!, net)
    losses = Float64[]
    for _ in 1:epochs
        push!(losses, mse(net, X, Y))
        update!(net, grads(net, X, Y), state, lr)
    end
    return net, losses
end

# ---------- data ----------

x_values = collect(range(-1.0, 1.0, length=41))
X = reshape(x_values, 1, :)
Y = reshape(x_values .^ 2, 1, :)

optimisers = [("Gradient Descent", gd_update!), ("Momentum", momentum_update!), ("ADAM", adam_update!)]
epochs = 2000
mkpath("output")

# ---------- 1. main comparison ----------

results = Dict(name => train(upd, X, Y, lr=0.01, epochs=epochs) for (name, upd) in optimisers)

println("Final losses (learning rate 0.01, 2000 epochs)")
for (name, _) in optimisers
    @printf("  %-17s %.8e\n", name, mse(results[name][1], X, Y))
end

p1 = plot(xlabel="Epoch", ylabel="MSE loss", yscale=:log10, title="Training loss")
for (name, _) in optimisers
    plot!(p1, 1:epochs, results[name][2], label=name, lw=2)
end
savefig(p1, "output/training_loss.png")

x_plot = collect(range(-1.0, 1.0, length=200))
p2 = plot(x_plot, x_plot .^ 2, label="True: y=x²", lw=3, xlabel="x", ylabel="y",
          title="Function learned by the neural network")
for (name, _) in optimisers
    plot!(p2, x_plot, vec(predict(results[name][1], reshape(x_plot, 1, :))), label=name, lw=2)
end
savefig(p2, "output/learned_function.png")

# ---------- 2. learning rate sensitivity ----------

learning_rates = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
final_loss = Dict(name => Float64[] for (name, _) in optimisers)

println("\nStarting loss: ", results["Gradient Descent"][2][1])
for lr in learning_rates
    println("Learning rate ", lr)
    for (name, upd) in optimisers
        net, _ = train(upd, X, Y, lr=lr, epochs=epochs)
        push!(final_loss[name], mse(net, X, Y))
        println("  ", rpad(name, 17), final_loss[name][end])
    end
end

p3 = plot(xlabel="learning rate", ylabel="final MSE loss", xscale=:log10, yscale=:log10,
          xticks=(learning_rates, learning_rates), legend=:outerright,
          title="final loss for each learning rate")
for (name, _) in optimisers
    plot!(p3, learning_rates, final_loss[name], label=name, lw=2) # NaN (diverged) points are not drawn
end
savefig(p3, "output/learning_rate_sensitivity.png")

# ---------- 3. training budget ----------
# Training for b epochs gives the same loss as the first b epochs of the 2000-epoch run.

loss_gd, loss_mom, loss_adam = results["Gradient Descent"][2], results["Momentum"][2], results["ADAM"][2]
budgets = [10, 25, 50, 100, 200, 500, 1000, 2000]

println("\nLoss at each training budget")
for b in budgets
    @printf("  epoch %4d   GD %.4g   Momentum %.4g   ADAM %.4g\n", b, loss_gd[b], loss_mom[b], loss_adam[b])
end

println("\nEpochs where the order is not ADAM < Momentum < GD")
for e in 1:epochs
    loss_mom[e] < loss_adam[e] && println("  epoch ", e, ": Momentum ahead of ADAM")
    loss_gd[e] < loss_adam[e] && println("  epoch ", e, ": GD ahead of ADAM")
    loss_gd[e] < loss_mom[e] && println("  epoch ", e, ": GD ahead of Momentum")
end

p4 = plot(xlabel="Epochs (training budget)", ylabel="MSE loss", xscale=:log10,
          xticks=(budgets, budgets), legend=:outerright, title="Loss at each training budget")
for (name, losses) in zip(first.(optimisers), (loss_gd, loss_mom, loss_adam))
    plot!(p4, budgets, losses[budgets], label=name, lw=2)
end
savefig(p4, "output/training_budget.png")
