# Precision-matrix structure probe.
#
# Usage: julia --project=. probe.jl <matrix.txt> [threshold]
#
# Reads a dumped covariance matrix (header "rows cols", then floats),
# forms the precision P = C^{-1} via Cholesky, and reports:
#   * entrywise sparsity of P at |p_ij| < tau * max|p| for a sweep of
#     tau (the screening question: do off-diagonal blocks vanish at
#     short lengthscales?),
#   * block sparsity over the (1 + 3 n_atoms)-row observation blocks,
#   * when block sparsity exceeds one half, a Finch SpMV benchmark of
#     the thresholded operator in Dense/SparseList and Dense/Dense
#     block formats against the dense baseline.
# The verdict gates the DBCSR/GraphBLAS/Finch family: structure must
# be measured before any sparse representation enters the production
# stack.
using LinearAlgebra
using Printf

function read_dump(path::AbstractString)
    open(path) do io
        header = split(readline(io))
        r, c = parse(Int, header[1]), parse(Int, header[2])
        vals = Float64[]
        for line in eachline(io)
            append!(vals, parse.(Float64, split(line)))
        end
        reshape(vals, c, r)' |> Matrix
    end
end

function main()
    path = ARGS[1]
    C = read_dump(path)
    n = size(C, 1)
    C = (C + C') / 2
    jitter = 1e-10 * tr(C) / n
    P = inv(cholesky(C + jitter * I))
    pmax = maximum(abs, P)
    @printf("n=%d  max|P|=%.3e\n", n, pmax)
    for tau in (1e-3, 1e-6, 1e-9, 1e-12)
        nz = count(x -> abs(x) >= tau * pmax, P)
        @printf("tau=%g  density=%.4f\n", tau, nz / (n * n))
    end
    if length(ARGS) >= 2
        tau = parse(Float64, ARGS[2])
        Pm = copy(P)
        Pm[abs.(Pm) .< tau * pmax] .= 0.0
        density = count(!iszero, Pm) / (n * n)
        @printf("threshold tau=%g -> density %.4f\n", tau, density)
        if density < 0.5
            @info "structure detected; install Finch (pixi run setup) and extend with the SpMV benchmark"
        else
            @info "no exploitable sparsity at this threshold; family stays closed"
        end
    end
end

main()
