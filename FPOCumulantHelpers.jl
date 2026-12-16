using LinearAlgebra, Statistics, MarkovChainHammer


# Stationary π of the generator Q
# L is N × T, row = one chain, column = time, entry = Markov-state label in 1:k
# Q is the posterior-mean generator of all chains pooled, i.e. with an uninformative prior
function stationary_fpo(L, k, dt)
    chains = [L[n, :] for n in axes(L, 1)]
    Q = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do     # silence "no data for state" warnings
        mean(BayesianGenerator(chains, uninformative_prior(k); dt=dt))
    end
    lam, V = eigen(Q)

    # check if the zero eigenvalue is unique
    count(abs.(lam) .<= max(1e-10, 1e-8 * maximum(abs.(lam)))) == 1 || error("non-unique stationary state")
    pst = real.(V[:, argmin(abs.(lam))])      # corresponding eigenvector
    pst ./= sum(pst)                          # normalise to sum 1
    @assert minimum(pst) >= -1e-8 && norm(Q * pst) < 1e-5
    pst
end

# Local cumulants κ1, κ2, κ3 at every cell from the pooled stationary state
# L: N × T state labels, c: state values of ONE velocity component w/ length k, pst: pooled π.
function local_cum(L, c, pst)
    counts = zeros(Int, length(pst))
    for s in L; counts[s] += 1; end           # visits to state i over all cells and times
    W = (pst ./ counts)[L]                    # weight of each visit to state i at each cell
    Z = sum(W; dims=2)                        # total weight at each cell
    # weighted time average of c^r at each cell w/ local moments m1, m2, m3
    m1, m2, m3 = (sum(W .* c[L] .^ r; dims=2) ./ Z for r in 1:3)
    hcat(m1, m2 .- m1 .^ 2, m3 .- 3 .* m1 .* m2 .+ 2 .* m1 .^ 3)
end

# FPO mass per velocity bin over the whole field
# V: state values, one row per cell (or a single row if all cells share the states), one column per state.
# V[i, j] carries weight pst[j] / (number of rows) and contributes to the bin corresponding to its value.
function field_mass(V, pst, edges)
    B = length(edges) - 1
    m = zeros(B)
    for j in axes(V, 2), i in axes(V, 1)
        m[clamp(searchsortedlast(edges, V[i, j]), 1, B)] += pst[j] / size(V, 1)   # clamp: extremes go to the end bins
    end
    m
end