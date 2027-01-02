@testset "55. merge_basis: a projection basis on an irregular region" begin
    _progress("55. merge_basis: a projection basis on an irregular region")

    # The rule, written out again from its description, with plain loops over the whole grid.
    function merge_ref(B, τ)
        k = isqrt(size(B, 2)); cols = Dict(j => [j] for j in 1:k^2 if sum(B[:, j]) > 0)
        weight(j) = sum(sum(B[:, l]) for l in cols[j])
        while length(cols) > 1
            j = argmin(weight, sort(collect(keys(cols))))
            weight(j) >= τ && break
            g = pop!(cols, j); best = nothing
            for i in sort(collect(keys(cols)))
                d2 = ((i - 1) ÷ k - (j - 1) ÷ k)^2 + ((i - 1) % k - (j - 1) % k)^2
                (best === nothing || (d2, weight(i)) < best[1]) && (best = ((d2, weight(i)), i))
            end
            append!(cols[best[2]], g)
        end
        return [sort(cols[j]) for j in sort(collect(keys(cols)))]
    end
    # Units on the triangle u + v ≤ 1, with the box's corners, as in testset 47h.
    rng = MersenneTwister(55_001); g = 24
    P = hcat(repeat(0:g-1, inner = g), repeat(0:g-1, outer = g)) .+ rand(rng, g^2, 2); P ./= g
    P = vcat(P[P[:, 1] .+ P[:, 2] .<= 1, :], [0.0 1.0; 1.0 0.0])
    n = size(P, 1); W = knn_weights(P, 6); x = randn(rng, n); X = reshape(x, :, 1)
    B = tensor_pspline(P[:, 1], P[:, 2]; k = 10).basis

    @testset "55a. the merged columns" begin
        for τ in (0.5, 3, 8, 30)
            m = merge_basis(B; min_units = τ)
            @test m.groups == merge_ref(B, τ)
            @test m.basis ≈ reduce(hcat, [sum(B[:, l] for l in gr) for gr in m.groups]) atol = 1e-12
            @test sum(m.basis, dims = 2) ≈ ones(n) atol = 1e-12          # still a partition of unity
            @test minimum(sum(m.basis, dims = 1)) >= τ
            @test sort(reduce(vcat, m.groups)) == findall(>(0), vec(sum(B, dims = 1)))
        end
        full = tensor_pspline(repeat(0:0.1:1, inner = 11), repeat(0:0.1:1, outer = 11); k = 4).basis
        same = merge_basis(full; min_units = 1)                          # nothing is light
        @test same.basis == full && same.groups == [[j] for j in 1:16]
        @test size(merge_basis(B; min_units = n - 1e-6).basis, 2) == 1   # everything in one column
        @test B == tensor_pspline(P[:, 1], P[:, 2]; k = 10).basis        # the input is not changed
    end

    @testset "55b. root_rho accepts the merged basis and refuses the original" begin
        m = merge_basis(B; min_units = 8).basis
        F = lu(sparse(I - 0.4 * W)); s = sin.(2π .* P[:, 1]); fit = m * (m \ s)
        draw(f) = F \ (0.5 .* x .+ f .+ 0.5 .* randn(rng, n))
        y = draw(s)
        @test_throws "merge_basis" root_rho(y, X, W; basis = B)
        # Dropping the empty columns is not enough. A unit at (1, 1) is alone in the corner's column, whatever the
        # random locations are (they differ between Julia versions), so its leverage is 1.
        P1 = vcat(P, [1.0 1.0]); W1 = knn_weights(P1, 6); X1 = vcat(X, [0.3;;]); y1 = vcat(y, 0.1)
        B1 = tensor_pspline(P1[:, 1], P1[:, 2]; k = 10).basis
        @test findall(>(0), B1[:, end]) == [n + 1]
        used = B1[:, vec(sum(B1, dims = 1)) .> 0]
        @test_throws ArgumentError root_rho(y1, X1, W1; basis = used)
        @test root_rho(y1, X1, W1; basis = merge_basis(B1; min_units = 8).basis).max_leverage < 0.9
        rs = [root_rho(draw(fit), X, W; basis = m) for _ in 1:30]
        @test all(r -> r.root_found && r.max_leverage < 0.5, rs)
        # sd ρ̂ is 0.083 here (validation/mc_merge_basis.jl, part 2), so 4 se of the mean is 0.06.
        @test abs(mean(r.rho for r in rs) - 0.4) < 0.06
        # The documented cost: with f outside the merged span, ρ̂ is biased upwards (mean 0.55).
        @test mean(root_rho(draw(s), X, W; basis = m).rho for _ in 1:30) > 0.46
    end

    @testset "55c. two real maps" begin
        # The numbers of columns left are those of research/trace_cfe/tc_surface_output.txt, computed by separate code.
        data = joinpath(@__DIR__, "..", "..", "notebooks", "data")
        for (f, k, τ, n0, left) in (("netherlands_districts_2021_centroids.csv", 16, 40, 3027, 48),
                                    ("portugal_parishes_centroids.csv", 12, 20, 2882, 54))
            ls = filter(!isempty, strip.(readlines(joinpath(data, f))))
            @test endswith(ls[1], ",x_m,y_m")                            # the last two fields; names may hold commas
            xy = [parse.(Float64, split(l, ',')[end-1:end]) ./ 1000 for l in ls[2:end]]
            Bm = tensor_pspline(first.(xy), last.(xy); k).basis
            m = merge_basis(Bm; min_units = τ)
            @test size(Bm, 1) == n0
            @test size(m.basis, 2) == left
            lev(A) = maximum(sum(abs2, Matrix(qr(A).Q)[:, 1:size(A, 2)], dims = 2))
            @test rank(Bm) < size(Bm, 2)
            @test rank(m.basis) == left && lev(m.basis) < 0.5
        end
    end

    @testset "55d. guards" begin
        @test_throws "not a k × k tensor grid" merge_basis(B[:, 1:99]; min_units = 5)
        @test_throws "non-negative" merge_basis(B .- 0.1; min_units = 5)
        @test_throws "non-negative" merge_basis(fill(NaN, 5, 4); min_units = 5)
        @test_throws "positive and finite" merge_basis(B; min_units = 0)
        @test_throws "total weight" merge_basis(B; min_units = n + 1)
        @test_throws UndefKeywordError merge_basis(B)
    end
end
