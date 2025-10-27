# 1. Import packages
using LinearAlgebra
using BenchmarkTools
using Random

# Set a seed for reproducible results
Random.seed!(42)

# --- VARIANT DEFINITIONS ---

# Variant 1: The original code from the problem
function wastutdas!(A, B)
    m, n = size(B)
    for i = n:-1:1
        for j = m:-1:1
            B[j, i] /= A[j, j]
            for k = 1:j-1
                B[k, i] -= B[j, i] * A[k, j]
            end
        end
    end
    return B
end

# Variant 2: "Middle Ground" (k-loop vectorized)
# Replaces the inner-most loop with a broadcasting vector operation
function vectorized_k_loop!(A, B)
    m, n = size(B)
    for i = n:-1:1
        for j = m:-1:1
            B[j, i] /= A[j, j]
            
            # The k-loop is replaced by this single vector operation:
            # Note: @views can make this slightly faster by avoiding
            # allocations for the slices (B[1:j-1, i] and A[1:j-1, j])
            @views B[1:j-1, i] .-= B[j, i] * A[1:j-1, j]
        end
    end
    return B
end


# Variant 3: Direct call to the BLAS routine (trsm!)
function blas_version!(A, B)
    # 'L': A is on the Left (A*X = B)
    # 'U': A is Upper triangular
    # 'N': A is Not transposed
    # 'N': A has a Non-unit diagonal
    # 1.0: Scaling factor alpha (we want 1.0 * A⁻¹ * B)
    BLAS.trsm!('L', 'U', 'N', 'N', 1.0, A, B)
    return B
end

# Variant 4: Idiomatic, high-level Julia code
# ldiv!(A, B) is the "in-place" version of A \ B
function julia_highlevel!(A_tri, B)
    ldiv!(A_tri, B)
    return B
end

# Variant 5 (Bonus): What happens if Julia doesn't know the type?
function julia_wrong_type!(A_full, B)
    # A_full is just Matrix{Float64}, Julia performs LU decomposition
    ldiv!(lu!(A_full), B) # lu! is in-place to be fair
    return B
end


# --- BENCHMARK SETUP ---

# Define matrix sizes
m = 500
n = 200
println("Benchmark for m=$m, n=$n")

# Create test data
A_full = rand(m, m)
A_upper = UpperTriangular(A_full)
B_base = rand(m, n)

# --- BENCHMARK EXECUTION ---

suite = BenchmarkGroup()

# IMPORTANT: All operations are "in-place".
# We must use `setup=(B_copy = copy($B_base))`
# so that EVERY run gets a fresh copy of B.

suite["Manual Loop (Variant 1)"] = @benchmarkable(
    wastutdas!($A_full, B_copy),
    setup = (B_copy = copy($B_base))
)

suite["Vectorized k-loop (Variant 2)"] = @benchmarkable(
    vectorized_k_loop!($A_full, B_copy),
    setup = (B_copy = copy($B_base))
)

suite["BLAS (trsm!) (Variant 3)"] = @benchmarkable(
    blas_version!($A_full, B_copy),
    setup = (B_copy = copy($B_base))
)

suite["Julia (ldiv! with Type) (Variant 4)"] = @benchmarkable(
    julia_highlevel!($A_upper, B_copy),
    setup = (B_copy = copy($B_base))
)

suite["Julia (ldiv! without Type) (Variant 5)"] = @benchmarkable(
    julia_wrong_type!(A_copy, B_copy),
    setup = (A_copy = copy($A_full); B_copy = copy($B_base))
)

# Run the benchmark and show results
println("Running benchmarks...")
results = run(suite, verbose = true)

# Display the results
println("\n--- Benchmark Results ---")
display(results)