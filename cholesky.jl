using LinearAlgebra

function cholesky_decomposition(A)
    m, ~ = size(A)
    L = zeros(eltype(A), m, m)
    for k = 1:m
        lk = L[1:k-1, 1:k-1] \ A[1:k-1, k]
        L[k, 1:k-1] = lk'
        alpha = A[k, k] - dot(lk, lk)
        if alpha <= 0
            error("Matrix is not positive definite")
        end
        L[k, k] = sqrt(alpha)
    end
    return L
end

# Example usage:
A = [4.0 12.0 -16.0; 12.0 37.0 -43.0; -16.0 -43.0 98.0]
L = cholesky_decomposition(A)
println("Cholesky Decomposition L:")
println(L)
println("Reconstructed A from L * L':")
println(L * L')

# False positive definite example
B = [1.0 2.0; 2.0 1.0]
try
    L_false = cholesky_decomposition(B)
catch e
    println(e.msg)
end