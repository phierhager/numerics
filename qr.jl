using LinearAlgebra
using BenchmarkTools
using Random

m = 500
n = 200
A_full = rand(m, m)
A_upper = UpperTriangular(A_full)
B = rand(m, n)
a = rand(m)
A_new = hcat(A_full, a)

# benchmark full qr decomposition
@btime qr(A_new)
# benchmark economy qr decomposition
Q, R = qr(A_full)
@btime Q' * a

# assert correctness
_, R = qr(A_new)
Q_old, R_old = qr(A_full)
r = Q_old' * a
R_second = hcat(R_old, r)
@assert isapprox(R, R_second)
println("Assertions passed!")
println("All benchmarks completed.")