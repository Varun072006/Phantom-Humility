"""Exact fixed-threshold check. One problem type, success q when attempting, HELP prob p.
Idealised successor: its HELP prob = HELP share of the curated data for that type."""
from math import comb
def per_problem(p, q, h, K):
    pa, pb = p, (1-p)*q; pc = 1-pa-pb
    num = den = 0.0
    for a in range(K+1):
        for b in range(K-a+1):
            m = h*a + b
            if m > 0:
                pr = comb(K,a)*comb(K-a,b)*pa**a*pb**b*pc**(K-a-b)
                num += pr*h*a/m; den += pr
    return num/den
def pooled(p, q, h, K):
    return h*p/(h*p+(1-p)*q)
def threshold(rule, h, K, p=0.3):
    lo, hi = 1e-4, 0.9999
    for _ in range(40):
        mid = (lo+hi)/2
        if rule(p, mid, h, K) > p: lo = mid
        else: hi = mid
    return (lo+hi)/2
if __name__ == "__main__":
    for h in (0.05, 0.1, 0.2, 0.5):
        for K in (2, 4, 8, 16, 32):
            print(f"h={h:<4} K={K:<2} HELP grows if q below: per_problem={threshold(per_problem,h,K):.3f}  pooled={threshold(pooled,h,K):.3f}")
