#pragma once
#include "paths.hpp"

// CPU-specific loop order. Group equal dates in a cache-sized tile so the
// compiler can vectorize transcendentals across independent paths.
namespace mc {
constexpr int lanes = 256;

template <class T, class A> struct TileBook {
    A cash[lanes], fees[lanes];
    T last[lanes];

    void init(const Schedule &c) {
        for (int j = 0; j < lanes; j++) {
            last[j] = T(c.initial_delta);
            fees[j] = T(fee) * last[j] * T(S);
            cash[j] = A(c.premium) - A(last[j]) * A(S) - fees[j];
        }
    }
    void rebalance(const T *target, const T *spot, T discount) {
#pragma omp simd
        for (int j = 0; j < lanes; j++) {
            T order = target[j] - last[j];
            T cost = T(fee) * std::abs(order) * spot[j];
            cash[j] -= (A(order) * A(spot[j]) + A(cost)) * A(discount);
            fees[j] += A(cost);
            last[j] = target[j];
        }
    }
};

template <class T, class A, bool anti>
void tile(int base, int n, U seed, const Schedule &s, double *dest) {
    constexpr int draws = anti ? lanes / 2 : lanes;
    T shock[4][draws], noise[draws] = {}, spot[lanes], low[lanes], next[lanes];
    A sum[lanes] = {}, sum_log[lanes] = {};
    TileBook<T, A> daily, weekly;
    daily.init(s);
    weekly.init(s);
    for (int j = 0; j < lanes; j++)
        low[j] = T(S);
    const T scale = T(vol / std::sqrt(double(days)));
    for (int b = 0; b < days / 4; b++) {
#pragma omp simd
        for (int j = 0; j < draws; j++) {
            Words u = random4(U(base / (anti ? 2 : 1) + j), U(b), seed);
            normal_pair(u.x, u.y, shock[0][j], shock[1][j]);
            normal_pair(u.z, u.w, shock[2][j], shock[3][j]);
        }
        for (int step = 0; step < 4; step++) {
            int d = 4 * b + step + 1;
            for (int j = 0; j < draws; j++)
                noise[j] += scale * shock[step][j];
            for (int side = 0; side < (anti ? 2 : 1); side++) {
#pragma omp simd
                for (int j = 0; j < draws; j++) {
                    int k = j + side * draws;
                    T rel = T(drift) * T(d) + (side ? -noise[j] : noise[j]);
                    spot[k] = T(S) * exponential(rel);
                    sum[k] += A(spot[k]);
                    sum_log[k] += A(rel);
                    low[k] = std::min(low[k], spot[k]);
                    next[k] = d == days ? T(0) : phi((rel + T(s.forward[d])) * T(s.inv_vol[d]));
                }
            }
            daily.rebalance(next, spot, T(s.discount[d]));
            if (d % 5 == 0 || d == days)
                weekly.rebalance(next, spot, T(s.discount[d]));
        }
    }
    A df = A(s.discount[days]);
    for (int j = 0; j < lanes; j++) {
        int i = base + (anti ? 2 * (j % draws) + j / draws : j);
        if (i >= n)
            continue;
        A payoff = positive(A(spot[j]) - A(K));
        dest[i] = df * payoff;
        dest[n + i] = df * positive(sum[j] / A(days) - A(K));
        dest[2 * n + i] = df * positive(A(S) * exponential(sum_log[j] / A(days)) - A(K));
        dest[3 * n + i] = low[j] > T(B) ? df * payoff : 0;
        dest[4 * n + i] = A(s.premium) / df - payoff;
        dest[5 * n + i] = weekly.cash[j] / df - payoff;
        dest[6 * n + i] = daily.cash[j] / df - payoff;
        dest[7 * n + i] = weekly.fees[j];
        dest[8 * n + i] = daily.fees[j];
    }
}
} // namespace mc
