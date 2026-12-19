// Shared model, parameters and path IDs for the reference and the GPU.
#pragma once
#include <cmath>
#include <cstdint>
#include <type_traits>

#ifdef __CUDACC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif

namespace mc {
using U = std::uint32_t;
constexpr int days = 252, fields = 9;
constexpr double K = 100, S = 100, B = 90, vol = .2, r = .03, fee = .0005;
constexpr double drift = (r - .5 * vol * vol) / days;
constexpr double pi2 = 6.283185307179586476925286766559;

struct Words {
    U x, y, z, w;
};

// Philox4x32-10, as specified for the C++26 philox4x32 engine.
// A draw is addressed by path ID and four-day block, never by thread number.
HD Words random4(U path, U block, U seed) {
    U x = path, y = block, z = 0, w = 0, a = seed, b = 0;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int i = 0; i < 10; ++i) {
        std::uint64_t m = 0xd2511f53ULL * x, n = 0xcd9e8d57ULL * z;
        x = U(n >> 32) ^ y ^ a;
        z = U(m >> 32) ^ w ^ b;
        y = U(n);
        w = U(m);
        a += 0x9e3779b9U;
        b += 0xbb67ae85U;
    }
    return {x, y, z, w};
}

template <typename T> HD void normal_pair(U x, U y, T &z0, T &z1) {
    T u = (T(x) + T(.5)) * T(0x1p-32);
    T v = (T(y) + T(.5)) * T(pi2 * 0x1p-32);
    T radius;
    if constexpr (std::is_same_v<T, float>) {
        radius = sqrtf(-2.f * logf(u));
#ifdef __CUDA_ARCH__
        sincosf(v, &z1, &z0);
#else
        z0 = cosf(v);
        z1 = sinf(v);
#endif
    } else {
        radius = sqrt(-2. * log(u));
#ifdef __CUDA_ARCH__
        sincos(v, &z1, &z0);
#else
        z0 = cos(v);
        z1 = sin(v);
#endif
    }
    z0 *= radius;
    z1 *= radius;
}

template <typename T> HD T phi(T x) {
    constexpr double c = -.7071067811865475244;
    if constexpr (std::is_same_v<T, float>)
        return .5f * erfcf(float(c) * x);
    else
        return .5 * erfc(c * x);
}
template <typename T> HD T exponential(T x) {
    if constexpr (std::is_same_v<T, float>)
        return expf(x);
    else
        return exp(x);
}
template <typename T> HD T positive(T x) { return x > T(0) ? x : T(0); }

struct Schedule {
    double discount[days + 1], forward[days + 1], inv_vol[days + 1];
    double initial_delta, premium;
    Schedule() {
        for (int d = 0; d <= days; ++d) {
            double t = double(days - d) / days;
            discount[d] = std::exp(-r * double(d) / days);
            forward[d] = (r + .5 * vol * vol) * t;
            inv_vol[d] = d == days ? 0 : 1.0 / (vol * std::sqrt(t));
        }
        double d1 = (r + .5 * vol * vol) / vol;
        initial_delta = phi(d1);
        premium = S * initial_delta - K * discount[days] * phi(d1 - vol);
    }
};

template <class T, class A> struct Hedge {
    A cash, fees;
    T shares;
    HD void trade(T delta, T spot, T df) {
        T order = delta - shares;
        T charge = T(fee) * (order < 0 ? -order : order) * spot;
        cash -= (A(order) * A(spot) + A(charge)) * A(df);
        fees += A(charge);
        shares = delta;
    }
};

// T controls stochastic evolution and option delta. A controls summation.
// Store one column per statistic for contiguous writes from neighboring lanes.
template <class T, class A>
HD T simulate(int i, int n, U seed, bool anti, const Schedule &schedule, double *out,
              T *terminal = nullptr) {
    U id = anti ? U(i) / 2 : U(i);
    T scale = T(vol / 15.8745078663875435); // sqrt(252)
    if (anti && (i & 1))
        scale = -scale;
    T noise = 0, spot = T(S), low = spot;
    A sum = 0, sum_log = 0;
    Hedge<T, A> daily = {A(schedule.premium), 0, 0};
    daily.trade(T(schedule.initial_delta), spot, T(1));
    auto weekly = daily;
    for (int block = 0; block < days / 4; ++block) {
        Words w = random4(id, U(block), seed);
        T z[4];
        normal_pair(w.x, w.y, z[0], z[1]);
        normal_pair(w.z, w.w, z[2], z[3]);
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (int j = 0; j < 4; ++j) {
            int d = block * 4 + j + 1;
            noise += scale * z[j];
            T log_rel = T(drift) * T(d) + noise;
            spot = T(S) * exponential(log_rel);
            sum += A(spot);
            sum_log += A(log_rel);
            low = spot < low ? spot : low;
            T target =
                d == days ? T(0) : phi((log_rel + T(schedule.forward[d])) * T(schedule.inv_vol[d]));
            daily.trade(target, spot, T(schedule.discount[d]));
            if (d % 5 == 0 || d == days)
                weekly.trade(target, spot, T(schedule.discount[d]));
        }
    }
    A df = A(schedule.discount[days]);
    A payoff = positive(A(spot) - A(K));
    out[i] = df * payoff;
    out[n + i] = df * positive(sum / A(days) - A(K));
    out[2 * n + i] = df * positive(A(S) * exponential(sum_log / A(days)) - A(K));
    out[3 * n + i] = low > T(B) ? df * payoff : 0;
    out[4 * n + i] = A(schedule.premium) / df - payoff;
    out[5 * n + i] = weekly.cash / df - payoff;
    out[6 * n + i] = daily.cash / df - payoff;
    out[7 * n + i] = weekly.fees;
    out[8 * n + i] = daily.fees;
    if (terminal)
        *terminal = spot;
    return low;
}
} // namespace mc
