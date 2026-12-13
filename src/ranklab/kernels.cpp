// Native comparisons for NumPy BLAS panels, canonical float64 reductions.
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <limits>
using std::max;
using std::min;
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
// All calls are made through ctypes after the CPU feature check in Python.
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_kernels", nullptr, -1, nullptr};
PyMODINIT_FUNC PyInit__kernels() { return PyModule_Create(&module); }
static inline int first_bit(int bits) {
#ifdef _MSC_VER
    unsigned long pos;
    _BitScanForward(&pos, static_cast<unsigned long>(bits));
    return static_cast<int>(pos);
#else
    return __builtin_ctz(static_cast<unsigned int>(bits));
#endif
}
constexpr int KMAX = 16;
struct Entry {
    double v;
    int id;
};
static inline void offer(Entry *a, int k, double v, int j) {
    int s = k - 1;
    if (v >= a[s].v)
        return; // ascending candidate traversal, smallest index first
    while (s && v < a[s - 1].v) {
        a[s] = a[s - 1];
        --s;
    }
    a[s] = {v, j};
}
template <bool L2> static double direct(const float *x, const float *w, int d) {
    __m256d a = _mm256_setzero_pd(), b = a;
    int t = 0;
    for (; t <= d - 8; t += 8) {
        __m256d p = _mm256_cvtps_pd(_mm_loadu_ps(x + t));
        __m256d q = _mm256_cvtps_pd(_mm_loadu_ps(w + t));
        __m256d r = _mm256_cvtps_pd(_mm_loadu_ps(x + t + 4));
        __m256d s = _mm256_cvtps_pd(_mm_loadu_ps(w + t + 4));
        if constexpr (L2) {
            p = _mm256_sub_pd(p, q);
            q = p;
            r = _mm256_sub_pd(r, s);
            s = r;
        }
        a = _mm256_add_pd(a, _mm256_mul_pd(p, q));
        b = _mm256_add_pd(b, _mm256_mul_pd(r, s));
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, _mm256_add_pd(a, b));
    double sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; t < d; t++) {
        double p = x[t], q = w[t];
        if constexpr (L2) {
            p -= q;
            q = p;
        }
        sum += p * q;
    }
    return L2 ? sum : -sum;
}
API void row_norms(int n, int d, const float *x, double *y) {
    for (int i = 0; i < n; i++)
        y[i] = -direct<false>(x + size_t(i) * d, x + size_t(i) * d, d);
}
// Transform GEMM results in place; compute the first k+1. No per-pair bounds array.
template <class T, bool L2>
static void screen(int n, int m, int d, int k, T *dots, const double *xn, const T *wn, double maxw,
                   int *ids, double *info) {
    using F = std::numeric_limits<T>;
    const double g = (d + 16) * double(F::epsilon());
    for (int i = 0; i < n; i++) {
        T *z = dots + size_t(i) * m;
        Entry a[KMAX + 1];
        for (int t = 0; t <= k; t++)
            a[t] = {HUGE_VAL, -1};
        int j = 0;
        if constexpr (sizeof(T) == 4) {
            for (; j <= m - 8; j += 8) {
                __m256 u = _mm256_loadu_ps(z + j);
                if constexpr (L2)
                    u = _mm256_sub_ps(_mm256_loadu_ps(wn + j), _mm256_add_ps(u, u));
                else
                    u = _mm256_sub_ps(_mm256_setzero_ps(), u);
                _mm256_storeu_ps(z + j, u);
                int bits =
                    _mm256_movemask_ps(_mm256_cmp_ps(u, _mm256_set1_ps((T)a[k].v), _CMP_LT_OQ));
                while (bits) {
                    int h = j + first_bit(bits);
                    offer(a, k + 1, z[h], h);
                    bits &= bits - 1;
                }
            }
        } else {
            for (; j <= m - 4; j += 4) {
                __m256d u = _mm256_loadu_pd(z + j);
                if constexpr (L2)
                    u = _mm256_sub_pd(_mm256_loadu_pd(wn + j), _mm256_add_pd(u, u));
                else
                    u = _mm256_sub_pd(_mm256_setzero_pd(), u);
                _mm256_storeu_pd(z + j, u);
                int bits = _mm256_movemask_pd(_mm256_cmp_pd(u, _mm256_set1_pd(a[k].v), _CMP_LT_OQ));
                while (bits) {
                    int h = j + first_bit(bits);
                    offer(a, k + 1, z[h], h);
                    bits &= bits - 1;
                }
            }
        }
        for (; j < m; j++) {
            z[j] = L2 ? wn[j] - (z[j] + z[j]) : -z[j];
            offer(a, k + 1, z[j], j);
        }
        const double offset = L2 ? xn[i] : 0.;
        const double err =
            (sizeof(T) == 4 ? 1e-25 : 1e-250) + g * (L2 ? xn[i] + maxw : std::sqrt(xn[i] * maxw));
        double gap = HUGE_VAL;
        for (int t = 0; t < k; t++) {
            ids[i * k + t] = a[t].id;
            gap = min(gap, a[t + 1].v - a[t].v);
        }
        double *r = info + i * 5;
        r[0] = offset + a[k - 1].v; // estimated kth
        r[1] = err;
        r[2] = gap;             // includes internal order
        r[3] = offset + a[k].v; // first excluded candidate
        r[4] = 0;               // # direct evaluations
    }
}
template <class T, bool L2>
static void refine(int n, int m, int d, int k, const T *z, const double *xn, const float *x,
                   const float *w, int *ids, double *info, int mode, double lo, double hi,
                   double *costs) {
    // mode 0 = IDs only, 1 = exact kth in [lo,hi], 2 = exact all, 3 = brute force.
    for (int i = 0; i < n; i++) {
        double *r = info + i * 5;
        if (mode == 0 && r[2] > 2.001 * r[1])
            continue;
        if (mode == 1 && (r[0] + r[1] < lo || r[0] - r[1] > hi))
            continue;
        if (mode == 5) {
            // All old slots remain valid when the supplied incumbent is finite.
            double first = double(z[size_t(i) * m + ids[i * k]]) + (L2 ? xn[i] : 0.);
            if (first - r[1] > costs[i * k]) {
                r[3] = first;
                continue;
            }
        }
        double stop = r[0] - (L2 ? xn[i] : 0.) + 2.001 * r[1];
        Entry a[KMAX + 1];
        for (int t = 0; t < k; t++)
            a[t] = {HUGE_VAL, -1};
        const float *p = x + size_t(i) * d;
        int visits = 0;
        auto add = [&](int j) {
            offer(a, k, direct<L2>(p, w + size_t(j) * d, d), j);
            ++visits;
        };
        if (mode == 3) {
            for (int j = 0; j < m; j++)
                add(j);
        } else if (k == 1 && r[2] > 2.001 * r[1]) {
            add(ids[i]);
        } else {
            auto row = z + size_t(i) * m;
            for (int j = 0; j < m; j++)
                if (row[j] <= stop)
                    add(j);
        }
        for (int t = 0; t < k; t++)
            ids[i * k + t] = a[t].id;
        if (costs)
            for (int t = 0; t < k; t++)
                costs[i * k + t] = a[t].v;
        r[0] = a[k - 1].v;
        r[4] = visits;
    }
}
#define WRAP(NAME, T)                                                                              \
    API void scan##NAME(int l2, int n, int m, int d, int k, T *z, const double *xn, const T *wn,   \
                        double mx, int *id, double *info) {                                        \
        if (l2)                                                                                    \
            screen<T, true>(n, m, d, k, z, xn, wn, mx, id, info);                                  \
        else                                                                                       \
            screen<T, false>(n, m, d, k, z, xn, wn, mx, id, info);                                 \
    }                                                                                              \
    API void fix##NAME(int l2, int n, int m, int d, int k, const T *z, const double *xn,           \
                       const float *x, const float *w, int *id, double *info, int mode, double lo, \
                       double hi, double *costs) {                                                 \
        if (l2)                                                                                    \
            refine<T, true>(n, m, d, k, z, xn, x, w, id, info, mode, lo, hi, costs);               \
        else                                                                                       \
            refine<T, false>(n, m, d, k, z, xn, x, w, id, info, mode, lo, hi, costs);              \
    }
WRAP(32, float)
WRAP(64, double)
API void update(int n, int m, int d, const float *x, const int *ids, const float *old, float *w,
                double *sums, int *count, double *drift) {
    std::fill_n(sums, size_t(d) * m, 0.);
    std::fill_n(count, m, 0);
    for (int i = 0; i < n; i++) {
        int j = ids[i];
        count[j]++;
        double *row = sums + size_t(j) * d;
        const float *y = x + size_t(i) * d;
        for (int t = 0; t < d; t++)
            row[t] += y[t];
    }
    for (int j = 0; j < m; j++) {
        size_t b = size_t(j) * d;
        for (int t = 0; t < d; t++)
            w[b + t] = count[j] ? float(sums[b + t] / count[j]) : old[b + t];
        drift[j] = std::sqrt(direct<true>(old + b, w + b, d));
    }
}

// Update only k retained costs and a lower bound on all other costs per row.
// All pools are sorted by original id. An equality to an unknown bound is inconclusive.
static inline bool before(Entry a, Entry b) { return a.v < b.v || (a.v == b.v && a.id < b.id); }
API int merge_dirty(int n, int k, int h, const int *dirty, const int *mapH, const int *hid,
                    const double *hval, const double *hr, int *ids, double *val, double *bound,
                    int *todo, int weak, int ask) {
    int count = 0;
    for (int i = 0; i < n; i++) {
        int *id = ids + i * k;
        double *v = val + i * k;
        if (hr[i * 5 + 4] == 0) { // no changes to retained IDs; even the best newcomer loses.
            bound[i] = max(v[ask - 1], min(bound[i], hr[i * 5 + 3] - hr[i * 5 + 1]));
            continue;
        }
        bool intact = true;
        for (int l = 0; l < ask; l++)
            if (dirty[id[l]])
                intact = false;
        Entry hold[KMAX], merged[KMAX + 1];
        int alive = 0;
        for (int l = 0; l < k; l++)
            if (!dirty[id[l]])
                hold[alive++] = {v[l], id[l]};
        int u = 0, b = 0, r = 0;
        while (r <= k && (u < alive || b < h)) {
            if (b == h)
                merged[r++] = hold[u++];
            else {
                Entry z = {hval[i * h + b], mapH[hid[i * h + b]]};
                if (u < alive && before(hold[u], z))
                    merged[r++] = hold[u++];
                else {
                    merged[r++] = z;
                    ++b;
                }
            }
        }
        if (r < k || (!intact && merged[ask - 1].v >= (weak ? v[ask - 1] : bound[i]))) {
            todo[count++] = i;
            continue;
        }
        double loser = r > k ? merged[k].v : HUGE_VAL;
        bound[i] = max(merged[ask - 1].v, min(loser, min(bound[i], hr[i * 5 + 3] - hr[i * 5 + 1])));
        for (int l = 0; l < k; l++) {
            v[l] = merged[l].v;
            id[l] = merged[l].id;
        }
    }
    return count;
}
API void merge_rest(int count, int k, int h, int f, const int *todo, const int *mapH,
                    const int *hid, const double *hval, const double *hr, const int *mapC,
                    const int *cid, const double *cval, const double *cr, int *ids, double *val,
                    double *bound) {
    for (int t = 0; t < count; t++) {
        const int i = todo[t];
        int u = 0, b = 0, r = 0;
        Entry merged[KMAX + 1];
        while (r <= k && (u < f || b < h)) {
            Entry a = u < f ? Entry{cval[t * f + u], mapC[cid[t * f + u]]} : Entry{HUGE_VAL, -1};
            Entry z = b < h ? Entry{hval[i * h + b], mapH[hid[i * h + b]]} : Entry{HUGE_VAL, -1};
            if (before(a, z)) {
                merged[r++] = a;
                ++u;
            } else {
                merged[r++] = z;
                ++b;
            }
        }
        double loser = r > k ? merged[k].v : HUGE_VAL;
        bound[i] =
            max(merged[k - 1].v,
                min(loser, min(cr[t * 5 + 3] - cr[t * 5 + 1], hr[i * 5 + 3] - hr[i * 5 + 1])));
        for (int l = 0; l < k; l++) {
            val[i * k + l] = merged[l].v;
            ids[i * k + l] = merged[l].id;
        }
    }
}

// Keep only challengers that may cross the old discard bound.
// Slots at the right may be vacant. Only the first 'ask' MUST be globally correct.
// If the previous prefix lost a member, ties at an unknown boundary force repair.
template <bool L2>
static int challenge(int n, int d, int width, int ask, int h, const float *dots, const double *xn,
                     const float *wn, double wmax, const float *x, const float *hot,
                     const int *cols, const int *dirty, int *ids, double *values, double *lower,
                     int *todo, int64_t *stats) {
    const double g = (d + 16) * double(std::numeric_limits<float>::epsilon());
    int misses = 0;
    int64_t evaluations = 0, empty = 0, rows = 0;
    for (int i = 0; i < n; i++) {
        Entry best[KMAX];
        int keep = 0;
        int *index = ids + i * width;
        double *val = values + i * width;
        bool intact = true;
        for (int l = 0; l < width && index[l] >= 0; l++) {
            if (dirty[index[l]]) {
                if (l < ask)
                    intact = false;
            } else
                best[keep++] = {val[l], index[l]};
        }
        const double old = lower[i];
        double cut = old;
        const double e = 1e-25 + g * (L2 ? xn[i] + wmax : std::sqrt(xn[i] * wmax));
        const double offset = L2 ? xn[i] : 0.;
        const float *z = dots + size_t(i) * h;
        const int64_t start = evaluations;
        auto inspect = [&](int j) {
            const Entry y = {direct<L2>(x + size_t(i) * d, hot + size_t(j) * d, d), cols[j]};
            ++evaluations;
            if (keep == width) {
                if (!before(y, best[width - 1])) {
                    cut = min(cut, y.v);
                    return;
                }
                cut = min(cut, best[width - 1].v);
            }
            int pos = min(keep, width - 1);
            while (pos && before(y, best[pos - 1])) {
                best[pos] = best[pos - 1];
                --pos;
            }
            best[pos] = y;
            if (keep < width)
                ++keep;
        };
        // The cutoff only decreases. A vector computed with the previous (larger)
        // cutoff can produce extra inspections, never an unsafe exclusion.
        int j = 0;
        for (; j <= h - 8; j += 8) {
            __m256 v = _mm256_loadu_ps(z + j);
            if constexpr (L2)
                v = _mm256_sub_ps(_mm256_loadu_ps(wn + j), _mm256_add_ps(v, v));
            else
                v = _mm256_sub_ps(_mm256_setzero_ps(), v);
            const float gate = float((cut - offset) + 1.01 * e);
            int bits = _mm256_movemask_ps(_mm256_cmp_ps(v, _mm256_set1_ps(gate), _CMP_LE_OQ));
            while (bits) {
                int a = j + first_bit(bits);
                inspect(a);
                bits &= bits - 1;
            }
        }
        for (; j < h; j++) {
            float s = L2 ? wn[j] - (z[j] + z[j]) : -z[j];
            if (double(s) <= cut - offset + 1.01 * e)
                inspect(j);
        }
        rows += evaluations != start;
        if (keep < ask || (!intact && best[ask - 1].v >= old)) {
            todo[misses++] = i;
            continue;
        }
        // Any unretained candidate is at least cut. The exact kth is another lower bound.
        lower[i] = max(best[ask - 1].v, cut);
        for (int l = 0; l < keep; l++) {
            index[l] = best[l].id;
            val[l] = best[l].v;
        }
        for (int l = keep; l < width; l++) {
            index[l] = -1;
            val[l] = HUGE_VAL;
        }
        empty += width - keep;
    }
    stats[0] = evaluations;
    stats[1] = rows;
    stats[2] = empty;
    return misses;
}
API int advance_rows(int l2, int n, int d, int width, int ask, int h, const float *dots,
                     const double *xn, const float *wn, double wmax, const float *x,
                     const float *hot, const int *cols, const int *dirty, int *ids, double *values,
                     double *lower, int *todo, int64_t *stats) {
    auto fn = l2 ? challenge<true> : challenge<false>;
    return fn(n, d, width, ask, h, dots, xn, wn, wmax, x, hot, cols, dirty, ids, values, lower,
              todo, stats);
}
