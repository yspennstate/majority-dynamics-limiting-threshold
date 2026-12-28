// Tie-retaining majority dynamics on a torus with side L.
// Initial spins and clock rings are functions of (seed, site, time slice), so two
// systems can be run with the same randomness on a chosen set of sites.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
using std::vector;

static uint64_t mix(uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static double unif(uint64_t seed, uint64_t site, uint64_t slice, uint64_t i) {
    uint64_t h = mix(mix(mix(mix(seed) ^ site) ^ slice) ^ i);
    return (h >> 11) * (1.0 / 9007199254740992.0);
}
const double INF = 1e18;

struct Torus {
    int L, n;
    vector<int> nb;
    explicit Torus(int L_) : L(L_), n(L_ * L_), nb(4 * L_ * L_) {
        for (int x = 0; x < L; x++)
            for (int y = 0; y < L; y++) {
                int v = x * L + y;
                nb[4 * v] = ((x + 1) % L) * L + y;
                nb[4 * v + 1] = ((x + L - 1) % L) * L + y;
                nb[4 * v + 2] = x * L + (y + 1) % L;
                nb[4 * v + 3] = x * L + (y + L - 1) % L;
            }
    }
    bool unstable(const vector<char> &e, int v) const {
        int ones = e[nb[4 * v]] + e[nb[4 * v + 1]] + e[nb[4 * v + 2]] + e[nb[4 * v + 3]];
        return e[v] ? ones <= 1 : ones >= 3;
    }
};

struct Run {
    vector<char> eta0, eta;              // initial and final configuration
    vector<std::pair<int, double>> flips; // (site, time), in time order
    vector<vector<char>> snaps;          // configurations at the requested times
};

// seeds[v] is the seed used by site v.
static Run run(const Torus &T, double p, const vector<uint64_t> &seeds, const vector<double> &times) {
    Run r;
    r.eta0.assign(T.n, 0);
    for (int v = 0; v < T.n; v++) r.eta0[v] = unif(seeds[v], v, ~0ULL, 0) < p;
    r.eta = r.eta0;
    vector<char> bad(T.n, 0);
    long nbad = 0;
    for (int v = 0; v < T.n; v++) nbad += (bad[v] = T.unstable(r.eta, v));
    size_t next = 0;
    vector<std::pair<double, int>> ev;
    for (uint64_t k = 0; nbad > 0; k++) {
        ev.clear();
        for (int v = 0; v < T.n; v++) {
            double u = unif(seeds[v], v, k, 0), term = std::exp(-1.0), cum = term;
            int c = 0;
            while (u > cum && c < 40) { c++; term /= c; cum += term; }
            for (int i = 1; i <= c; i++) ev.push_back({k + unif(seeds[v], v, k, i), v});
        }
        std::sort(ev.begin(), ev.end());
        for (auto &e : ev) {
            while (next < times.size() && times[next] < e.first) { r.snaps.push_back(r.eta); next++; }
            int v = e.second;
            if (!bad[v]) continue;
            r.eta[v] ^= 1;
            r.flips.push_back({v, e.first});
            int near[5] = {v, T.nb[4 * v], T.nb[4 * v + 1], T.nb[4 * v + 2], T.nb[4 * v + 3]};
            for (int w : near) {
                char now = T.unstable(r.eta, w);
                nbad += now - bad[w];
                bad[w] = now;
            }
            if (!nbad) break;
        }
    }
    while (next < times.size()) { r.snaps.push_back(r.eta); next++; }
    return r;
}

// Diagonals of the enhancement graph with horizon infinity.
static vector<std::pair<int, int>> diagonals(const Torus &T, const Run &r) {
    vector<int> first(T.n, -1);
    for (size_t i = 0; i < r.flips.size(); i++)
        if (first[r.flips[i].first] < 0) first[r.flips[i].first] = (int)i;
    vector<std::pair<int, int>> d;
    int L = T.L;
    for (int x = 0; x < L; x++)
        for (int y = 0; y < L; y++) {
            int q[4] = {x * L + y, ((x + 1) % L) * L + y, ((x + 1) % L) * L + (y + 1) % L, x * L + (y + 1) % L};
            if (!(r.eta0[q[0]] == r.eta0[q[2]] && r.eta0[q[1]] == r.eta0[q[3]] && r.eta0[q[0]] != r.eta0[q[1]])) continue;
            int best = -1, who = -1;
            for (int w : q)
                if (first[w] >= 0 && (best < 0 || first[w] < best)) { best = first[w]; who = w; }
            if (who < 0) continue;
            if (r.eta0[q[0]] != r.eta0[who]) d.push_back({q[0], q[2]});
            else d.push_back({q[1], q[3]});
        }
    return d;
}

static vector<vector<int>> graph(const Torus &T, const vector<std::pair<int, int>> &d) {
    vector<vector<int>> a(T.n);
    for (int v = 0; v < T.n; v++) a[v].assign(T.nb.begin() + 4 * v, T.nb.begin() + 4 * v + 4);
    for (auto &e : d) { a[e.first].push_back(e.second); a[e.second].push_back(e.first); }
    return a;
}

static vector<int> components(const vector<vector<int>> &a, const vector<char> &spin) {
    vector<int> lab(spin.size(), -1), st;
    for (size_t s = 0; s < spin.size(); s++) {
        if (lab[s] >= 0) continue;
        lab[s] = (int)s;
        st.push_back((int)s);
        while (!st.empty()) {
            int u = st.back();
            st.pop_back();
            for (int v : a[u])
                if (lab[v] < 0 && spin[v] == spin[u]) { lab[v] = (int)s; st.push_back(v); }
        }
    }
    return lab;
}

// Left to right crossing of ones in the M by M square with corner (0,0).
static bool crosses(const Torus &T, const vector<char> &e, int M) {
    vector<char> seen(M * M, 0);
    vector<int> st;
    for (int y = 0; y < M; y++)
        if (e[y]) { seen[y] = 1; st.push_back(y); }
    while (!st.empty()) {
        int c = st.back();
        st.pop_back();
        int x = c / M, y = c % M;
        if (x == M - 1) return true;
        const int dx[4] = {1, -1, 0, 0}, dy[4] = {0, 0, 1, -1};
        for (int k = 0; k < 4; k++) {
            int a = x + dx[k], b = y + dy[k];
            if (a < 0 || b < 0 || a >= M || b >= M) continue;
            if (!seen[a * M + b] && e[a * T.L + b]) { seen[a * M + b] = 1; st.push_back(a * M + b); }
        }
    }
    return false;
}

static int tdist(int L, int a, int b) { int d = std::abs(a - b); return std::min(d, L - d); }
static int sup(int L, int u, int v) { return std::max(tdist(L, u / L, v / L), tdist(L, u % L, v % L)); }

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    std::string mode = argv[1];
    if (mode == "cross") { // M reps p
        int M = atoi(argv[2]), reps = atoi(argv[3]);
        double p = atof(argv[4]);
        Torus T(2 * M);
        vector<double> times = {0.0, 0.5, 1.0, 2.0};
        vector<long> hit(times.size() + 1, 0);
        for (int i = 0; i < reps; i++) {
            vector<uint64_t> seeds(T.n, 1000 + i);
            Run r = run(T, p, seeds, times);
            for (size_t j = 0; j < times.size(); j++) hit[j] += crosses(T, r.snaps[j], M);
            hit[times.size()] += crosses(T, r.eta, M);
        }
        for (long h : hit) printf("%.6f ", (double)h / reps);
        printf("\n");
    } else if (mode == "snap") { // L p seed
        Torus T(atoi(argv[2]));
        vector<uint64_t> seeds(T.n, strtoull(argv[4], 0, 10));
        Run r = run(T, atof(argv[3]), seeds, {0.0, 0.5, 1.5});
        r.snaps.push_back(r.eta);
        for (auto &s : r.snaps) {
            for (char c : s) putchar(c ? '1' : '0');
            putchar('\n');
        }
        for (auto &d : diagonals(T, r)) printf("%d %d\n", d.first, d.second);
    } else if (mode == "exact") { // L p reps : integer checks
        Torus T(atoi(argv[2]));
        double p = atof(argv[3]);
        int reps = atoi(argv[4]), L = T.L;
        long flips = 0, over = 0, comps = 0, foot_bad = 0, far_bad = 0;
        double worst = 0;
        for (int i = 0; i < reps; i++) {
            vector<uint64_t> seeds(T.n, 7000000 + i);
            Run r = run(T, p, seeds, {});
            long D0 = 0;
            for (int v = 0; v < T.n; v++) D0 += (r.eta0[v] != r.eta0[T.nb[4 * v]]) + (r.eta0[v] != r.eta0[T.nb[4 * v + 2]]);
            flips += r.flips.size();
            over += 2 * (long)r.flips.size() > D0;
            auto a = graph(T, diagonals(T, r));
            vector<int> lab0 = components(a, r.eta0), lab = lab0;
            vector<vector<int>> members(T.n), carried(T.n);
            for (int v = 0; v < T.n; v++) { members[lab0[v]].push_back(v); carried[lab0[v]].push_back(v); }
            vector<char> e = r.eta0;
            for (auto &f : r.flips) {
                int v = f.first;
                e[v] ^= 1;
                for (int k = 0; k < 4; k++) {
                    int w = T.nb[4 * v + k];
                    if (e[w] == e[v]) { lab[v] = lab[w]; break; }
                }
                carried[lab[v]].push_back(v);
            }
            for (int c = 0; c < T.n; c++) {
                int m = members[c].size();
                if (!m || m > 2000) continue;
                bool wraps = false;
                for (int v : members[c])
                    if (sup(L, v, members[c][0]) >= L / 4) { wraps = true; break; }
                if (wraps) continue;
                comps++;
                auto &f = carried[c];
                std::sort(f.begin(), f.end());
                f.erase(std::unique(f.begin(), f.end()), f.end());
                foot_bad += (long)f.size() > 3L * m;
                worst = std::max(worst, (double)f.size() / m);
                for (int v : f) {
                    bool near = false;
                    for (int u : members[c])
                        if (sup(L, u, v) <= 1) { near = true; break; }
                    far_bad += !near;
                }
            }
        }
        printf("%ld %ld %ld %ld %ld %.6f %.6f\n", over, comps, foot_bad, far_bad, flips, (double)flips / ((double)T.n * reps), worst);
    } else if (mode == "arm") { // R reps p : enhanced path of zeros from B_R to the boundary of B_2R
        int R = atoi(argv[2]), reps = atoi(argv[3]);
        double p = atof(argv[4]);
        Torus T(8 * R);
        int L = T.L, o = (L / 2) * L + L / 2;
        long hit = 0;
        for (int i = 0; i < reps; i++) {
            vector<uint64_t> seeds(T.n, 3000000 + i);
            Run r = run(T, p, seeds, {});
            auto a = graph(T, diagonals(T, r));
            vector<char> seen(T.n, 0);
            vector<int> st;
            for (int v = 0; v < T.n; v++)
                if (!r.eta0[v] && sup(L, v, o) <= R) { seen[v] = 1; st.push_back(v); }
            bool got = false;
            while (!st.empty() && !got) {
                int u = st.back();
                st.pop_back();
                if (sup(L, u, o) == 2 * R) got = true;
                for (int v : a[u])
                    if (!seen[v] && !r.eta0[v] && sup(L, v, o) <= 2 * R) { seen[v] = 1; st.push_back(v); }
            }
            hit += got;
        }
        printf("%ld %d\n", hit, reps);
    } else if (mode == "decouple") { // R reps p : resample everything outside B_R, compare inside B_(R/2)
        int R = atoi(argv[2]), reps = atoi(argv[3]);
        double p = atof(argv[4]);
        Torus T(6 * R);
        int L = T.L, o = (L / 2) * L + L / 2;
        long hit = 0;
        for (int i = 0; i < reps; i++) {
            vector<uint64_t> a(T.n, 5000000 + i), b = a;
            for (int v = 0; v < T.n; v++)
                if (sup(L, v, o) > R) b[v] = 9000000 + i;
            Run x = run(T, p, a, {}), y = run(T, p, b, {});
            bool differ = false;
            for (int v = 0; v < T.n && !differ; v++)
                if (sup(L, v, o) <= R / 2 && x.eta[v] != y.eta[v]) differ = true;
            hit += differ;
        }
        printf("%ld %d\n", hit, reps);
    } else {
        return 2;
    }
    return 0;
}
