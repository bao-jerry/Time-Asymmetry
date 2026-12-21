// Event-based continuous schedules up to (but excluding) a fixed horizon.
// Requests unstarted by then have start time equal to the horizon.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <queue>
#include <set>
#include <vector>

using namespace std;
using Wide = long long;

struct Job {
    int arrival, s, o;
    int peak() const { return s + o; }
    Wide volume() const { return Wide(o) * s + Wide(o) * (o + 1) / 2; }
};

struct Event {
    int end, slope;
    Wide offset;
};

// Each reservation contributes u + (s + 1 - start) until its release.
// A signed profile also represents actual occupancy minus planned occupancy.
struct Profile {
    vector<Event> releases;
    int slope = 0;
    Wide offset = 0, sumPeaks = 0;

    void release(int t) {
        auto it = releases.begin();
        while (it != releases.end() && it->end <= t) {
            slope -= it->slope;
            offset -= it->offset;
            sumPeaks -= it->offset + Wide(it->end - 1) * it->slope;
            ++it;
        }
        releases.erase(releases.begin(), it);
    }

    void add(int t, Job job, int sign = 1) {
        int end = t + job.o;
        Wide delta = Wide(sign) * (job.s + 1 - t);
        auto it = lower_bound(releases.begin(), releases.end(), end,
                              [](Event e, int u) { return e.end < u; });
        if (it == releases.end() || it->end != end) {
            releases.insert(it, {end, sign, delta});
        } else {
            it->slope += sign;
            it->offset += delta;
        }
        slope += sign;
        offset += delta;
        sumPeaks += Wide(sign) * job.peak();
    }

    // Return t if the job fits, otherwise a safe time to retry.
    int retry(int t, Job job, int M) const {
        if (sumPeaks + job.peak() <= M) return t;
        Wide a = slope, b = offset;
        for (auto e : releases) {
            int u = min(e.end, t + job.o) - 1;
            if (a * u + b + job.s + u - t + 1 > M) {
                Wide last = a * (e.end - 1) + b;
                return int(min<Wide>(e.end, last + job.s + e.end - M));
            }
            if (t + job.o <= e.end) break;
            a -= e.slope;
            b -= e.offset;
        }
        return t;
    }

    // On a failed retry, skip until the conflicting token could fit.
    // A successful guard can turn into a failure when later tokens enter
    // the moving interval. Include that crossing in the next decision time.
    bool guard(int t, Job job, int limit, int& wake) const {
        Wide a = slope, b = offset;
        int left = t;
        for (auto e : releases) {
            int right = e.end - 1;
            if (left < t + job.o) {
                int u = a >= 0 ? min(right, t + job.o - 1) : left;
                Wide excess = a * u + b + job.s + 1 + u - t - limit;
                if (excess > 0) {
                    wake = min(wake, int(min<Wide>(u + 1, t + excess)));
                    return false;
                }
            }
            if (right >= t + job.o) {
                int u = max(left, t + job.o);
                if (a * u + b + job.peak() > limit) {
                    wake = min(wake, u - job.o + 1);
                    return true;
                }
                if (a > 0 && a * right + b + job.peak() > limit) {
                    int crossing = u + 1 + (limit - b - job.peak() - a * u) / a;
                    wake = min(wake, crossing - job.o + 1);
                    return true;
                }
            }
            left = e.end;
            a -= e.slope;
            b -= e.offset;
        }
        return true;
    }
};

struct Simulation {
    const Job* x;
    int n, M, horizon;
    int* starts;

    // The workload check below establishes that all eligibility dates
    // equal arrival times. Only the final admission stage is then needed.
    void timeAsymmetry() {
        Profile used, excess;
        vector<int> queue;
        int t = 0, i = 0, peak = 0;
        auto byVolume = [&](int u, int v) {
            auto a = x[u].volume(), b = x[v].volume();
            return a != b ? a < b : u < v;
        };
        while (t < horizon && (i < n || !queue.empty())) {
            if (queue.empty()) t = x[i].arrival;
            used.release(t);
            excess.release(t);
            int first = i;
            while (i < n && x[i].arrival == t) {
                peak = max(peak, x[i].peak());
                queue.insert(lower_bound(queue.begin(), queue.end(), i, byVolume), i);
                ++i;
            }
            int guard = int(sqrt(double(M) * peak));
            int wake = i < n ? x[i].arrival : horizon;
            int waiting = 0;
            bool changed = first != i;
            for (int j = 0; j < int(queue.size()); ++j) {
                int id = queue[j];
                bool retry = id < first;
                if (retry && !excess.guard(t, x[id], guard, wake)) {
                    queue[waiting++] = id;
                    continue;
                }
                int b = used.retry(t, x[id], M);
                if (b != t) {
                    wake = min(wake, b);
                    // Every blocked newcomer contributes only its planned usage.
                    for (int k = j; i > first && k < int(queue.size()); ++k)
                        if (queue[k] >= first) excess.add(t, x[queue[k]], -1);
                    if (j > waiting)
                        memmove(queue.data() + waiting, queue.data() + j,
                                (queue.size() - j) * sizeof(int));
                    waiting += int(queue.size()) - j;
                    break;
                }
                starts[id] = t;
                used.add(t, x[id]);
                if (retry) excess.add(t, x[id]);
                changed = true;
            }
            queue.resize(waiting);
            t = changed ? t + 1 : wake;
        }
    }

    void sortedF() {
        set<int> pending;
        vector<int> plan, base;
        int head = 0;
        auto byPeak = [&](int i, int j) {
            return x[i].peak() != x[j].peak() ? x[i].peak() < x[j].peak() : i < j;
        };
        auto byOutput = [&](int i, int j) {
            return x[i].o != x[j].o ? x[i].o < x[j].o : i < j;
        };
        auto refresh = [&]() {
            plan.clear();
            head = 0;
            base.clear();
            for (int i : pending) {
                base.push_back(i);
                if (base.size() == 300) break;
            }
            sort(base.begin(), base.end(), byPeak);
            while (!base.empty()) {
                int slack = M, b = 0;
                while (b < int(base.size()) && x[base[b]].peak() <= slack)
                    slack -= x[base[b++]].peak();
                int k = b;
                while (k < int(base.size()) && x[base[k]].peak() <= x[base[b - 1]].peak() + slack)
                    ++k;
                int last = int(plan.size());
                if (b == k) {
                    plan.insert(plan.end(), base.begin(), base.begin() + b);
                    base.erase(base.begin(), base.begin() + b);
                } else {
                    bool take[300] = {};
                    fill(take, take + b, true);
                    // Local swap search, breaking ties in arrival order.
                    while (true) {
                        int target = -1, j = 0, smallest = 2147483647;
                        for (int i = 0; i < k; ++i) {
                            if (!take[i]) continue;
                            while (j < k && x[base[j]].peak() <= x[base[i]].peak() + slack) {
                                if (!take[j]) smallest = min(smallest, x[base[j]].o);
                                ++j;
                            }
                            if (smallest < x[base[i]].o && (target < 0 || base[i] < base[target]))
                                target = i;
                        }
                        if (target < 0) break;
                        int in = -1;
                        for (int i = 0; i < k; ++i) {
                            if (!take[i] && x[base[i]].peak() <= x[base[target]].peak() + slack
                                && x[base[i]].o < x[base[target]].o && (in < 0 || base[i] < base[in]))
                                in = i;
                        }
                        take[target] = false;
                        take[in] = true;
                        slack += x[base[target]].peak() - x[base[in]].peak();
                    }
                    int w = 0;
                    for (int i = 0; i < int(base.size()); ++i) {
                        if (i < k && take[i]) plan.push_back(base[i]);
                        else base[w++] = base[i];
                    }
                    base.resize(w);
                }
                sort(plan.begin() + last, plan.end(), byOutput);
            }
        };

        Profile used;
        int t = 0, i = 0, last = -10, prev = 0, fresh = 0, firstNew = 0;
        bool change = false, rest = false;
        while (t < horizon && (i < n || !pending.empty())) {
            if (pending.empty()) t = x[i].arrival;
            used.release(t);
            while (i < n && x[i].arrival == t) {
                pending.insert(pending.end(), i++);
                ++fresh;
                change = true;
            }
            if (t - last >= 10 || fresh == int(pending.size()) || 2 * fresh >= prev) {
                if (change) {
                    refresh();
                    rest = pending.size() > 300;
                    firstNew = i;
                }
                prev = int(pending.size());
                fresh = 0;
                last = t;
                change = false;
            }
            while (!pending.empty()) {
                if (head == int(plan.size()) && rest) {
                    for (auto j : pending) {
                        if (j >= firstNew) break;
                        plan.push_back(j);
                    }
                    sort(plan.begin() + head, plan.end(), byPeak);
                    rest = false;
                }
                int j = head < int(plan.size()) ? plan[head] : firstNew;
                int u = used.retry(t, x[j], M);
                if (u != t) {
                    int next = min(u, i < n ? x[i].arrival : horizon);
                    if (change) {
                        next = min(next, last + 10);
                        if (fresh == int(pending.size())) next = t + 1;
                    } else {
                        last += 10 * ((next - 1 - last) / 10);
                    }
                    t = next;
                    break;
                }
                if (head < int(plan.size())) ++head;
                else ++firstNew;
                pending.erase(j);
                fresh = min(fresh, int(pending.size()));
                change = true;
                starts[j] = t;
                used.add(t, x[j]);
            }
        }
    }

    // FCFS, SJF and SVF check the actual memory profile.
    // AOG orders by volume and reserves each request's peak.
    void greedy(int mode) {
        Profile used;
        using Pair = pair<Wide, int>;
        priority_queue<Pair, vector<Pair>, greater<Pair>> waiting, running;
        int i = 0, t = 0, free = M;
        while (t < horizon && (i < n || !waiting.empty())) {
            if (waiting.empty()) t = x[i].arrival;
            if (mode == 5) {
                while (!running.empty() && running.top().first <= t) {
                    free += running.top().second;
                    running.pop();
                }
            } else used.release(t);
            while (i < n && x[i].arrival == t) {
                Wide key = mode == 1 ? i : mode == 2 ? x[i].o : x[i].volume();
                waiting.push({key, i++});
            }
            while (!waiting.empty()) {
                int j = waiting.top().second;
                if (mode == 5) {
                    if (free < x[j].peak()) {
                        t = min<Wide>(running.top().first, i < n ? x[i].arrival : horizon);
                        break;
                    }
                    free -= x[j].peak();
                    running.push({t + x[j].o, x[j].peak()});
                } else {
                    int b = used.retry(t, x[j], M);
                    if (b > t) {
                        t = min(b, i < n ? x[i].arrival : horizon);
                        break;
                    }
                    used.add(t, x[j]);
                }
                starts[j] = t;
                waiting.pop();
            }
        }
    }
};

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT int simulate(const Job* x, int n, int M, int H, int method, int* starts) {
    if (method == 0) {
        for (int i = 0; i < n;) {
            int j = i;
            Wide peaks = 0;
            while (i < n && x[i].arrival == x[j].arrival) peaks += x[i++].peak();
            if (peaks > M) return -1;
        }
    }
    fill(starts, starts + n, H);
    Simulation p{x, n, M, H, starts};
    if (method == 0) p.timeAsymmetry();
    else if (method == 3) p.sortedF();
    else p.greedy(method);
    return 0;
}
