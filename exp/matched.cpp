// Trusted benchmark inputs only. Build with SZ3, Zstandard and serial zfp.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <functional>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>
#include <SZ3/api/sz.hpp>
#include <zfp.h>

using namespace std;
using Clock = chrono::steady_clock;

void require(bool ok) {
    if (!ok) throw runtime_error("invalid benchmark input or codec failure");
}

// Dispatch at most one contiguous slice per worker. Keep one-group calls local.
class Workers {
    mutex lock;
    condition_variable ready, done;
    unsigned epoch = 0;
    size_t pending = 0, count = 0;
    bool stop = false;
    function<void(size_t)> job;
    vector<thread> threads;

public:
    Workers() {
        for (size_t i = 0; i < 8; ++i)
            threads.emplace_back([this, i] {
                unsigned seen = 0;
                unique_lock<mutex> guard(lock);
                for (;;) {
                    ready.wait(guard, [&] { return stop || seen != epoch; });
                    if (stop) return;
                    seen = epoch;
                    if (i >= count) continue;
                    guard.unlock();
                    job(i);
                    guard.lock();
                    if (!--pending) done.notify_one();
                }
            });
    }
    void run(size_t n, function<void(size_t)> f) {
        require(n > 0 && n <= threads.size());
        if (n == 1) return f(0);
        unique_lock<mutex> guard(lock);
        job = std::move(f);
        pending = count = n;
        ++epoch;
        ready.notify_all();
        done.wait(guard, [&] { return !pending; });
        job = {};
    }
    ~Workers() {
        {
            lock_guard<mutex> guard(lock);
            stop = true;
        }
        ready.notify_all();
        for (auto& t : threads) t.join();
    }
};

struct Block {
    unique_ptr<char[]> data;
    size_t bytes = 0;
};

void zfp_block(Block& b, float* src, float* dst, size_t t, size_t y, size_t x, double bound) {
    auto* field = zfp_field_3d(src, zfp_type_float, x, y, t);
    auto* z = zfp_stream_open(nullptr);
    size_t capacity = b.bytes;
    if (!dst) {
        zfp_stream_set_accuracy(z, bound);
        capacity = zfp_stream_maximum_size(z, field) + 128;
        b.data.reset(new char[capacity]);
    }
    auto* bits = stream_open(b.data.get(), capacity);
    zfp_stream_set_bit_stream(z, bits);
    zfp_stream_rewind(z);
    if (!dst) {
        require(zfp_write_header(z, field, ZFP_HEADER_FULL));
        b.bytes = zfp_compress(z, field);
        require(b.bytes && b.bytes <= capacity);
    } else {
        require(zfp_read_header(z, field, ZFP_HEADER_FULL));
        require(zfp_field_size(field, nullptr) == x*y*t);
        zfp_field_set_pointer(field, dst);
        require(zfp_decompress(z, field));
    }
    stream_close(bits);
    zfp_field_free(field);
    zfp_stream_close(z);
}

struct Trial {
    vector<Block> blocks;
    size_t bytes = 0;
    double error = 0;
    vector<long long> encode, read;
};

long long elapsed(Clock::time_point start) {
    return chrono::duration_cast<chrono::nanoseconds>(Clock::now()-start).count();
}

int main(int argc, char** argv) {
    require(argc == 4);
    ifstream plan(argv[1]);
    ofstream csv(argv[3]);
    csv.exceptions(ios::failbit | ios::badbit);
    csv << "sample,case,codec,groups,nbytes,max_error";
    for (int i = 1; i <= 4; ++i) csv << ",encode_ns_" << i;
    for (int i = 1; i <= 6; ++i) csv << ",read_ns_" << i;
    csv << '\n' << setprecision(17);
    Workers pool;
    string line, sample, key;
    require(bool(getline(plan, line)));
    while (getline(plan, line)) {
        replace(line.begin(), line.end(), ',', ' ');
        istringstream row(line);
        size_t k, t, y, x;
        double bound;
        require(bool(row >> sample >> key >> k >> t >> y >> x >> bound));
        size_t depth = (t+k-1)/k, n = (t+depth-1)/depth;
        vector<float> src(t*y*x);
        ifstream input(string(argv[2])+"/"+sample+"/"+key.substr(0,key.find('-'))+".f32", ios::binary);
        require(bool(input.read(reinterpret_cast<char*>(src.data()), src.size()*sizeof(float))));
        require(input.peek() == EOF);
        Trial trials[2];
        for (auto& r : trials) r.blocks.resize(n);
        for (int run = 0; run <= 10; ++run) {
            for (int j = 0; j < 2; ++j) {
                int id = (run+j)%2;
                auto& r = trials[id];
                auto dispatch = [&](float* out) {
                    pool.run(n, [&](size_t i) {
                        size_t len = min(depth, t-i*depth), start = i*depth*y*x;
                        auto& b = r.blocks[i];
                        if (id) {
                            zfp_block(b, src.data()+start, out ? out+start : nullptr, len, y, x, bound);
                        } else if (!out) {
                            SZ3::Config c(len, y, x);
                            c.errorBoundMode = SZ3::EB_ABS;
                            c.absErrorBound = bound;
                            c.openmp = false;
                            b.data.reset(SZ_compress(c, src.data()+start, b.bytes));
                            require(b.bytes > 0);
                        } else {
                            SZ3::Config c;
                            float* ptr = out+start;
                            SZ_decompress<float>(c, b.data.get(), b.bytes, ptr);
                            require(ptr == out+start && c.num == len*y*x);
                        }
                    });
                };
                if (run <= 4) {
                    for (auto& b : r.blocks) b = {};
                    auto start = Clock::now();
                    dispatch(nullptr);
                    auto ns = elapsed(start);
                    size_t total = 0;
                    for (auto& b : r.blocks) total += b.bytes;
                    if (run) {
                        require(total == r.bytes);
                        r.encode.push_back(ns);
                    }
                    r.bytes = total;
                }
                auto start = Clock::now();
                vector<float> dst(src.size());
                dispatch(dst.data());
                auto ns = elapsed(start);
                if (run > 4) r.read.push_back(ns);
                for (size_t i = 0; i < src.size(); ++i) {
                    require(isfinite(dst[i]));
                    r.error = max(r.error, abs(double(dst[i])-src[i]));
                }
            }
        }
        for (int id = 0; id < 2; ++id) {
            auto& r = trials[id];
            csv << sample << ',' << key << ',' << (id ? "zfp" : "sz3") << ',' << n
                << ',' << r.bytes << ',' << r.error;
            for (auto v : r.encode) csv << ',' << v;
            for (auto v : r.read) csv << ',' << v;
            csv << endl;
        }
    }
    require(plan.eof());
}
