// Persistent worker pool behind parallel_for.
#include <condition_variable>
#include <mutex>

#include "common.h"

namespace {

class Pool {
public:
    explicit Pool(int workers) {
        for (int t = 1; t <= workers; ++t) threads_.emplace_back([this, t] { loop(t); });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> g(m_);
            quit_ = true;
        }
        wake_.notify_all();
        for (auto& t : threads_) t.join();
    }
    int workers() const { return (int)threads_.size(); }
    void run(size_t n, size_t chunk, int helpers, const std::function<void(int, size_t, size_t)>& f) {
        {
            std::lock_guard<std::mutex> g(m_);
            f_ = &f, n_ = n, chunk_ = chunk, next_ = 0;
            tickets_ = running_ = helpers;
        }
        if (helpers == workers()) wake_.notify_all();
        else for (int k = 0; k < helpers; ++k) wake_.notify_one();
        work(0);
        std::unique_lock<std::mutex> g(m_);
        done_.wait(g, [this] { return running_ == 0; });
    }

private:
    void work(int t) {
        for (;;) {
            const size_t b = next_.fetch_add(chunk_);
            if (b >= n_) return;
            (*f_)(t, b, b + chunk_ < n_ ? b + chunk_ : n_);
        }
    }
    void loop(int t) {
        std::unique_lock<std::mutex> g(m_);
        for (;;) {
            wake_.wait(g, [this] { return quit_ || tickets_ > 0; });
            if (quit_) return;
            --tickets_;
            g.unlock();
            work(t);
            g.lock();
            if (--running_ == 0) done_.notify_one();
        }
    }
    std::vector<std::thread> threads_;
    std::mutex m_;
    std::condition_variable wake_, done_;
    const std::function<void(int, size_t, size_t)>* f_ = nullptr;
    size_t n_ = 0, chunk_ = 1;
    std::atomic<size_t> next_{0};
    int tickets_ = 0, running_ = 0;
    bool quit_ = false;
};

}  // namespace

void parallel_for(size_t n, size_t chunk, const std::function<void(int, size_t, size_t)>& f) {
    if (n == 0) return;
    const size_t parts = (n + chunk - 1) / chunk;
    if (g_threads <= 1 || parts <= 1) {
        f(0, 0, n);
        return;
    }
    static Pool pool(g_threads - 1);
    pool.run(n, chunk, (int)std::min<size_t>(parts - 1, pool.workers()), f);
}
