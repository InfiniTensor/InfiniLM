#include "v2/scheduler/schedule_policy.hpp"
#include <cassert>
using namespace infinilm::v2;
int main() {
    CacheManager cache(4, 2, true);
    auto cold = std::make_shared<RequestState>(), hot = std::make_shared<RequestState>();
    cold->prompt_token_ids = {7, 8, 9};
    hot->prompt_token_ids = {1, 2, 3};
    cache.attach_prefix(*hot);
    assert(cache.extend(*hot, 3));
    hot->num_committed_tokens = 3;
    cache.publish(*hot);
    cache.release(*hot);
    std::deque<std::shared_ptr<RequestState>> q = {cold, hot};
    assert(*SchedulePolicy("fcfs").next(q, cache) == cold);
    assert(*SchedulePolicy("lpm").next(q, cache) == hot);
    hot->cache_salt = "isolated";
    assert(*SchedulePolicy("lpm").next(q, cache) == cold);
}
