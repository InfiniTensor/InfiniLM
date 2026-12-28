#include "v2/scheduler/cache_manager.hpp"
#include <cassert>
using namespace infinilm::v2;
int main() {
    CacheManager cache(4, 2, true);
    RequestState a, b;
    a.prompt_token_ids = b.prompt_token_ids = {1, 2, 3, 4, 5};
    a.max_new_tokens = b.max_new_tokens = 1;
    cache.attach_prefix(a);
    assert(cache.extend(a, 5));
    cache.attach_prefix(b);
    assert(!cache.extend(b, 5)); // no uncommitted pages can be shared
    a.num_committed_tokens = 5;
    cache.publish(a);
    cache.attach_prefix(b);
    assert(cache.extend(b, 5) && b.num_computed_tokens == 4);
    assert(b.block_table[0] == a.block_table[0] && b.block_table[2] != a.block_table[2]);
    cache.release(a);
    cache.release(b);
    b.prompt_token_ids = {1, 2, 3, 4};
    assert(cache.match(b) == 2);
    b.cache_salt = "tenant-b";
    assert(cache.match(b) == 0);
    b.max_new_tokens = 5;
    cache.attach_prefix(b);
    assert(cache.extend(b, 8)); // forces eviction
    assert(cache.match(a) == 0);
    cache.release(b);
    assert(cache.free_count() == 4);

    RequestState turn, followup;
    turn.prompt_token_ids = {1, 2, 3};
    turn.generated_token_ids = {4, 5, 6, 7, 8};
    assert(cache.extend(turn, 8));
    turn.num_computed_tokens = 8; // a successor may already be in flight
    turn.num_committed_tokens = 7;
    cache.publish(turn);
    auto pages = turn.block_table;
    cache.release(turn);
    followup.prompt_token_ids = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    cache.attach_prefix(followup);
    assert(followup.num_computed_tokens == 6); // mixed page [3,4] and reply page [5,6]
    pages.resize(3);
    assert(followup.block_table == pages);
    cache.release(followup);
    followup.prompt_token_ids[3] = 42;
    assert(cache.match(followup) == 2);
}
