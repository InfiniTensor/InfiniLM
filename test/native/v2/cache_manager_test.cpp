#include "v2/scheduler/cache_manager.hpp"
#include <cassert>
using namespace infinilm::v2;
int main() {
    CacheManager cache(4, 2, true);
    RequestState a, b;
    a.prompt_token_ids = b.prompt_token_ids = {1, 2, 3, 4, 5};
    a.max_new_tokens = b.max_new_tokens = 1;
    assert(cache.admit(a));
    assert(!cache.admit(b)); // no uncommitted pages can be shared
    a.num_committed_tokens = 5;
    cache.publish(a);
    assert(cache.admit(b) && b.num_computed_tokens == 4);
    assert(b.block_table[0] == a.block_table[0] && b.block_table[2] != a.block_table[2]);
    cache.release(a);
    cache.release(b);
    b.prompt_token_ids = {1, 2, 3, 4};
    assert(cache.match(b) == 2);
    b.cache_salt = "tenant-b";
    assert(cache.match(b) == 0);
    b.max_new_tokens = 5;
    assert(cache.admit(b)); // forces eviction
    assert(cache.match(a) == 0);
    cache.release(b);
    assert(cache.free_count() == 4);
}
