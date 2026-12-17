#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <hip/hip_runtime_api.h>
static std::vector<const void*>& kernels() {
    static auto *v = new std::vector<const void*>;
    return *v;
}
extern "C" void __hipRegisterFunction(void **m, const void *fn, char *d, const char *name, unsigned lim, void *a, void *b, void *c, void *e, void *f) {
    static auto real = reinterpret_cast<decltype(&__hipRegisterFunction)>(dlsym(RTLD_NEXT,"__hipRegisterFunction"));
    if(!real) std::abort();
    real(m,fn,d,name,lim,a,b,c,e,f);
    Dl_info src{};
    if(dladdr(fn,&src) && src.dli_fname && std::strstr(src.dli_fname,"libinfini")) kernels().push_back(fn);
}
extern "C" int init_infini_kernels() {
    int count=0;
    for(auto fn: kernels()) {
        hipFuncAttributes attr{};
        auto err=hipFuncGetAttributes(&attr,fn);
        if(err!=hipSuccess) {std::fprintf(stderr,"attribute error %d\n",int(err));return -1;}
        count++;
    }
    return count;
}
