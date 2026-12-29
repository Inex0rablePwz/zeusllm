#include <cstdlib>
#define ZCHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); std::abort(); } } while (0)
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "zeus/gguf.hpp"

using namespace zeus;

static void put32(std::vector<uint8_t>& b, uint32_t v) {
    uint8_t* p = reinterpret_cast<uint8_t*>(&v); b.insert(b.end(), p, p + 4);
}
static void put64(std::vector<uint8_t>& b, uint64_t v) {
    uint8_t* p = reinterpret_cast<uint8_t*>(&v); b.insert(b.end(), p, p + 8);
}
static void putstr(std::vector<uint8_t>& b, const std::string& s) {
    put64(b, s.size()); b.insert(b.end(), s.begin(), s.end());
}

int main() {
    // Синтетический GGUF v3: 1 KV (general.architecture="test"), 1 тензор F32 2x2.
    std::vector<uint8_t> b;
    b.insert(b.end(), {'G', 'G', 'U', 'F'});
    put32(b, 3);
    put64(b, 1);  // tensors
    put64(b, 1);  // kv
    putstr(b, "general.architecture");
    put32(b, 8 /*STRING*/);
    putstr(b, "test");
    // tensor info
    putstr(b, "w");
    put32(b, 2);
    put64(b, 2); put64(b, 2);
    put32(b, 0 /*F32*/);
    put64(b, 0);
    // выравнивание до 32
    while (b.size() % 32) b.push_back(0);
    // данные: 4 float
    float vals[4] = {1.f, 2.f, 3.f, 4.f};
    const uint8_t* vp = reinterpret_cast<const uint8_t*>(vals);
    b.insert(b.end(), vp, vp + sizeof(vals));

    const std::string path = "/tmp/zeus_test.gguf";
    { std::ofstream f(path, std::ios::binary); f.write(reinterpret_cast<const char*>(b.data()), b.size()); }

    GgufFile f(path);
    ZCHECK(f.version() == 3);
    ZCHECK(f.tensors().size() == 1);
    ZCHECK(f.get_string("general.architecture") == "test");
    const auto& t = f.tensors()[0];
    ZCHECK(t.name == "w");
    ZCHECK(t.dims.size() == 2 && t.dims[0] == 2 && t.dims[1] == 2);
    ZCHECK(t.type == GgufType::F32 && t.n_elements == 4 && t.n_bytes == 16);
    const float* d = reinterpret_cast<const float*>(f.tensor_data(t));
    ZCHECK(d[0] == 1.f && d[3] == 4.f);
    std::remove(path.c_str());
    std::printf("test_gguf: OK\n");
    return 0;
}
