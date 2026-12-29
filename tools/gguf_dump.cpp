// zeus-gguf — просмотр GGUF: метаданные, тензоры, типы (GGUF-ридер ZeusLLM).
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <string>

#include "zeus/gguf.hpp"

using namespace zeus;

static std::string val_to_str(const Value& v, size_t max_len = 120) {
    auto clip = [&](std::string s) {
        for (char& c : s) if (c == '\n' || c == '\r') c = ' ';
        if (s.size() > max_len) s = s.substr(0, max_len) + "...";
        return s;
    };
    switch (v.type) {
        case ValueType::UINT8: case ValueType::UINT16: case ValueType::UINT32: case ValueType::UINT64:
            return std::to_string(v.u64());
        case ValueType::INT8: case ValueType::INT16: case ValueType::INT32: case ValueType::INT64:
            return std::to_string(std::get<int64_t>(v.data));
        case ValueType::BOOL: return std::get<bool>(v.data) ? "true" : "false";
        case ValueType::FLOAT32: case ValueType::FLOAT64: {
            char buf[64]; std::snprintf(buf, sizeof(buf), "%g", v.as_double()); return buf;
        }
        case ValueType::STRING: return clip("\"" + v.str() + "\"");
        case ValueType::ARRAY: {
            const Array& a = v.array();
            std::string s = "[len=" + std::to_string(a.count()) + " ";
            if (a.elem_type == ValueType::STRING) {
                for (size_t i = 0; i < a.strings.size() && i < 4; ++i) {
                    if (i) s += ", ";
                    s += clip(a.strings[i]);
                }
                if (a.strings.size() > 4) s += ", ...";
            } else {
                s += "(scalar type=" + std::to_string(static_cast<int>(a.elem_type)) + ")";
            }
            return s + "]";
        }
    }
    return "?";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "zeus-gguf <model.gguf> [--kv] [--tensors] [--types] [--tensor NAME] [--limit N]\n");
        return 2;
    }
    std::string path = argv[1];
    bool show_kv = false, show_tensors = false, show_types = false;
    std::string one_tensor;
    size_t limit = 25;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--kv") show_kv = true;
        else if (a == "--tensors") show_tensors = true;
        else if (a == "--types") show_types = true;
        else if (a == "--tensor" && i + 1 < argc) one_tensor = argv[++i];
        else if (a == "--limit" && i + 1 < argc) limit = static_cast<size_t>(std::stoull(argv[++i]));
    }
    try {
        GgufFile f(path);
        std::printf("file: %s (%.2f GiB, version %u, data_offset=%llu)\n", path.c_str(),
                    f.file_size() / 1073741824.0, f.version(), (unsigned long long)f.data_offset());
        std::printf("kv: %zu, tensors: %zu\n", f.kv().size(), f.tensors().size());
        std::string arch = f.get_string("general.architecture");
        std::printf("architecture: %s, name: %s\n", arch.c_str(), f.get_string("general.name").c_str());
        std::printf("alignment: %llu\n", (unsigned long long)f.get_u64("general.alignment", 32));

        if (show_types) {
            std::map<std::string, std::pair<uint64_t, uint64_t>> st;
            for (const auto& t : f.tensors()) st[gguf_type_traits(t.type).name].first++;
            for (const auto& t : f.tensors()) st[gguf_type_traits(t.type).name].second += t.n_bytes;
            std::printf("\n== tensor types ==\n");
            for (const auto& [name, v] : st)
                std::printf("  %-10s count=%-5llu bytes=%.2f GiB\n", name.c_str(),
                            (unsigned long long)v.first, v.second / 1073741824.0);
        }
        if (show_kv) {
            std::printf("\n== metadata ==\n");
            for (const auto& [k, v] : f.kv()) std::printf("  %s = %s\n", k.c_str(), val_to_str(v).c_str());
        }
        if (show_tensors || !one_tensor.empty()) {
            std::printf("\n== tensors ==\n");
            size_t shown = 0;
            for (const auto& t : f.tensors()) {
                if (!one_tensor.empty() && t.name != one_tensor) continue;
                std::string dims;
                for (size_t i = 0; i < t.dims.size(); ++i) dims += (i ? "x" : "") + std::to_string(t.dims[i]);
                std::printf("  %-48s %-8s %-18s off=%-12llu bytes=%llu\n", t.name.c_str(),
                            gguf_type_traits(t.type).name, dims.c_str(), (unsigned long long)t.offset,
                            (unsigned long long)t.n_bytes);
                if (++shown >= limit && one_tensor.empty()) { std::printf("  ... (limit %zu)\n", limit); break; }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
