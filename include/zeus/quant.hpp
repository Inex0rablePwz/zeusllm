// ZeusLLM — декодеры квантизованных блоков (эталон на CPU, fp32-выход).
// Форматы блоков — стандартные квантованные форматы GGUF (Q4_K/Q6_K/Q8_0/IQ*); декодеры для ZeusLLM.
#pragma once

#include <cstdint>

#include "zeus/gguf.hpp"

namespace zeus {

// IEEE half -> float (программно, без F16C).
float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);

// Декодирует n_elements значений типа t из data в out (n_elements должен быть кратен блоку).
// Возвращает число записанных элементов или 0, если тип не поддержан.
uint64_t dequant_row(GgufType t, const uint8_t* data, uint64_t n_elements, float* out);

// Число элементов, которое можно декодировать (для проверки размера).
inline uint64_t dequant_supported_elements(GgufType t, uint64_t n_elements) {
    TypeTraits tr = gguf_type_traits(t);
    if (tr.block == 0) return 0;
    return n_elements - (n_elements % tr.block);
}

}  // namespace zeus
