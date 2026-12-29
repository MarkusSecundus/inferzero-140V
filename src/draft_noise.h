// The random numbers of an answer, known before its tokens are drawn (ARC_DRAFT_NOISE; docs/qwen4-decode-log.md,
// "More drafts accepted at temperature 1"). The sampler (tools/sampler.h) takes the token with the largest
// log p + gumbel(key, place, token): each token with exactly its probability p, as a draw from the distribution does
// (the Gumbel-max trick). The drafter (zero/engine_drafters.h noise_pick) adds the same numbers to its own guess of
// log p, so where the model has several good tokens it sees which of them this place's numbers favour. The answer
// cannot depend on the drafts: its numbers follow from the seed, the place and the token alone.
//
// The method is not ours. It is from
//   Guanning Zeng and Andrea Zanette, "Speculative Decoding Is Less Speculative Than You Think", 2026,
//   https://arxiv.org/abs/2611.27891
// the drafter shown the sampler's Gumbel numbers, its score softmax((alpha d + T g) / sigma) (their equation 3) and
// that score as the confidence that steers the drafting, the numbers keyed by seed, place and token, and the proof
// that the output is the target's own. Written here from the paper's description; no code taken. Drafts that share
// the sampler's randomness, so that the output depends on the seed alone, go back to
//   Majid Daliri, Christopher Musco and Ananda Theertha Suresh, "Coupling without Communication and Drafter-Invariant
//   Speculative Decoding", 2024, https://arxiv.org/abs/2408.07978
// For the Gumbel-max trick the first paper cites Maddison, Tarlow and Minka, "A* Sampling", 2014,
//   https://arxiv.org/abs/1411.0030
#pragma once
#include <cmath>
#include <cstdint>

namespace draft_noise {

// (the mixing step of splitmix64.c by Sebastiano Vigna, 2015, public domain: https://prng.di.unimi.it/splitmix64.c)
inline uint64_t mix(uint64_t x) {
  x ^= x >> 30, x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 27, x *= 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// token `tok` at the answer's place `place` (0: its first token) under `key` (a request's own)
inline double gumbel(uint64_t key, uint64_t place, int tok) {
  const uint64_t row = mix(key + 0x9E3779B97F4A7C15ull * (place + 1));
  const uint64_t h = mix(row + 0xD1B54A32D192ED03ull * ((uint64_t)(uint32_t)tok + 1));
  const double u = ((double)(h >> 12) + 0.5) * (1.0 / 4503599627370496.0);  // (2^52 steps, never 0 nor 1)
  return -std::log(-std::log(u));
}

// What a drafter needs to know of a request's sampler: the next token it drafts is the answer's number `place`
struct View {
  bool on = false;
  uint64_t key = 0, place = 0;
  float temperature = 1.0f;
};

}  // namespace draft_noise
