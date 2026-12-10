// Unit tests of the engine internals: Philox, uniforms, linear algebra, log target, Newton,
// proposal density, and the scan composition law.
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "fixture.hpp"
#include "harness.hpp"
#include "linalg.hpp"
#include "model.hpp"
#include "newton.hpp"
#include "proposal.hpp"
#include "random.hpp"
#include "scan.hpp"
#include "status.hpp"
#include "suites.hpp"
#include "threads.hpp"

namespace tjtest {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

void test_philox_known_answers() {
  // Random123 kat_vectors for philox4x32 10, as listed in spec 10.1.
  struct Kat {
    tonjie::PhiloxBlock counter;
    tonjie::PhiloxKey key;
    tonjie::PhiloxBlock expected;
  };
  const Kat kats[] = {
      {{0u, 0u, 0u, 0u}, {0u, 0u}, {0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u}},
      {{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu},
       {0xffffffffu, 0xffffffffu},
       {0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu}},
      {{0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u},
       {0xa4093822u, 0x299f31d0u},
       {0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u}},
  };
  for (const Kat& kat : kats) {
    TJT_CHECK(tonjie::philox4x32_10(kat.counter, kat.key) == kat.expected);
  }
}

void test_uniform_conversion() {
  TJT_CHECK(tonjie::words_to_uniform(0u, 0u) == 0x1p-53);
  TJT_CHECK(tonjie::words_to_uniform(0xfffu, 0u) == 0x1p-53);
  TJT_CHECK(tonjie::words_to_uniform(0x1000u, 0u) == 1.5 * 0x1p-52);
  TJT_CHECK(tonjie::words_to_uniform(0xffffffffu, 0xffffffffu) == 1.0 - 0x1p-53);
  TJT_CHECK(tonjie::words_to_uniform(0u, 0x80000000u) == 0.5 + 0x1p-53);

  // Key split and counter layout of spec 10.2: counter (block, candidate, chain, purpose).
  const tonjie::Stream stream(0x0000000200000001ULL, 3u, 4u, 5u);
  const tonjie::PhiloxBlock x = tonjie::philox4x32_10({7u, 4u, 3u, 5u}, {1u, 2u});
  const std::array<double, 2> pair = stream.uniform_pair(7u);
  TJT_CHECK(pair[0] == tonjie::words_to_uniform(x[0], x[1]));
  TJT_CHECK(pair[1] == tonjie::words_to_uniform(x[2], x[3]));

  // The sequential normal reader matches the bulk fill, including an odd count.
  std::vector<double> bulk(7);
  tonjie::fill_normals(stream, bulk.size(), bulk.data());
  tonjie::NormalReader reader(stream);
  for (double value : bulk) TJT_CHECK(reader.next() == value);
}

void test_linear_algebra() {
  // A = L L^T with L = [2 0 0; 1 2 0; 1 1 2]; every step below is exact.
  const double a[9] = {4, 2, 2, 2, 5, 3, 2, 3, 6};
  const double expected[9] = {2, 1, 1, 0, 2, 1, 0, 0, 2};
  double l[9];
  TJT_CHECK(tonjie::cholesky(a, 3, l));
  for (int i = 0; i < 9; ++i) TJT_CHECK(l[i] == expected[i]);

  double forward[3] = {2, 5, 9};  // L * (1, 2, 3)
  tonjie::solve_lower(l, 3, forward);
  TJT_CHECK(forward[0] == 1 && forward[1] == 2 && forward[2] == 3);
  double back[3] = {7, 7, 6};  // L^T * (1, 2, 3)
  tonjie::solve_lower_transpose(l, 3, back);
  TJT_CHECK(back[0] == 1 && back[1] == 2 && back[2] == 3);

  const double indefinite[4] = {1, 2, 2, 1};
  const double zero[1] = {0};
  const double nan[1] = {std::numeric_limits<double>::quiet_NaN()};
  const double inf[1] = {kInf};
  TJT_CHECK(!tonjie::cholesky(indefinite, 2, l));
  TJT_CHECK(!tonjie::cholesky(zero, 1, l));
  TJT_CHECK(!tonjie::cholesky(nan, 1, l));
  TJT_CHECK(!tonjie::cholesky(inf, 1, l));
}

// A model with n = y.size() observations and the design `x` (column major).
tonjie::Model small_model(uint32_t family, const std::vector<double>& y,
                          const std::vector<double>& x, double prior_sd, double sigma,
                          ModelData& storage) {
  storage.y = y;
  storage.x = x;
  storage.fixed_prior_sd.assign(x.size() / y.size(), prior_sd);
  storage.model.abi_version = TJ_ABI_VERSION;
  storage.model.spec_version = TJ_SPEC_VERSION;
  storage.model.family = family;
  storage.model.n_obs = y.size();
  storage.model.n_coef = x.size() / y.size();
  storage.model.sigma = sigma;
  storage.bind();
  tonjie::Model model;
  tonjie::Error err;
  TJT_CHECK(tonjie::build_model(&storage.model, model, err) == TJ_OK);
  return model;
}

void test_log_target() {
  std::vector<double> eta(2);

  // Gaussian by hand: residuals -0.5 and 0.5, sigma 0.5, prior sd 2: L = -1 - 0.28125.
  ModelData gauss_data;
  const tonjie::Model gauss =
      small_model(TJ_FAMILY_GAUSSIAN, {1.0, 2.0}, {1.0, 1.0}, 2.0, 0.5, gauss_data);
  double beta = 1.5;
  TJT_CHECK(tonjie::log_target(gauss, &beta, eta.data()) == -1.28125);

  // log1pexp, both branches, against direct formulas where those are accurate.
  for (double t : {-30.0, -0.5, 0.0, 0.5, 30.0}) {
    const double direct = std::log(1.0 + std::exp(t));
    TJT_CHECK_MSG(std::fabs(tonjie::log1pexp(t) - direct) <= 1e-15 * std::fmax(1.0, direct),
                  show(t));
  }
  TJT_CHECK(tonjie::log1pexp(800.0) == 800.0);
  TJT_CHECK(tonjie::log1pexp(-800.0) == 0.0);

  // Bernoulli with |eta| = 800: the naive log(1 + exp(800)) would overflow, both branches
  // give ell = -800, and the prior is negligible.
  ModelData bern_data;
  const tonjie::Model bern =
      small_model(TJ_FAMILY_BERNOULLI, {1.0, 0.0}, {1.0, 1.0}, 1e10, 0.0, bern_data);
  for (double b : {800.0, -800.0}) {
    const double value = tonjie::log_target(bern, &b, eta.data());
    TJT_CHECK_MSG(std::fabs(value + 800.0) <= 1e-9, show(value));
  }
  // An infinite eta gives inf - inf, which rule 3 of spec section 5 maps to -inf.
  ModelData bern_wide_data;
  const tonjie::Model bern_wide =
      small_model(TJ_FAMILY_BERNOULLI, {1.0}, {10.0}, 1e10, 0.0, bern_wide_data);
  beta = 1e308;
  TJT_CHECK(tonjie::log_target(bern_wide, &beta, eta.data()) == -kInf);

  // Poisson: exp(eta) overflows to +inf, so ell and L are -inf.
  ModelData pois_data;
  const tonjie::Model pois = small_model(TJ_FAMILY_POISSON, {3.0}, {1.0}, 1e10, 0.0, pois_data);
  beta = 1000.0;
  TJT_CHECK(tonjie::log_target(pois, &beta, eta.data()) == -kInf);
  beta = 0.0;
  TJT_CHECK(tonjie::log_target(pois, &beta, eta.data()) == -1.0);

  // Non-finite coefficients give -inf without evaluating the formula.
  for (double b : {kInf, -kInf, std::numeric_limits<double>::quiet_NaN()}) {
    TJT_CHECK(tonjie::log_target(gauss, &b, eta.data()) == -kInf);
    TJT_CHECK(tonjie::log_target(pois, &b, eta.data()) == -kInf);
  }
}

void test_newton_on_fixtures() {
  for (const char* name : {"gaussian_ps", "bernoulli_ps", "poisson_offset"}) {
    const Fixture fixture = Fixture::load(name);
    const ModelData data = model_from_fixture(fixture);
    tonjie::Model model;
    tonjie::Error err;
    TJT_CHECK(tonjie::build_model(&data.model, model, err) == TJ_OK);
    tonjie::Mode mode;
    TJT_CHECK_MSG(tonjie::find_mode(model, 100, 1e-10, mode, err) == TJ_OK, err.message);
    if (mode.beta.size() != model.p) continue;

    // 0.5 (m - m*)^T Q* (m - m*) <= 1e-9 (spec 14.5).
    const std::size_t p = model.p;
    const std::vector<double>& expected = fixture.get("mode");
    const std::vector<double>& q = fixture.get("neg_hessian");
    double quad = 0.0;
    for (std::size_t j = 0; j < p; ++j) {
      for (std::size_t k = 0; k < p; ++k) {
        quad += (mode.beta[j] - expected[j]) * q[j + p * k] * (mode.beta[k] - expected[k]);
      }
    }
    TJT_CHECK_MSG(0.5 * quad <= 1e-9, std::string(name) + " " + show(0.5 * quad));

    // The factor reproduces Q = H(mode) to rounding.
    double worst = 0.0;
    for (std::size_t j = 0; j < p; ++j) {
      for (std::size_t k = 0; k <= j; ++k) {
        double s = 0.0;
        for (std::size_t m = 0; m <= k; ++m) s += mode.chol[j + p * m] * mode.chol[k + p * m];
        const double scale = std::sqrt(q[j + p * j] * q[k + p * k]);
        worst = std::fmax(worst, std::fabs(s - q[j + p * k]) / scale);
      }
    }
    TJT_CHECK_MSG(worst <= 1e-8, std::string(name) + " " + show(worst));
    if (model.family == TJ_FAMILY_GAUSSIAN) TJT_CHECK_EQ(mode.iterations, uint64_t{1});
  }
}

void test_log_q_at_mode() {
  const Fixture fixture = Fixture::load("bernoulli_ps");
  const ModelData data = model_from_fixture(fixture);
  tonjie::Model model;
  tonjie::Error err;
  TJT_CHECK(tonjie::build_model(&data.model, model, err) == TJ_OK);
  tonjie::Mode mode;
  TJT_CHECK(tonjie::find_mode(model, 100, 1e-10, mode, err) == TJ_OK);
  const std::size_t p = model.p;
  std::vector<double> scratch(p);

  for (double eps : {0.0, 0.1, 0.5}) {
    for (double c : {1.0, 2.0, 7.5}) {
      for (uint64_t nu : {uint64_t{1}, uint64_t{5}, uint64_t{1000}}) {
        const tonjie::Proposal proposal(mode.beta.data(), mode.chol.data(), p, nu, eps, c);
        const double value = proposal.log_q(mode.beta.data(), scratch.data());
        const double closed =
            eps == 0.0 ? 0.0
                       : tonjie::logsumexp(std::log1p(-eps),
                                           std::log(eps) - static_cast<double>(p) * std::log(c));
        TJT_CHECK_MSG(std::fabs(value - closed) <= 1e-14, show(value) + " vs " + show(closed));
      }
    }
  }
  TJT_CHECK(tonjie::logsumexp(-kInf, 3.0) == 3.0);
  TJT_CHECK(tonjie::logsumexp(3.0, -kInf) == 3.0);
  TJT_CHECK(tonjie::logsumexp(-kInf, -kInf) == -kInf);
  TJT_CHECK(std::fabs(tonjie::logsumexp(0.0, 0.0) - std::log(2.0)) <= 1e-16);
}

// Random summaries on a coarse grid, so exact ties and infinite weights are common.
class SummaryGenerator {
 public:
  explicit SummaryGenerator(uint64_t seed) : rng_(seed) {}

  double weight() {
    static const double grid[] = {-kInf, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, kInf};
    return grid[rng_() % 9];
  }

  // Candidate weight a and threshold b with a <= b, as spec 9.1 guarantees.
  void candidate(double& a, double& b) {
    static const double gaps[] = {0.0, 0.0, 0.5, 1.0, kInf};
    a = weight();
    b = a == -kInf ? weight() : a + gaps[rng_() % 5];
  }

  tonjie::Summary block(int32_t first_index) {
    const std::size_t length = 1 + rng_() % 4;
    tonjie::Summary total{};
    for (std::size_t i = 0; i < length; ++i) {
      double a = 0.0, b = 0.0;
      candidate(a, b);
      const tonjie::Summary single{b, a, first_index + static_cast<int32_t>(i)};
      total = i == 0 ? single : tonjie::compose(total, single);
      if (!(total.weight <= total.bound)) ++invariant_failures;
    }
    return total;
  }

  long invariant_failures = 0;

 private:
  std::mt19937_64 rng_;
};

struct State {
  int32_t index;
  double weight;
};

State apply(const tonjie::Summary& s, State x) {
  return x.weight <= s.bound ? State{s.index, s.weight} : x;
}

bool same(const tonjie::Summary& u, const tonjie::Summary& v) {
  return u.bound == v.bound && u.weight == v.weight && u.index == v.index;
}

void test_scan_composition() {
  SummaryGenerator gen(20261209);
  long mismatches = 0;
  for (int trial = 0; trial < 20000; ++trial) {
    const tonjie::Summary a = gen.block(1), b = gen.block(10), c = gen.block(20);
    const tonjie::Summary ab = tonjie::compose(a, b);
    const tonjie::Summary left = tonjie::compose(ab, c);
    const tonjie::Summary right = tonjie::compose(a, tonjie::compose(b, c));
    if (!(ab.weight <= ab.bound) || !(left.weight <= left.bound) || !same(left, right)) {
      ++mismatches;
    }
    const State x{-1, gen.weight()};
    const State composed = apply(left, x);
    const State stepwise = apply(c, apply(b, apply(a, x)));
    const State pair = apply(ab, x);
    const State pair_steps = apply(b, apply(a, x));
    if (composed.index != stepwise.index || composed.weight != stepwise.weight ||
        pair.index != pair_steps.index || pair.weight != pair_steps.weight) {
      ++mismatches;
    }
  }
  TJT_CHECK_EQ(mismatches, 0L);
  TJT_CHECK_EQ(gen.invariant_failures, 0L);

  // The counterexample of spec 9.2 is handled by the serial loop.
  const double a[2] = {5.0, 1.0}, b[2] = {5.0, 3.0};
  int32_t out[2];
  tonjie::imh_serial(a, b, 2.0, 2, out);
  TJT_CHECK(out[0] == 1 && out[1] == 1);
}

void test_serial_equals_chunked() {
  SummaryGenerator gen(77);
  for (std::size_t m : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{10},
                        std::size_t{257}, std::size_t{2000}}) {
    for (int rep = 0; rep < 20; ++rep) {
      std::vector<double> a(m), b(m);
      for (std::size_t t = 0; t < m; ++t) gen.candidate(a[t], b[t]);
      const double a0 = gen.weight();
      std::vector<int32_t> serial(m), chunked(m);
      tonjie::imh_serial(a.data(), b.data(), a0, m, serial.data());
      for (std::size_t chunks :
           {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{7}, m + 5}) {
        tonjie::Error err;
        TJT_CHECK(tonjie::imh_chunked(a.data(), b.data(), a0, m, chunks, 4, chunked.data(), err) ==
                  TJ_OK);
        TJT_CHECK_MSG(chunked == serial,
                      "m " + std::to_string(m) + " chunks " + std::to_string(chunks));
      }
    }
  }
}

void test_partition() {
  // Contiguous parts covering [0, n), sizes differing by at most one, larger parts first.
  for (std::size_t n : {std::size_t{1}, std::size_t{7}, std::size_t{100}}) {
    for (std::size_t parts = 1; parts <= n; ++parts) {
      const std::size_t first = tonjie::part_begin(n, parts, 1);
      const std::size_t last = n - tonjie::part_begin(n, parts, parts - 1);
      bool ok = tonjie::part_begin(n, parts, 0) == 0 && tonjie::part_begin(n, parts, parts) == n &&
                last >= 1 && first - last <= 1;
      for (std::size_t k = 1; k < parts; ++k) {
        const std::size_t begin = tonjie::part_begin(n, parts, k);
        const std::size_t size = tonjie::part_begin(n, parts, k + 1) - begin;
        ok = ok && size <= begin - tonjie::part_begin(n, parts, k - 1);
      }
      TJT_CHECK(ok);
    }
  }
  TJT_CHECK(tonjie::thread_count(0, 10) == 1);
  TJT_CHECK(tonjie::thread_count(1000000, 3) <= 3);
  TJT_CHECK(tonjie::thread_count(5, 0) == 1);
}

void test_workers_use_caller_fenv() {
  // Spec section 11: every worker computes in the calling thread's floating point state.
  // A new thread starts in the default rounding mode, so this fails without the fix.
#ifdef FE_UPWARD
  struct RestoreRounding {
    ~RestoreRounding() { std::fesetround(FE_TONEAREST); }
  } restore;
  if (std::fesetround(FE_UPWARD) != 0) return;  // mode not supported at run time
  const std::size_t n_items = 4;
  std::vector<int> seen(n_items, -1);
  tonjie::Error err;
  const tj_status status = tonjie::parallel_for(
      n_items, n_items,
      [&](std::size_t first, std::size_t last) {
        for (std::size_t i = first; i < last; ++i) seen[i] = std::fegetround();
      },
      err);
  TJT_CHECK(status == TJ_OK);
  TJT_CHECK(std::fegetround() == FE_UPWARD);  // the caller's state is left alone
  for (std::size_t i = 0; i < n_items; ++i) TJT_CHECK_EQ(seen[i], FE_UPWARD);
#endif
}

}  // namespace

void run_unit_tests() {
  test_philox_known_answers();
  test_uniform_conversion();
  test_linear_algebra();
  test_log_target();
  test_newton_on_fixtures();
  test_log_q_at_mode();
  test_scan_composition();
  test_serial_equals_chunked();
  test_partition();
  test_workers_use_caller_fenv();
}

}  // namespace tjtest
