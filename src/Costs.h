#pragma once

#include "Info.h"
#include "Candidate.h"
#include "ChangepointResult.h"

#include <vector>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <limits>
#include <algorithm>
#include <optional>

namespace changepoint {

// Type alias for cost functions - returns ChangepointResult
using CostFunction = std::function<ChangepointResult(const Info&, const std::vector<double>&)>;

////////////////////////////////////////////////////////////////////////////////
// Direction of the candidates.
//
// A univariate detector keeps, for each side, only the candidates that can be optimal for a change in that
// direction, and tags them with it (Candidate::side): "right" for an increase, "left" for a decrease. A two-sided
// detector keeps one set of each. The pruning only guarantees the direction relative to the pre-change segment.
// With a known pre-change parameter theta0, the cost of a candidate must therefore be restricted to the post-change
// parameters on its side of theta0: the log-likelihood is concave in the natural parameter, so the restricted
// supremum is the unrestricted one when the post-change estimate is on that side, and 0 otherwise.
//
// Multivariate candidates are all tagged "right" and have no direction, so this applies to univariate detectors only.
inline bool has_directed_candidates(const Info& cs) {
  return dynamic_cast<const OneSideUnivariateInfo*>(&cs) != nullptr ||
         dynamic_cast<const UnivariateInfo*>(&cs) != nullptr;
}

// Whether the post-change estimate of a directed candidate is not on its side of theta0, so that its cost is 0.
// The estimate and theta0 are on the same scale (e.g. the mean, the rate per unit of clock, the proportion).
inline bool against_direction(const Candidate& c, double estimate, double theta0) {
  return (c.side == "left") ? (estimate >= theta0) : (estimate <= theta0);
}

////////////////////////////////////////////////////////////////////////////////
// Generic helper to construct a ChangepointResult from a helper that computes
// per-candidate costs. 'HelperFn' must have signature:
//   std::vector<double> helper(const std::vector<Candidate>&, const std::vector<double>& S_n, double n,
//                              const std::vector<double>& theta0, bool directed)
// where directed says whether the candidates carry a direction (see has_directed_candidates).
template <typename HelperFn>
inline ChangepointResult compute_from_helper(const Info& cs,
                                             const std::vector<double>& theta0,
                                             HelperFn helper) {
  ChangepointResult result;
  result.stopping_time = cs.n();

  const auto& candidates = cs.candidates();
  if (candidates.empty()) {
    result.changepoint = std::nullopt;
    result.stat = std::nullopt;
    return result;
  }

  const std::vector<double> vals = helper(candidates, cs.sn(), cs.n(), theta0, has_directed_candidates(cs));

  if (vals.empty()) {
    result.changepoint = std::nullopt;
    result.stat = std::nullopt;
    return result;
  }

  auto max_it = std::max_element(vals.begin(), vals.end());
  int max_idx = static_cast<int>(std::distance(vals.begin(), max_it));

  result.changepoint = candidates[max_idx].tau;
  result.stat = *max_it;
  return result;
}


////////////////////////////////////////////////////////////////////////////////
// Gaussian per-candidate cost helper (keeps math localized)
inline std::vector<double> compute_costs_gaussian_helper(
    const std::vector<Candidate>& candidates,
    const std::vector<double>& S_n,
    double n,
    const std::vector<double>& theta0,
    bool directed) {

  int K = static_cast<int>(candidates.size());
  std::vector<double> costs(K, -1e300);

  bool use_theta0 = !theta0.empty() && !std::isnan(theta0[0]);

  // Precompute term3 when no null hypothesis theta0 is provided
  double term3 = 0.0;
  if (!use_theta0 && n > 0) {
    for (double v : S_n) term3 += (v * v) / static_cast<double>(n);
  }

  for (int i = 0; i < K; ++i) {
    const Candidate& c = candidates[i];
    double tau = c.tau;
    const auto& S_i = c.st;
    auto right_len = n - tau;

    // Without theta0 a change needs a pre-change segment (tau > 0); with theta0 known, a change before the first
    // observation (tau = 0) is a candidate, as for the other families.
    if ((!use_theta0 && tau <= 0) || right_len <= 0 || n <= 0) {
      costs[i] = 0.0;
      continue;
    }

    // the mean of the segment, against the known mean theta0
    if (use_theta0 && directed && against_direction(c, (S_n[0] - S_i[0]) / right_len, theta0[0])) {
      costs[i] = 0.0;
      continue;
    }

    double cost = 0.0;
    if (!use_theta0) {
      double term1 = 0.0;
      for (double v : S_i) term1 += v * v;
      term1 /= static_cast<double>(tau);

      double term2 = 0.0;
      for (size_t j = 0; j < S_n.size(); ++j) {
        double d = S_n[j] - S_i[j];
        term2 += d * d;
      }
      term2 /= static_cast<double>(right_len);

      cost = term1 + term2 - term3;
    } else {
      double sum = 0.0;
      for (size_t j = 0; j < S_n.size(); ++j) {
        double d = S_n[j] - S_i[j] - right_len * theta0[j];
        sum += d * d;
      }
      cost = sum / static_cast<double>(right_len);
    }

    costs[i] = std::isnan(cost) ? 0.0 : cost;
  }

  return costs;
}

////////////////////////////////////////////////////////////////////////////////
// Top-level wrapper for Gaussian
inline ChangepointResult compute_costs_gaussian(const Info& cs, const std::vector<double>& theta0) {
  return compute_from_helper(cs, theta0, compute_costs_gaussian_helper);
}

////////////////////////////////////////////////////////////////////////////////
// Poisson per-candidate cost helper
inline std::vector<double> compute_costs_poisson_helper(
    const std::vector<Candidate>& candidates,
    const std::vector<double>& S_n,
    double n,
    const std::vector<double>& theta0,
    bool directed) {

  // sup over the rate of the log-likelihood of counts st over a clock of length tau
  auto max_l = [](const std::vector<double>& st, double tau) -> double {
    if (tau <= 0) return 0.0;
    double acc = 0.0;
    bool any_nan = false;
    for (double v : st) {
      if (v < 0.0) { // negative counts are invalid
        any_nan = true;
        continue;
      }
      if (v == 0.0) continue; // no events: the supremum, as the rate goes to 0, is 0
      double rate = v / static_cast<double>(tau);
      double term = -v + v * std::log(rate);
      if (std::isnan(term)) { any_nan = true; }
      else acc += term;
    }
    return any_nan ? std::numeric_limits<double>::quiet_NaN() : acc;
  };

  int K = static_cast<int>(candidates.size());
  std::vector<double> costs(K, -1e300);

  bool use_theta0 = !theta0.empty() && !std::isnan(theta0[0]);

  double term3 = 0.0;
  if (!use_theta0 && n > 0) {
    term3 = max_l(S_n, n);
  }

  for (int i = 0; i < K; ++i) {
    const Candidate& c = candidates[i];
    double tau = c.tau;
    const auto& S_i = c.st;
    auto right_len = n - tau;

    if (right_len <= 0) {
      costs[i] = 0.0;
      continue;
    }

    // the rate per unit of clock of the segment, against the known rate theta0
    if (use_theta0 && directed && against_direction(c, (S_n[0] - S_i[0]) / right_len, theta0[0])) {
      costs[i] = 0.0;
      continue;
    }

    double cost = 0.0;
    if (!use_theta0) {
      double term1 = max_l(S_i, tau);

      std::vector<double> diff(S_n.size());
      for (size_t j = 0; j < S_n.size(); ++j) diff[j] = S_n[j] - S_i[j];

      double term2 = max_l(diff, right_len);

      if (std::isnan(term1) || std::isnan(term2) || std::isnan(term3)) {
        cost = std::numeric_limits<double>::quiet_NaN();
      } else {
        cost = term1 + term2 - term3;
      }
    } else {
      std::vector<double> diff(S_n.size());
      for (size_t j = 0; j < S_n.size(); ++j) diff[j] = S_n[j] - S_i[j];

      double term2 = max_l(diff, right_len);

      bool any_nan = false;
      double null_val = 0.0;
      for (size_t j = 0; j < S_n.size(); ++j) {
        double th = (j < theta0.size()) ? theta0[j] : std::numeric_limits<double>::quiet_NaN();
        if (!(th > 0.0)) { any_nan = true; continue; } // log undefined
        double contrib = -static_cast<double>(right_len) * th + diff[j] * std::log(th);
        if (std::isnan(contrib)) any_nan = true;
        else null_val += contrib;
      }

      if (std::isnan(term2) || any_nan) {
        cost = std::numeric_limits<double>::quiet_NaN();
      } else {
        cost = term2 - null_val;
      }
    }

    costs[i] = std::isnan(cost) ? 0.0 : cost;
  }

  return costs;
}

////////////////////////////////////////////////////////////////////////////////
// Top-level wrapper for Poisson
inline ChangepointResult compute_costs_poisson(const Info& cs, const std::vector<double>& theta0) {
  return compute_from_helper(cs, theta0, compute_costs_poisson_helper);
}


////////////////////////////////////////////////////////////////////////////////
// Bernoulli per-candidate cost helper
inline std::vector<double> compute_costs_bernoulli_helper(
    const std::vector<Candidate>& candidates,
    const std::vector<double>& S_n,
    double n,
    const std::vector<double>& theta0,
    bool directed) {

  // helper: compute max log-likelihood for a vector of successes `st`
  // where each element is number of successes in a block of length `tau`.
  auto max_l = [](const std::vector<double>& st, double tau) -> double {
    if (tau <= 0) return 0.0;
    double acc = 0.0;
    bool any_nan = false;
    for (double v : st) {
      // invalid counts
      if (v < 0.0 || v > static_cast<double>(tau)) { any_nan = true; break; }

      // handle edge cases where p_hat == 0 or p_hat == 1 to avoid log(0)
      if (v == 0.0) {
        // contribution = 0*log(0) + tau*log(1) -> 0 in the limit
        continue;
      } else if (v == static_cast<double>(tau)) {
        // contribution = tau*log(1) + 0*log(0) -> 0 in the limit
        continue;
      } else {
        double p = v / static_cast<double>(tau);
        double term = v * std::log(p) + (static_cast<double>(tau) - v) * std::log(1.0 - p);
        if (std::isnan(term)) { any_nan = true; break; }
        acc += term;
      }
    }
    return any_nan ? std::numeric_limits<double>::quiet_NaN() : acc;
  };

  int K = static_cast<int>(candidates.size());
  std::vector<double> costs(K, -1e300);

  bool use_theta0 = !theta0.empty() && !std::isnan(theta0[0]);

  // Precompute term3 (MLE log-lik for whole sample) when no null provided
  double term3 = 0.0;
  if (!use_theta0 && n > 0) {
    term3 = max_l(S_n, n);
  }

  for (int i = 0; i < K; ++i) {
    const Candidate& c = candidates[i];
    double tau = c.tau;
    const auto& S_i = c.st;
    auto right_len = n - tau;

    if (right_len <= 0) {
      costs[i] = 0.0;
      continue;
    }

    // the proportion of successes in the segment, against the known probability theta0
    if (use_theta0 && directed && against_direction(c, (S_n[0] - S_i[0]) / right_len, theta0[0])) {
      costs[i] = 0.0;
      continue;
    }

    double cost = 0.0;
    if (!use_theta0) {
      double term1 = max_l(S_i, tau);

      std::vector<double> diff(S_n.size());
      for (size_t j = 0; j < S_n.size(); ++j) diff[j] = S_n[j] - S_i[j];

      double term2 = max_l(diff, right_len);

      if (std::isnan(term1) || std::isnan(term2) || std::isnan(term3)) {
        cost = std::numeric_limits<double>::quiet_NaN();
      } else {
        cost = term1 + term2 - term3;
      }
    } else {
      // compute alternative MLE log-lik (term2) and null log-lik (null_val)
      std::vector<double> diff(S_n.size());
      for (size_t j = 0; j < S_n.size(); ++j) diff[j] = S_n[j] - S_i[j];

      double term2 = max_l(diff, right_len);

      bool any_nan = false;
      double null_val = 0.0;
      for (size_t j = 0; j < S_n.size(); ++j) {
        double th = (j < theta0.size()) ? theta0[j] : std::numeric_limits<double>::quiet_NaN();
        // theta must be strictly between 0 and 1 for log to be defined in general
        if (!(th > 0.0 && th < 1.0)) { any_nan = true; continue; }

        double k = diff[j];
        double contrib = 0.0;
        // handle k == 0 or k == right_len to avoid log(0) but those contributions
        // reduce to the finite pieces:
        if (k == 0.0) {
          // contrib = 0*log(th) + right_len*log(1-th)
          contrib = static_cast<double>(right_len) * std::log(1.0 - th);
        } else if (k == static_cast<double>(right_len)) {
          // contrib = right_len*log(th) + 0*log(1-th)
          contrib = static_cast<double>(right_len) * std::log(th);
        } else {
          contrib = k * std::log(th) + (static_cast<double>(right_len) - k) * std::log(1.0 - th);
        }

        if (std::isnan(contrib)) any_nan = true;
        else null_val += contrib;
      }

      if (std::isnan(term2) || any_nan) {
        cost = std::numeric_limits<double>::quiet_NaN();
      } else {
        cost = term2 - null_val;
      }
    }

    costs[i] = std::isnan(cost) ? 0.0 : cost;
  }

  return costs;
}

////////////////////////////////////////////////////////////////////////////////
// Top-level wrapper for Bernoulli
inline ChangepointResult compute_costs_bernoulli(const Info& cs, const std::vector<double>& theta0) {
  return compute_from_helper(cs, theta0, compute_costs_bernoulli_helper);
}

////////////////////////////////////////////////////////////////////////////////
// Gamma per-candidate cost helper
// shape: user-specified known shape parameter (k > 0)
// Log-likelihood contribution used:  -right_len * shape * log(theta) - diff * (1/theta)
// so theta (and theta0) is the scale, and the mean is shape * theta.
static inline std::vector<double> compute_costs_gamma_impl(
    const std::vector<Candidate>& candidates,
    const std::vector<double>& S_n,
    double n,
    const std::vector<double>& theta0,
    bool directed,
    double shape) {

  if (!(shape > 0.0)) {
    throw std::invalid_argument("Gamma shape parameter must be > 0");
  }

  // helper: compute max log-likelihood (using the MLE for theta) for a vector of sums `st`
  // where each element is the sum of observations in a block of length `tau`.
  auto max_l = [shape](const std::vector<double>& st, double tau) -> double {
    if (tau <= 0) return 0.0;
    double acc = 0.0;
    bool any_nan = false;
    for (double v : st) {
      // For the parameterization assumed by the user, v must be > 0 to form theta_hat
      if (!(v > 0.0)) { any_nan = true; break; }

      // MLE for theta under the model used: theta_hat = v / (tau * shape)
      double theta_hat = v / (static_cast<double>(tau) * shape);

      if (!(theta_hat > 0.0)) { any_nan = true; break; }

      // contribution: -tau * shape * log(theta_hat) - v * (1/theta_hat)
      double term = -static_cast<double>(tau) * shape * std::log(theta_hat) - v * (1.0 / theta_hat);

      if (std::isnan(term)) { any_nan = true; break; }
      acc += term;
    }
    return any_nan ? std::numeric_limits<double>::quiet_NaN() : acc;
  };

  int K = static_cast<int>(candidates.size());
  std::vector<double> costs(K, -1e300);

  bool use_theta0 = !theta0.empty() && !std::isnan(theta0[0]);

  double term3 = 0.0;
  if (!use_theta0 && n > 0) {
    term3 = max_l(S_n, n);
  }

  for (int i = 0; i < K; ++i) {
    const Candidate& c = candidates[i];
    double tau = c.tau;
    const auto& S_i = c.st;
    auto right_len = n - tau;

    if (right_len <= 0) {
      costs[i] = 0.0;
      continue;
    }

    // the scale estimate of the segment, against the known scale theta0
    if (use_theta0 && directed && against_direction(c, (S_n[0] - S_i[0]) / (right_len * shape), theta0[0])) {
      costs[i] = 0.0;
      continue;
    }

    double cost = 0.0;
    if (!use_theta0) {
      double term1 = max_l(S_i, tau);

      std::vector<double> diff(S_n.size());
      for (size_t j = 0; j < S_n.size(); ++j) diff[j] = S_n[j] - S_i[j];

      double term2 = max_l(diff, right_len);

      if (std::isnan(term1) || std::isnan(term2) || std::isnan(term3)) {
        cost = std::numeric_limits<double>::quiet_NaN();
      } else {
        cost = term1 + term2 - term3;
      }
    } else {
      std::vector<double> diff(S_n.size());
      for (size_t j = 0; j < S_n.size(); ++j) diff[j] = S_n[j] - S_i[j];

      double term2 = max_l(diff, right_len);

      bool any_nan = false;
      double null_val = 0.0;
      for (size_t j = 0; j < S_n.size(); ++j) {
        double th = (j < theta0.size()) ? theta0[j] : std::numeric_limits<double>::quiet_NaN();

        // theta must be > 0 for the log and reciprocal to be defined
        if (!(th > 0.0)) { any_nan = true; continue; }

        double ksum = diff[j];
        // null contribution: -right_len * shape * log(th) - diff * (1/th)
        double contrib = -static_cast<double>(right_len) * shape * std::log(th) - ksum * (1.0 / th);

        if (std::isnan(contrib)) any_nan = true;
        else null_val += contrib;
      }

      if (std::isnan(term2) || any_nan) {
        cost = std::numeric_limits<double>::quiet_NaN();
      } else {
        cost = term2 - null_val;
      }
    }

    costs[i] = std::isnan(cost) ? 0.0 : cost;
  }

  return costs;
}

////////////////////////////////////////////////////////////////////////////////
// Top-level wrapper for Gamma: binds the shape parameter and calls compute_from_helper
inline ChangepointResult compute_costs_gamma(const Info& cs,
                                             const std::vector<double>& theta0,
                                             double shape) {
  // lambda captures the shape and matches the HelperFn signature expected by compute_from_helper
  auto helper = [shape](const std::vector<Candidate>& candidates,
                        const std::vector<double>& S_n,
                        double n,
                        const std::vector<double>& theta0_inner,
                        bool directed) {
    return compute_costs_gamma_impl(candidates, S_n, n, theta0_inner, directed, shape);
  };
  return compute_from_helper(cs, theta0, helper);
}


} // namespace changepoint
