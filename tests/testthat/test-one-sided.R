library(testthat)
library(focus)

# ---------------------------------------------------------------------------
# Univariate detectors against a brute-force maximum over every changepoint.
#
# A one-sided detector keeps only the candidates that can be optimal for a change
# in its direction, but the cost of each candidate is the supremum over every
# post-change parameter. With a known pre-change parameter theta0, the cost must
# therefore be 0 for a candidate whose post-change estimate is on the other side
# of theta0. These tests compare the whole path of the statistic with the brute
# force, for changes in both directions and no change, so that a two-sided cost
# on a one-sided detector cannot pass unnoticed (it only shows where the
# statistic is small, not in the detections).
#
# The brute force uses the package's conventions: the statistic is the
# log-likelihood ratio (twice it for the Gaussian), the time is the clock of the
# lambda weights, a change after k observations has tau = lambda_1 + ... + lambda_k,
# and for the gamma, theta0 is the scale (the mean is shape * theta0).
# ---------------------------------------------------------------------------

# Maximised log-likelihood of a segment with sum s and clock length l
seg_loglik <- function(family, s, l, shape) {
  switch(family,
    gaussian  = s^2 / l,
    poisson   = ifelse(s > 0, s * log(s / l) - s, 0),
    bernoulli = ifelse(s > 0, s * log(s / l), 0) +
      ifelse(l - s > 0, (l - s) * log(1 - s / l), 0),
    gamma     = -l * shape * log(s / (l * shape)) - l * shape
  )
}

# Log-likelihood of the segment at theta0
seg_loglik0 <- function(family, s, l, theta0, shape) {
  switch(family,
    gaussian  = 2 * theta0 * s - l * theta0^2,
    poisson   = s * log(theta0) - l * theta0,
    bernoulli = s * log(theta0) + (l - s) * log(1 - theta0),
    gamma     = -l * shape * log(theta0) - s / theta0
  )
}

# Estimate of the parameter on the segment, on the scale of theta0
seg_estimate <- function(family, s, l, shape) {
  if (family == "gamma") s / (l * shape) else s / l
}

# The statistic at every time: the maximum over all changes of the likelihood
# ratio, keeping only the increases (side "right"), the decreases ("left") or
# both ("both", the two-sided detector)
brute_force_path <- function(y, lambda, family, side, theta0 = NULL, shape = 1) {
  S <- c(0, cumsum(y))
  L <- c(0, cumsum(lambda))
  vapply(seq_along(y), function(t) {
    # with theta0 known, a change before the first observation (k = 0) is a candidate
    k <- if (is.null(theta0)) seq_len(t - 1) else 0:(t - 1)
    d <- S[t + 1] - S[k + 1]
    l <- L[t + 1] - L[k + 1]
    if (is.null(theta0)) {
      cost <- seg_loglik(family, S[k + 1], L[k + 1], shape) + seg_loglik(family, d, l, shape) -
        seg_loglik(family, S[t + 1], L[t + 1], shape)
      up <- seg_estimate(family, d, l, shape) > seg_estimate(family, S[k + 1], L[k + 1], shape)
    } else {
      cost <- seg_loglik(family, d, l, shape) - seg_loglik0(family, d, l, theta0, shape)
      up <- seg_estimate(family, d, l, shape) > theta0
    }
    keep <- switch(side, right = up, left = !up, both = rep(TRUE, length(k)))
    max(0, cost[keep])
  }, numeric(1))
}

package_path <- function(y, lambda, family, side, theta0 = NULL, shape = NULL) {
  det <- if (side == "both") detector_create(type = "univariate")
         else detector_create(type = "univariate_one_sided", side = side)
  vapply(seq_along(y), function(t) {
    detector_update(det, y[t], lambda = lambda[t])
    get_statistics(det, family = family, theta0 = theta0, shape = shape)$stat
  }, numeric(1))
}

# Streams of length 2 * m from a family, with the parameter going from theta0 to
# theta1 at m (theta1 = theta0 is no change). Poisson and Gaussian observations
# are generated with the clock: y ~ Poisson(lambda * theta), N(lambda * theta, lambda).
one_sided_settings <- list(
  gaussian  = list(theta0 = 0,   up = 0.8, down = -0.8, lambda = TRUE,
                   rgen = function(m, th, lam) rnorm(m, lam * th, sqrt(lam))),
  poisson   = list(theta0 = 1,   up = 2,   down = 0.3,  lambda = TRUE,
                   rgen = function(m, th, lam) rpois(m, lam * th)),
  bernoulli = list(theta0 = 0.3, up = 0.6, down = 0.1,  lambda = FALSE,
                   rgen = function(m, th, lam) rbinom(m, 1, th)),
  gamma     = list(theta0 = 1,   up = 2,   down = 0.5,  lambda = FALSE, shape = 2,
                   rgen = function(m, th, lam) rgamma(m, shape = 2, scale = th))
)

make_stream <- function(s, theta1, m = 100) {
  lambda <- if (s$lambda) runif(2 * m, 0.2, 2) else rep(1, 2 * m)
  y <- c(s$rgen(m, s$theta0, lambda[seq_len(m)]), s$rgen(m, theta1, lambda[m + seq_len(m)]))
  list(y = y, lambda = lambda)
}

test_that("univariate statistics match the brute force: every family, side and change, theta0 known and unknown (seed 2026)", {
  set.seed(2026)
  for (family in names(one_sided_settings)) {
    s <- one_sided_settings[[family]]
    shape <- s$shape
    for (change in c("none", "up", "down")) {
      theta1 <- switch(change, none = s$theta0, up = s$up, down = s$down)
      st <- make_stream(s, theta1)
      for (side in c("right", "left", "both")) {
        for (known in c(TRUE, FALSE)) {
          theta0 <- if (known) s$theta0
          expect_equal(
            package_path(st$y, st$lambda, family, side, theta0, shape),
            brute_force_path(st$y, st$lambda, family, side, theta0, if (is.null(shape)) 1 else shape),
            tolerance = 1e-8,
            info = sprintf("family = %s, change = %s, side = %s, theta0 %s",
                           family, change, side, if (known) "known" else "unknown")
          )
        }
      }
    }
  }
})

test_that("one-sided detectors with a known theta0 stay at 0 on data in the other direction", {
  stat_of <- function(y, side, family, theta0, shape = NULL) {
    det <- detector_create(type = "univariate_one_sided", side = side)
    for (v in y) detector_update(det, v)
    get_statistics(det, family = family, theta0 = theta0, shape = shape)$stat
  }
  # an increase seen by a detector of decreases (the two-sided value is 9 log 3 - 9 + 3)
  expect_equal(stat_of(c(3, 3, 3), "left", "poisson", theta0 = 1), 0)
  expect_equal(stat_of(c(-1, -1, -1), "right", "gaussian", theta0 = 0), 0)
  expect_equal(stat_of(c(0, 1, 0, 0), "right", "bernoulli", theta0 = 0.5), 0)
  expect_equal(stat_of(c(0.5, 0.5), "right", "gamma", theta0 = 1, shape = 2), 0)
  expect_equal(stat_of(c(5, 5), "left", "gamma", theta0 = 1, shape = 2), 0)
})

test_that("Poisson: a segment without events scores its likelihood ratio", {
  det <- detector_create(type = "univariate_one_sided", side = "left")
  for (i in 1:5) detector_update(det, 0)
  r <- get_statistics(det, family = "poisson", theta0 = 1)
  expect_equal(r$stat, 5)          # theta0 * L, the change being before the first observation
  expect_equal(r$changepoint, 0)

  # unknown pre-change rate: events, then none
  y <- c(3, 4, 2, 0, 0, 0, 0)
  det <- detector_create(type = "univariate_one_sided", side = "left")
  for (v in y) detector_update(det, v)
  expect_equal(get_statistics(det, family = "poisson")$stat,
               tail(brute_force_path(y, rep(1, 7), "poisson", "left"), 1))
})

test_that("offline one-sided statistics match the online ones with a known theta0 (seed 7)", {
  set.seed(7)
  Y <- c(rpois(60, 1), rpois(60, 0.4))
  for (side in c("right", "left")) {
    off <- focus_offline(Y, threshold = Inf, type = "univariate_one_sided", family = "poisson",
                         theta0 = 1, side = side)
    expect_equal(as.numeric(off$stat), package_path(Y, rep(1, length(Y)), "poisson", side, 1),
                 info = side)
  }
})
