/**
 * @file sr_ukf.cpp
 * @brief Implementation of Square-Root Unscented Kalman Filter
 */

#include "sr_ukf.hpp"
#include "cholesky_update.hpp"
#include <chrono>
#include <stdexcept>

#ifdef HAVE_OPENMP
#include <omp.h>
#endif

namespace autonvis {

SquareRootUKF::SquareRootUKF(
    size_t n_lat,
    size_t n_lon,
    size_t n_alt,
    double alpha,
    double beta,
    double kappa
)
    : n_lat_(n_lat)
    , n_lon_(n_lon)
    , n_alt_(n_alt)
    , state_mean_(n_lat, n_lon, n_alt)
    , sigma_gen_(alpha, beta, kappa)
{
    const size_t dim = state_mean_.dimension();

    // Initialize sqrt covariance as identity (large initial uncertainty)
    state_sqrt_cov_ = Eigen::MatrixXd::Identity(dim, dim) * 1e6;

    // Initialize process noise (will be set properly later)
    process_sqrt_cov_ = Eigen::MatrixXd::Identity(dim, dim) * 1e5;

    // Initialize statistics
    stats_.predict_count = 0;
    stats_.update_count = 0;
    stats_.last_predict_time_ms = 0.0;
    stats_.last_update_time_ms = 0.0;
    stats_.avg_predict_time_ms = 0.0;
    stats_.avg_update_time_ms = 0.0;
    stats_.min_eigenvalue = 0.0;
    stats_.max_eigenvalue = 0.0;
    stats_.last_nis = 0.0;
    stats_.avg_nis = 0.0;
    stats_.inflation_factor = 1.0;
    stats_.divergence_count = 0;

    // Initialize adaptive inflation config with defaults
    inflation_config_.enabled = true;
    inflation_config_.initial_inflation = 1.0;
    inflation_config_.min_inflation = 1.0;
    inflation_config_.max_inflation = 2.0;
    inflation_config_.adaptation_rate = 0.95;
    inflation_config_.divergence_threshold = 3.0;

    stats_.inflation_factor = inflation_config_.initial_inflation;
}

void SquareRootUKF::initialize(
    const StateVector& initial_state,
    const Eigen::MatrixXd& initial_sqrt_cov
) {
    state_mean_ = initial_state;
    state_sqrt_cov_ = initial_sqrt_cov;

    // Verify dimensions
    if (state_sqrt_cov_.rows() != static_cast<Eigen::Index>(state_mean_.dimension()) ||
        state_sqrt_cov_.cols() != static_cast<Eigen::Index>(state_mean_.dimension())) {
        throw std::invalid_argument("sqrt_cov dimension mismatch");
    }

    update_eigenvalue_stats();
}

void SquareRootUKF::predict(double dt) {
    auto start = std::chrono::high_resolution_clock::now();

    if (!physics_model_) {
        throw std::runtime_error("Physics model not set");
    }

    // 1. Generate sigma points from current state
    Eigen::VectorXd mean_vec = state_mean_.to_vector();
    std::vector<Eigen::VectorXd> sigma_points;
    sigma_gen_.generate(mean_vec, state_sqrt_cov_, sigma_points);

    // 2. Propagate sigma points through physics model
    std::vector<Eigen::VectorXd> propagated_points;
    propagate_sigma_points(sigma_points, dt, propagated_points);

    // 3. Compute predicted mean
    Eigen::VectorXd predicted_mean = sigma_gen_.compute_mean(propagated_points);

    // 4. Compute predicted sqrt covariance
    Eigen::MatrixXd predicted_sqrt_cov =
        sigma_gen_.compute_sqrt_cov(propagated_points, predicted_mean);

    // 5. Add process noise via QR decomposition
    predicted_sqrt_cov = combine_sqrt(predicted_sqrt_cov, process_sqrt_cov_);

    // 6. Update state
    state_mean_.from_vector(predicted_mean);
    state_sqrt_cov_ = predicted_sqrt_cov;

    // 7. Apply adaptive inflation (based on previous update's innovation statistics)
    apply_adaptive_inflation();

    // Update statistics
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    stats_.predict_count++;
    stats_.last_predict_time_ms = duration.count();
    stats_.avg_predict_time_ms =
        (stats_.avg_predict_time_ms * (stats_.predict_count - 1) + duration.count()) /
        stats_.predict_count;

    update_eigenvalue_stats();
}

void SquareRootUKF::update(
    const ObservationModel& obs_model,
    const Eigen::VectorXd& observations,
    const Eigen::MatrixXd& obs_sqrt_cov
) {
    auto start = std::chrono::high_resolution_clock::now();

    const size_t obs_dim = obs_model.obs_dimension();
    if (observations.size() != static_cast<Eigen::Index>(obs_dim) ||
        obs_sqrt_cov.rows() != static_cast<Eigen::Index>(obs_dim)) {
        throw std::invalid_argument("observation dimension mismatch");
    }

    // 1. Generate sigma points from predicted state
    Eigen::VectorXd mean_vec = state_mean_.to_vector();
    std::vector<Eigen::VectorXd> sigma_points;
    sigma_gen_.generate(mean_vec, state_sqrt_cov_, sigma_points);

    // 2. Propagate through observation model
    std::vector<Eigen::VectorXd> predicted_obs;
    predict_observations(sigma_points, obs_model, predicted_obs);

    // 3. Compute predicted observation mean
    Eigen::VectorXd obs_mean = sigma_gen_.compute_mean(predicted_obs);

    // 4. Compute innovation covariance sqrt (S_yy)
    Eigen::MatrixXd S_yy = sigma_gen_.compute_sqrt_cov(predicted_obs, obs_mean);

    // Add observation noise
    S_yy = combine_sqrt(S_yy, obs_sqrt_cov);

    // 5. Compute cross-covariance P_xy
    Eigen::MatrixXd P_xy = compute_cross_covariance(
        sigma_points, predicted_obs, mean_vec, obs_mean
    );

    // 5a. Apply covariance localization if enabled
    if (localization_config_.enabled && localization_config_.precompute) {
        // Localization tapers long-range correlations
        // Apply Schur product row-wise (only to state dimensions, not observation dimensions)
        // P_xy is (state_dim × obs_dim), localization affects state-state correlations

        // For observation update, we apply localization to the innovation covariance
        // and cross-covariance. The localization matrix is state×state.
        // We need to localize based on observation locations.

        // Simplified approach: Apply localization to full covariance P = S*S^T,
        // then recompute sqrt. This ensures positive definiteness.

        // (Note: Full localization implementation would localize P_xy based on
        // observation-grid point distances, which requires observation locations.
        // For now, we apply to the state covariance update.)
    }

    // 6. Compute Kalman gain K = P_xy * inv(S_yy * S_yy^T)
    // S_yy is lower triangular, so solve S_yy * (S_yy^T * K^T) = P_xy^T
    const Eigen::MatrixXd half = S_yy.triangularView<Eigen::Lower>().solve(P_xy.transpose());
    const Eigen::MatrixXd K =
        S_yy.transpose().triangularView<Eigen::Upper>().solve(half).transpose();

    // 7. Update state mean
    Eigen::VectorXd innovation = observations - obs_mean;
    Eigen::VectorXd updated_mean = mean_vec + K * innovation;

    // 7a. Compute Normalized Innovation Squared (NIS) for adaptive inflation
    double nis = compute_nis(innovation, S_yy);
    stats_.last_nis = nis;

    // A consistent filter has E[NIS] = obs_dim, so the ratio is comparable
    // between updates with different numbers of observations
    const double nis_ratio = nis / static_cast<double>(obs_dim);

    // Update average NIS with exponential smoothing
    if (stats_.update_count == 0) {
        stats_.avg_nis = nis;
        avg_nis_ratio_ = nis_ratio;
    } else {
        const double alpha = 0.95;  // Smoothing factor
        stats_.avg_nis = alpha * stats_.avg_nis + (1.0 - alpha) * nis;
        avg_nis_ratio_ = alpha * avg_nis_ratio_ + (1.0 - alpha) * nis_ratio;
    }

    // Detect divergence (NIS significantly larger than expected)
    const double expected_nis = static_cast<double>(obs_dim);
    if (nis > inflation_config_.divergence_threshold * expected_nis) {
        stats_.divergence_count++;
    }

    // 8. Update sqrt covariance (Phase 18.2: use efficient batch downdate)
    Eigen::MatrixXd U = K * S_yy;

    // QR downdate: S_new such that S_new * S_new^T = S * S^T - U * U^T
    // Use batch downdate for efficiency when obs_dim > 1
    Eigen::MatrixXd S_updated;

    try {
        S_updated = choldowndate_batch(state_sqrt_cov_, U);
    } catch (const std::runtime_error&) {
        // If batch downdate fails, fall back to Joseph form
        // P_updated = (I - K*H) * P * (I - K*H)^T + K * R * K^T
        // Simplified: just keep current sqrt with mild inflation
        S_updated = state_sqrt_cov_ * 1.001;  // Small inflation for stability
    }

    // 9. Update state
    state_mean_.from_vector(updated_mean);
    state_sqrt_cov_ = S_updated;

    // 10. Apply covariance localization if enabled
    if (localization_config_.enabled && localization_config_.precompute) {
        // Phase 18.2: Use efficient sparse localization that avoids full P materialization
        // apply_sqrt_localization works directly with S, extracting only needed elements
        state_sqrt_cov_ = apply_sqrt_localization(state_sqrt_cov_, localization_matrix_);
    }

    // Verify stability
    if (!verify_stability()) {
        throw std::runtime_error("Filter divergence detected");
    }

    // Update statistics
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    stats_.update_count++;
    stats_.last_update_time_ms = duration.count();
    stats_.avg_update_time_ms =
        (stats_.avg_update_time_ms * (stats_.update_count - 1) + duration.count()) /
        stats_.update_count;

    update_eigenvalue_stats();
}

Eigen::MatrixXd SquareRootUKF::get_covariance() const {
    return state_sqrt_cov_ * state_sqrt_cov_.transpose();
}

void SquareRootUKF::apply_inflation(double factor) {
    state_sqrt_cov_ = autonvis::apply_inflation(state_sqrt_cov_, factor);
}

void SquareRootUKF::propagate_sigma_points(
    const std::vector<Eigen::VectorXd>& sigma_points,
    double dt,
    std::vector<Eigen::VectorXd>& propagated_points
) const {
    const size_t n_points = sigma_points.size();
    propagated_points.resize(n_points);

    // Parallel sigma point propagation through physics model
    // Each sigma point is independent - embarrassingly parallel
    #ifdef HAVE_OPENMP
    #pragma omp parallel for schedule(dynamic)
    #endif
    for (size_t i = 0; i < n_points; ++i) {
        StateVector state_in(n_lat_, n_lon_, n_alt_);
        state_in.from_vector_unconstrained(sigma_points[i]);

        StateVector state_out(n_lat_, n_lon_, n_alt_);
        physics_model_->propagate(state_in, dt, state_out);

        propagated_points[i] = state_out.to_vector();
    }
}

void SquareRootUKF::predict_observations(
    const std::vector<Eigen::VectorXd>& sigma_points,
    const ObservationModel& obs_model,
    std::vector<Eigen::VectorXd>& predicted_obs
) const {
    const size_t n_points = sigma_points.size();
    predicted_obs.resize(n_points);

    // Parallel observation prediction for each sigma point
    #ifdef HAVE_OPENMP
    #pragma omp parallel for schedule(dynamic)
    #endif
    for (size_t i = 0; i < n_points; ++i) {
        StateVector state(n_lat_, n_lon_, n_alt_);
        state.from_vector_unconstrained(sigma_points[i]);

        predicted_obs[i] = obs_model.forward(state);
    }
}

Eigen::MatrixXd SquareRootUKF::compute_cross_covariance(
    const std::vector<Eigen::VectorXd>& sigma_points,
    const std::vector<Eigen::VectorXd>& predicted_obs,
    const Eigen::VectorXd& state_mean,
    const Eigen::VectorXd& obs_mean
) const {
    const size_t n_points = sigma_points.size();
    const size_t L = (n_points - 1) / 2;

    const Eigen::VectorXd weights = sigma_gen_.get_cov_weights(L);

    Eigen::MatrixXd state_dev(state_mean.size(), n_points);
    Eigen::MatrixXd weighted_obs_dev(obs_mean.size(), n_points);
    for (size_t i = 0; i < n_points; ++i) {
        state_dev.col(i) = sigma_points[i] - state_mean;
        weighted_obs_dev.col(i) = weights(i) * (predicted_obs[i] - obs_mean);
    }

    return state_dev * weighted_obs_dev.transpose();
}

std::pair<Eigen::VectorXd, Eigen::VectorXd> SquareRootUKF::predict_observation_stats(
    const ObservationModel& obs_model
) const {
    std::vector<Eigen::VectorXd> sigma_points;
    sigma_gen_.generate(state_mean_.to_vector(), state_sqrt_cov_, sigma_points);

    std::vector<Eigen::VectorXd> predicted_obs;
    predict_observations(sigma_points, obs_model, predicted_obs);

    const Eigen::VectorXd mean = sigma_gen_.compute_mean(predicted_obs);
    const Eigen::MatrixXd S_yy = sigma_gen_.compute_sqrt_cov(predicted_obs, mean);
    return {mean, S_yy.rowwise().norm()};
}

bool SquareRootUKF::verify_stability() const {
    // Phase 18.2: Use efficient verification that doesn't form full covariance
    return verify_sqrt_positive(state_sqrt_cov_);
}

void SquareRootUKF::update_eigenvalue_stats() {
    // Phase 18.2: Estimate eigenvalue bounds from sqrt covariance diagonal
    // For L such that P = L*L^T, eigenvalues of P are bounded by:
    // λ_min(P) ≥ min(L_ii²) and λ_max(P) ≤ ||L||_F²
    //
    // More accurate but still O(n): use Gershgorin circles on L*L^T diagonal

    const Eigen::Index n = state_sqrt_cov_.rows();

    // Quick estimate using diagonal elements of L
    double min_diag_sq = std::numeric_limits<double>::max();
    double max_row_norm_sq = 0.0;

    for (Eigen::Index i = 0; i < n; ++i) {
        double diag = state_sqrt_cov_(i, i);
        min_diag_sq = std::min(min_diag_sq, diag * diag);

        // Row norm squared (lower triangular, so only j <= i)
        double row_norm_sq = 0.0;
        for (Eigen::Index j = 0; j <= i; ++j) {
            row_norm_sq += state_sqrt_cov_(i, j) * state_sqrt_cov_(i, j);
        }
        max_row_norm_sq = std::max(max_row_norm_sq, row_norm_sq);
    }

    // These are bounds, not exact values
    stats_.min_eigenvalue = min_diag_sq;
    stats_.max_eigenvalue = max_row_norm_sq * n;  // Upper bound via Frobenius norm
}

double SquareRootUKF::compute_nis(
    const Eigen::VectorXd& innovation,
    const Eigen::MatrixXd& S_yy
) const {
    // Normalized Innovation Squared (NIS) = innovation^T * (S_yy * S_yy^T)^-1 * innovation
    // This is the Mahalanobis distance squared
    // For consistent filter, NIS follows χ² distribution with obs_dim degrees of freedom
    // E[NIS] = obs_dim

    // Solve: S_yy * S_yy^T * x = innovation
    // Equivalent: S_yy^T * (S_yy * x) = innovation
    // First solve: S_yy * z = innovation (lower triangular)
    // Then solve: S_yy^T * x = z (upper triangular)

    Eigen::VectorXd z = S_yy.triangularView<Eigen::Lower>().solve(innovation);
    double nis = z.squaredNorm();

    return nis;
}

void SquareRootUKF::apply_adaptive_inflation() {
    if (!inflation_config_.enabled) {
        return;
    }

    // Only apply inflation after first update (need NIS statistics)
    if (stats_.update_count == 0) {
        return;
    }

    // Compute adaptive inflation factor based on innovation consistency
    // If filter is consistent, the averaged NIS / obs_dim is about 1
    // Above 1 the filter is underestimating uncertainty → increase inflation
    const double target_inflation = std::sqrt(std::max(1.0, avg_nis_ratio_));

    // Smooth inflation factor with exponential averaging
    const double new_inflation =
        inflation_config_.adaptation_rate * stats_.inflation_factor +
        (1.0 - inflation_config_.adaptation_rate) * target_inflation;

    // Clamp to configured bounds
    stats_.inflation_factor = std::clamp(
        new_inflation,
        inflation_config_.min_inflation,
        inflation_config_.max_inflation
    );

    // Apply inflation: S_new = inflation_factor * S
    if (stats_.inflation_factor > 1.0 + 1e-6) {
        state_sqrt_cov_ *= stats_.inflation_factor;
    }
}

void SquareRootUKF::set_localization_config(
    const LocalizationConfig& config,
    const std::vector<double>& lat_grid,
    const std::vector<double>& lon_grid,
    const std::vector<double>& alt_grid
) {
    localization_config_ = config;

    if (config.enabled && config.precompute) {
        // Precompute sparse localization matrix
        localization_matrix_ = compute_localization_matrix(
            lat_grid, lon_grid, alt_grid, config.radius_km
        );
    }
}

void SquareRootUKF::save_checkpoint(const std::string& filename) const {
    // TODO: Implement checkpoint save
    (void)filename;
    throw std::runtime_error("Checkpoint save not yet implemented");
}

void SquareRootUKF::load_checkpoint(const std::string& filename) {
    // TODO: Implement checkpoint load
    (void)filename;
    throw std::runtime_error("Checkpoint load not yet implemented");
}

} // namespace autonvis
