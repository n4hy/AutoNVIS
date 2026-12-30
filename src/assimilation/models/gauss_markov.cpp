/**
 * @file gauss_markov.cpp
 * @brief Implementation of Gauss-Markov perturbation model
 */

#include "physics_model.hpp"
#include <cmath>
#include <stdexcept>

namespace autonvis {

GaussMarkovModel::GaussMarkovModel(
    double correlation_time,
    double process_noise_std
)
    : correlation_time_(correlation_time)
    , process_noise_std_(process_noise_std)
{
}

void GaussMarkovModel::set_background(
    const Eigen::VectorXd& background_from,
    const Eigen::VectorXd& background_to
) {
    if (background_from.size() != background_to.size()) {
        throw std::invalid_argument("background dimension mismatch");
    }
    if ((background_from.array() <= 0.0).any()) {
        throw std::invalid_argument("background must be positive");
    }
    background_from_ = background_from;
    background_to_ = background_to;
}

double GaussMarkovModel::correlation_coefficient(double dt) const {
    return std::exp(-dt / correlation_time_);
}

void GaussMarkovModel::propagate(
    const StateVector& state_in,
    double dt,
    StateVector& state_out
) const {
    const Eigen::VectorXd x_in = state_in.to_vector();
    if (background_from_.size() == 0) {
        state_out.from_vector_unconstrained(x_in);
        return;
    }
    if (background_from_.size() != x_in.size()) {
        throw std::invalid_argument("background dimension mismatch");
    }

    const double phi = correlation_coefficient(dt);
    const Eigen::ArrayXd ratio = x_in.array() / background_from_.array();
    const Eigen::VectorXd x_out =
        (background_to_.array() * (1.0 + phi * (ratio - 1.0))).matrix();

    // Convert back to state
    state_out.from_vector_unconstrained(x_out);
}

} // namespace autonvis
