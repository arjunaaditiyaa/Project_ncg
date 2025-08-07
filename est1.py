import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.linalg import cholesky, inv, eigh
from sklearn.covariance import LedoitWolf


class MarketManifold:
    def __init__(self, symbols, period="1y", interval="1d"):
        self.symbols = symbols
        self.prices = self._fetch_data(period, interval)
        self.log_returns = self._calculate_log_returns()
        self.mu = self._calculate_drift()
        self.sigma = self._calculate_volatility()
        self.cov_matrix = self._calculate_covariance()

    def _fetch_data(self, period, interval):
        tickers = yf.Tickers(" ".join(self.symbols))
        data = {sym: tickers.tickers[sym].history(period=period, interval=interval)["Close"].dropna()
                for sym in self.symbols}
        return data

    def _calculate_log_returns(self):
        log_returns = {sym: np.log(prices / prices.shift(1)).dropna() for sym, prices in self.prices.items()}
        common_index = self.prices[self.symbols[0]].index
        for sym in self.symbols[1:]:
            common_index = common_index.intersection(self.prices[sym].index)
        aligned_returns = np.array([log_returns[sym].reindex(common_index, fill_value=0) for sym in self.symbols])
        return aligned_returns

    def _calculate_drift(self):
        return np.mean(self.log_returns, axis=1)

    def _calculate_volatility(self):
        return np.std(self.log_returns, axis=1)

    def _calculate_covariance(self):
        return np.cov(self.log_returns)

    def simulate_milstein(self, T, dt, initial_prices):
        n_steps = int(T / dt)
        n_assets = len(self.symbols)
        prices = np.zeros((n_steps + 1, n_assets))
        prices[0, :] = initial_prices

        S_t = initial_prices
        mu = self.mu
        sigma_diag = np.diag(self.sigma)

        for i in range(n_steps):
            dW = np.random.normal(0, np.sqrt(dt), n_assets)
            milstein_term = 0.5 * sigma_diag @ sigma_diag @ (dW ** 2 - dt)
            dS = S_t * (mu * dt + sigma_diag @ dW + milstein_term)
            S_t = S_t + dS
            prices[i + 1, :] = S_t
        return prices


class PortfolioSpace:
    def __init__(self, allocations, market_manifold):
        self.allocations = allocations
        self.market_manifold = market_manifold
        self.symbols = market_manifold.symbols
        self.weights = self._get_weights()
        self.value = self._get_total_value()

    def _get_weights(self):
        weights_dict = {sym: self.allocations.get(sym, 0.0) for sym in self.symbols}
        total = sum(weights_dict.values())
        if total == 0:
            return np.array([0.0] * len(self.symbols))
        return np.array([weights_dict[sym] / total for sym in self.symbols])

    def _get_total_value(self):
        return sum(self.allocations.values())

    def geometric_flow(self):
        mu_vector = self.market_manifold.mu
        return self.weights @ mu_vector

    def risk_tensor_norm(self):
        cov_matrix = self.market_manifold.cov_matrix
        weights_vector = self.weights
        port_variance = weights_vector.T @ cov_matrix @ weights_vector
        return np.sqrt(port_variance)

    def operator_risk_metric(self, cov_matrix=None):
        if cov_matrix is None:
            cov_matrix = self.market_manifold.cov_matrix
        weights_vector = self.weights
        risk_operator = cholesky(cov_matrix, lower=True)
        risk_vector = risk_operator @ weights_vector
        risk_magnitude = np.linalg.norm(risk_vector)
        return risk_magnitude, risk_vector

    def mlmc_risk_solver(self, L=5, N_0=1000, T=1.0, dt_max=0.1):
        dt_l = [dt_max / (2 ** l) for l in range(L)]
        N_l = [N_0 * 4 ** (L - l) for l in range(L)]

        risk_estimate = 0

        n_assets = len(self.symbols)
        initial_prices = np.ones(n_assets)
        simulations_coarse = [self.market_manifold.simulate_milstein(T, dt_l[0], initial_prices)[-1, :]
                              for _ in range(N_l[0])]
        returns_coarse = np.log(simulations_coarse / initial_prices)
        cov_coarse = np.cov(returns_coarse.T)
        risk_coarse, _ = self.operator_risk_metric(cov_matrix=cov_coarse)
        risk_estimate += risk_coarse

        for l in range(1, L):
            n_samples = N_l[l]
            dt_fine = dt_l[l]
            dt_coarse = dt_l[l - 1]

            sim_fine = [self.market_manifold.simulate_milstein(T, dt_fine, initial_prices)[-1, :]
                        for _ in range(n_samples)]
            sim_coarse = [self.market_manifold.simulate_milstein(T, dt_coarse, initial_prices)[-1, :]
                          for _ in range(n_samples)]

            returns_fine = np.log(sim_fine / initial_prices)
            returns_coarse = np.log(sim_coarse / initial_prices)

            cov_fine = np.cov(returns_fine.T)
            cov_coarse = np.cov(returns_coarse.T)

            risk_fine, _ = self.operator_risk_metric(cov_matrix=cov_fine)
            risk_coarse, _ = self.operator_risk_metric(cov_matrix=cov_coarse)

            delta_l = (risk_fine - risk_coarse) / n_samples
            risk_estimate += delta_l
        return risk_estimate


class MarketSpectralTriple:
    def __init__(self, symbols, period="1y", interval="1d"):
        self.symbols = symbols
        self.data = self._fetch_data(period, interval)
        self.log_returns = self._calculate_log_returns()
        self.n = len(self.symbols)

        lw = LedoitWolf()
        lw.fit(self.log_returns.T)
        self.cov_matrix = lw.covariance_
        self.precision_matrix = lw.precision_

        self.dirac_operator = self._construct_dirac_operator()

    def _fetch_data(self, period, interval):
        tickers = yf.Tickers(" ".join(self.symbols))
        data = {sym: tickers.tickers[sym].history(period=period, interval=interval)["Close"].dropna()
                for sym in self.symbols}
        return data

    def _calculate_log_returns(self):
        log_returns = {sym: np.log(prices / prices.shift(1)).dropna() for sym, prices in self.data.items()}
        common_index = self.data[self.symbols[0]].index
        for sym in self.symbols[1:]:
            common_index = common_index.intersection(self.data[sym].index)
        aligned_returns = np.array([log_returns[sym].reindex(common_index, fill_value=0) for sym in self.symbols])
        return aligned_returns

    def _construct_dirac_operator(self):
        D = self.precision_matrix
        return (D + D.T) / 2

    def compute_ncg_risk(self):
        D_risk_free = np.eye(self.n)
        diff_D = self.dirac_operator - D_risk_free
        diff_D_squared = diff_D @ diff_D
        eigenvalues, _ = eigh(diff_D_squared)
        spectral_distance = np.sqrt(np.sum(eigenvalues))
        return spectral_distance


class MarketStructuralDrift:
    def __init__(self, symbols, window=30, period="2y", interval="1d"):
        self.symbols = symbols
        self.window = window
        self.period = period
        self.interval = interval
        self.full_data = self._fetch_full_data()
        self.dates = self.full_data[self.symbols[0]].index
        self.spectral_history = {}

    def _fetch_full_data(self):
        tickers = yf.Tickers(" ".join(self.symbols))
        data = {sym: tickers.tickers[sym].history(period=self.period, interval=self.interval)["Close"].dropna()
                for sym in self.symbols}
        return data

    def compute_structural_drift(self):
        dates = self.dates
        drift_scores = []
        for i in range(len(dates) - self.window):
            end_date = dates[i + self.window - 1]
            current_window = self.full_data_slice(i, i + self.window)

            st_current = self._build_st_from_window(current_window)
            current_risk = st_current.compute_ncg_risk()
            self.spectral_history[end_date] = current_risk

            if i > 0:
                previous_window = self.full_data_slice(i - 1, i + self.window - 1)
                st_prev = self._build_st_from_window(previous_window)
                dirac_diff = st_current.dirac_operator - st_prev.dirac_operator
                drift = np.linalg.norm(dirac_diff, 'fro')
                drift_scores.append(drift)
        return drift_scores, list(self.spectral_history.keys()), list(self.spectral_history.values())

    def _build_st_from_window(self, window_data):
        class TempST:
            def __init__(self, data):
                self.log_returns = self._calculate_log_returns(data)
                lw = LedoitWolf()
                lw.fit(self.log_returns.T)
                self.precision_matrix = lw.precision_
                self.dirac_operator = self.precision_matrix
                self.n = len(data)

            def _calculate_log_returns(self, data):
                log_returns_list = [np.log(prices / prices.shift(1)).dropna() for prices in data.values()]
                common_index = data[list(data.keys())[0]].index
                for prices in data.values():
                    common_index = common_index.intersection(prices.index)
                aligned_returns = np.array([ret.reindex(common_index, fill_value=0) for ret in log_returns_list])
                return aligned_returns

            def compute_ncg_risk(self):
                D_risk_free = np.eye(self.n)
                diff_D = self.dirac_operator - D_risk_free
                diff_D_squared = diff_D @ diff_D
                eigenvalues, _ = eigh(diff_D_squared)
                spectral_distance = np.sqrt(np.sum(eigenvalues))
                return spectral_distance

        return TempST(window_data)

    def full_data_slice(self, start_idx, end_idx):
        return {sym: self.full_data[sym].iloc[start_idx:end_idx] for sym in self.symbols}


def convergence_analysis(portfolio, num_trials=5, initial_dt=0.1):
    dts = [initial_dt / (2 ** k) for k in range(num_trials)]
    errors = []
    ref_dt = dts[-1] / 2
    n_assets = len(portfolio.symbols)
    num_ref_sims = 5000
    initial_prices = np.ones(n_assets)
    ref_sim_matrix = np.zeros((num_ref_sims, n_assets))
    for i in range(num_ref_sims):
        ref_sim = portfolio.market_manifold.simulate_milstein(1.0, ref_dt, initial_prices)
        ref_sim_matrix[i, :] = ref_sim[-1, :]

    ref_log_returns = np.log(ref_sim_matrix / initial_prices)
    ref_cov = np.cov(ref_log_returns.T)
    ref_risk, _ = portfolio.operator_risk_metric(cov_matrix=ref_cov)

    for dt in dts:
        num_simulations = 1000
        sim_matrix = np.zeros((num_simulations, n_assets))
        for i in range(num_simulations):
            sim = portfolio.market_manifold.simulate_milstein(1.0, dt, initial_prices)
            sim_matrix[i, :] = sim[-1, :]
        sim_log_returns = np.log(sim_matrix / initial_prices)
        sim_cov = np.cov(sim_log_returns.T)
        sim_risk, _ = portfolio.operator_risk_metric(cov_matrix=sim_cov)
        errors.append(np.abs(sim_risk - ref_risk))

    plt.figure(figsize=(10, 6))
    plt.loglog(dts, errors, 'o-', label='Observed Error')
    polyfit = np.polyfit(np.log(dts), np.log(errors), 1)
    plt.loglog(dts, np.exp(polyfit[1]) * np.array(dts) ** 1.0, '--', label=f'Theoretical Order O(dt^1)')
    plt.xlabel('Time Step ($\\Delta t$)')
    plt.ylabel('Error ($| \\text{Risk}_{\\Delta t} - \\text{Risk}_{\\text{ref}} |$)')
    plt.title('Convergence Analysis of Milstein Discretization')
    plt.legend()
    plt.grid(True)
    plt.show()


def run_combined_analysis():
    assets = ['BTC-USD', 'ETH-USD', 'SOL-USD']
    allocations = {'BTC-USD': 5000, 'ETH-USD': 3000, 'SOL-USD': 2000}

    print("--- Framework 1: Manifold, Operator-Valued Risk & MLMC ---")
    market_manifold = MarketManifold(assets)
    portfolio_space = PortfolioSpace(allocations, market_manifold)
    op_risk_norm, _ = portfolio_space.operator_risk_metric()
    tensor_norm = portfolio_space.risk_tensor_norm()
    mlmc_risk = portfolio_space.mlmc_risk_solver()

    print("\n--- Framework 2: NCG Spectral Triple Analysis ---")
    market_st = MarketSpectralTriple(assets)
    ncg_risk = market_st.compute_ncg_risk()
    drift_analyzer = MarketStructuralDrift(assets, window=60)
    drift_scores, ncg_risk_dates, ncg_risk_values = drift_analyzer.compute_structural_drift()

    print("\n--- Comparative Analysis of Risk Metrics ---")
    print(f"Traditional Std Dev (Risk Tensor Norm): {tensor_norm:.5f}")
    print(f"Operator-Valued Risk Metric: {op_risk_norm:.5f}")
    print(f"MLMC Solver Estimate: {mlmc_risk:.5f}")
    print(f"NCG Spectral Distance Risk Metric: {ncg_risk:.5f}")

    print("\n--- Insights from Framework 1 ---")
    print("This framework provides a detailed view of risk through stochastic simulation.")
    print(
        "The convergence analysis and MLMC solver are powerful tools for validating numerical accuracy and reducing computational cost.")

    print("\n--- Insights from Framework 2 ---")
    print("This framework redefines risk as a geometric property of the market's structure.")
    print("The NCG metric measures how the market's dependencies deviate from a risk-free state.")
    print(
        "The structural drift analysis tracks the evolution of these fundamental dependencies over time, offering a novel form of market analysis.")

    print("\n--- Visualizing Results ---")

    plt.figure(figsize=(8, 6))
    plt.title('Comparison: Manifold Operator Risk vs. Traditional Std Dev')
    labels = ['Traditional Std Dev', 'Operator-Valued Risk']
    values = [tensor_norm, op_risk_norm]
    plt.bar(labels, values, color=['skyblue', 'salmon'])
    plt.ylabel('Risk Value')
    plt.grid(axis='y', linestyle='--')
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.title('Comparison of All Risk Metrics')
    labels = ['Traditional Std Dev', 'Operator-Valued Risk', 'NCG Spectral Distance']
    values = [tensor_norm, op_risk_norm, ncg_risk]
    plt.bar(labels, values, color=['blue', 'orange', 'green'])
    plt.ylabel('Risk Value')
    plt.grid(axis='y', linestyle='--')
    plt.show()

    convergence_analysis(portfolio_space)

    fig, ax1 = plt.subplots(figsize=(12, 6))
    color = 'tab:blue'
    ax1.set_xlabel('Date')
    ax1.set_ylabel('NCG Risk Metric', color=color)
    ax1.plot(ncg_risk_dates, ncg_risk_values, color=color, label='NCG Risk Metric')
    ax1.tick_params(axis='y', labelcolor=color)

    if drift_scores:
        ax2 = ax1.twinx()
        color = 'tab:orange'
        ax2.set_ylabel('Structural Drift', color=color)
        ax2.plot(ncg_risk_dates[1:], drift_scores, color=color, label='Structural Drift')
        ax2.tick_params(axis='y', labelcolor=color)

    fig.tight_layout()
    plt.title('Market Structural Dynamics: NCG Risk and Drift')
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    run_combined_analysis()