import time
import numpy as np
import pandas as pd
from numba import njit, prange


@njit(parallel=True, fastmath=True)
def evaluate_smnlms_numba(
    tau_arr, beta_arr, n_arr, sigmanu2_arr, sigmax2_arr,
    number_of_iterations, number_of_last_iterations, number_of_repeats
):
    total_combinations = len(tau_arr)
    mse = np.zeros(total_combinations, dtype=np.float64)
    msd = np.zeros(total_combinations, dtype=np.float64)
    pup = np.zeros(total_combinations, dtype=np.float64)

    inv_denom = 1.0 / (number_of_repeats * number_of_last_iterations)
    steady_start = number_of_iterations - number_of_last_iterations

    for idx in prange(total_combinations):
        tau = tau_arr[idx]
        beta = beta_arr[idx]
        n_filter = int(n_arr[idx])
        sigmanu2 = sigmanu2_arr[idx]
        sigmax2 = sigmax2_arr[idx]

        sqrt_sigmax2 = np.sqrt(sigmax2)
        sqrt_sigmanu2 = np.sqrt(sigmanu2)
        gamma = np.sqrt(tau * sigmanu2)

        mse_acc = 0.0
        msd_acc = 0.0
        pup_acc = 0.0

        for _ in range(number_of_repeats):
            wk = np.zeros(n_filter, dtype=np.float64)
            w0 = np.random.randn(n_filter)
            x = sqrt_sigmax2 * np.random.randn(number_of_iterations + n_filter - 1)

            for k in range(n_filter, number_of_iterations + n_filter - 1):
                iteration = k - n_filter + 1

                # Calcula yk = wk^T xk, dk_clean = w0^T xk e s_k = ||xk||^2 em uma única passada
                yk = 0.0
                dk_clean = 0.0
                sk = 0.0
                for i in range(n_filter):
                    x_val = x[k - i]
                    yk += wk[i] * x_val
                    dk_clean += w0[i] * x_val
                    sk += x_val * x_val

                dk = dk_clean + sqrt_sigmanu2 * np.random.randn()
                ek = dk - yk

                if abs(ek) > gamma and sk > 0.0:
                    step = (beta / sk) * ek
                    for i in range(n_filter):
                        wk[i] += step * x[k - i]

                    if iteration > steady_start:
                        pup_acc += inv_denom

                if iteration > steady_start:
                    norm_diff_sq = 0.0
                    for i in range(n_filter):
                        diff = wk[i] - w0[i]
                        norm_diff_sq += diff * diff
                    msd_acc += norm_diff_sq * inv_denom
                    mse_acc += (ek * ek) * inv_denom

        mse[idx] = mse_acc
        msd[idx] = msd_acc
        pup[idx] = pup_acc

    return mse, msd, pup


if __name__ == '__main__':
    tau_vector = np.linspace(0.1, 2.5, 5)
    beta_vector = np.linspace(0.1, 1.0, 10)
    n_vector = np.array([5, 10, 20, 30, 40], dtype=np.int64)
    sigmanu2_vector = np.power(10.0, np.arange(-5, 1, 1), dtype=float)  # 10^-5 até 10^0
    sigmax2_vector = np.power(10.0, np.arange(-1, 3, 1), dtype=float)   # 10^-1 até 10^2

    number_of_iterations = 1500
    number_of_last_iterations = 300
    number_of_repeats = 20

    # Gera todas as combinações em arrays 1D para paralelizar 100% dos núcleos
    grid = np.meshgrid(
        tau_vector, beta_vector, n_vector, sigmanu2_vector, sigmax2_vector,
        indexing='ij'
    )
    tau_arr = grid[0].ravel()
    beta_arr = grid[1].ravel()
    n_arr = grid[2].ravel()
    sigmanu2_arr = grid[3].ravel()
    sigmax2_arr = grid[4].ravel()

    print(f"Generating SMNLMS dataset ({len(tau_arr)} combinations) with Numba...")
    t0 = time.time()

    mse, msd, pup = evaluate_smnlms_numba(
        tau_arr, beta_arr, n_arr, sigmanu2_arr, sigmax2_arr,
        number_of_iterations, number_of_last_iterations, number_of_repeats
    )

    elapsed = time.time() - t0
    print(f"Done in {elapsed:.2f} seconds!")

    df = pd.DataFrame({
        'tau': tau_arr,
        'beta': beta_arr,
        'N': n_arr.astype(int),
        'sigmanu2': sigmanu2_arr,
        'sigmax2': sigmax2_arr,
        'MSE': mse,
        'MSD': msd,
        'Pup': pup
    })

    output_path = './resultsSMNLMS.csv'
    df.to_csv(output_path, index=False)
    print(f"Dataset generated with {len(df)} rows at {output_path}")