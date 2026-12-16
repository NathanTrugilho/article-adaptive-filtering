import os
import re
import sys
import time
from datetime import datetime
import numpy as np
from pysr import PySRRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


DATA_FILE = "./resultsSMNLMS.csv"
VARIABLE_NAMES = ["tau", "beta_", "N_", "sigmanu2", "sigmax2"]
TARGET_COLUMNS = {"MSE": 5}
NUM_CHECKPOINTS = 20
STEP_ITERATIONS = 1000


def now():
    return datetime.now().strftime("%H:%M:%S")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


def section(title):
    print(f"\n{'=' * 60}", flush=True)
    print(f" {title}", flush=True)
    print(f"{'=' * 60}", flush=True)


def format_duration(seconds):
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}h {minutes:02d}m {secs:02d}s"


def parse_duration(duration_text):
    match = re.search(r"(\d+)h\s+(\d+)m\s+(\d+)s", duration_text)
    if not match:
        return 0.0
    hours, minutes, secs = map(int, match.groups())
    return float(hours * 3600 + minutes * 60 + secs)


def print_metrics(y_true, y_pred, name):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    print(f"\n--- Metrics - {name} ---", flush=True)
    print(f"MSE:  {mse:.4e}")
    print(f"RMSE: {rmse:.4e}")
    print(f"MAE:  {mae:.4e}")
    print(f"R2:   {r2:.4f}", flush=True)

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    }


def select_best_by_validation(model, X_val, y_val):
    equations_df = model.equations_
    best_idx = None
    best_val_mse = np.inf
    val_mses = []

    for idx in equations_df.index:
        try:
            y_val_pred = model.predict(X_val, index=idx)
            if not np.all(np.isfinite(y_val_pred)):
                val_mses.append(np.nan)
                continue
            mse = mean_squared_error(y_val, y_val_pred)
            val_mses.append(mse)
            if mse < best_val_mse:
                best_val_mse = mse
                best_idx = idx
        except Exception:
            val_mses.append(np.nan)

    if best_idx is None:
        best_idx = model.get_best().name

    hof_with_val = equations_df.copy()
    hof_with_val["val_mse"] = val_mses
    best_row = hof_with_val.loc[best_idx]

    return best_idx, best_row, hof_with_val


def save_results(
    target_name,
    current_iters,
    metrics_train,
    metrics_val,
    metrics_test,
    best_row,
    hof_df,
    model_path,
    train_time,
):
    # Preserve the exact filenames and labels used by the original script for continuity.
    filename = f"avaliacao_simple_{target_name}_{current_iters}iters.txt"

    with open(filename, "w", encoding="utf-8") as file_handle:
        file_handle.write("==================================================\n")
        file_handle.write(f" SIMPLE MODEL EVALUATION - TARGET: {target_name}\n")
        file_handle.write(f" CHECKPOINT: {current_iters} ITERATIONS\n")
        file_handle.write("==================================================\n\n")

        file_handle.write("[1] MODEL\n")
        file_handle.write("--------------------------------------------------\n")
        file_handle.write(f"Directory: {model_path}\n")
        file_handle.write("Split: train 70% | validation 10% | test 20%\n")
        file_handle.write("Selection Criterion: Lowest Validation MSE\n")
        file_handle.write(f"Cumulative training time: {format_duration(train_time)}\n")

        sections = [
            ("TRAIN SET", metrics_train),
            ("VALIDATION SET (SELECTION)", metrics_val),
            ("TEST SET (EVALUATED WITH BEST VAL EQUATION)", metrics_test),
        ]
        for title, metrics in sections:
            file_handle.write(f"\n[METRICS - {title}]\n")
            file_handle.write("--------------------------------------------------\n")
            file_handle.write(f"MSE:  {metrics['mse']:.4e}\n")
            file_handle.write(f"RMSE: {metrics['rmse']:.4e}\n")
            file_handle.write(f"MAE:  {metrics['mae']:.4e}\n")
            file_handle.write(f"R2:   {metrics['r2']:.4f}\n")

        file_handle.write("\n[SELECTED EQUATION (BY VALIDATION SET)]\n")
        file_handle.write("--------------------------------------------------\n")
        file_handle.write(f"Complexity: {best_row['complexity']}\n")
        file_handle.write(f"Val MSE:    {best_row['val_mse']:.4e}\n")
        file_handle.write(f"Equation:   {best_row['equation']}\n")

        file_handle.write("\n[HALL OF FAME WITH VALIDATION MSE]\n")
        file_handle.write("--------------------------------------------------\n")
        cols = [
            col
            for col in ["complexity", "loss", "val_mse", "score", "equation"]
            if col in hof_df.columns
        ]
        file_handle.write(hof_df[cols].to_string(index=True) + "\n")

    log(f"Checkpoint results saved to: '{filename}'")

    history_file = f"historico_checkpoints_{target_name}.txt"
    with open(history_file, "a", encoding="utf-8") as history_handle:
        history_handle.write(
            f"[{now()}] Iterações: {current_iters} | Tempo Acumulado: {format_duration(train_time)}\n"
        )
        history_handle.write(
            f"  Selected Index: {best_row.name} (Complexity: {best_row['complexity']})\n"
        )
        history_handle.write(
            f"  Train MSE: {metrics_train['mse']:.4e} | Val MSE: {metrics_val['mse']:.4e} | "
            f"Test MSE: {metrics_test['mse']:.4e} | Test R2: {metrics_test['r2']:.4f}\n"
        )
        history_handle.write(f"  Equação:   {best_row['equation']}\n")
        history_handle.write("-" * 80 + "\n")


def get_completed_checkpoints(target_name, step_iterations):
    pattern = re.compile(rf"^avaliacao_simple_{re.escape(target_name)}_(\d+)iters\.txt$")
    completed_iters = []

    for filename in os.listdir("."):
        match = pattern.match(filename)
        if match:
            completed_iters.append(int(match.group(1)))

    if not completed_iters:
        return 0

    return max(completed_iters) // step_iterations


def load_previous_history(target_name):
    history_file = f"historico_checkpoints_{target_name}.txt"
    cumulative_train_time = 0.0
    best_overall_val_mse = np.inf
    best_overall_info = None

    if not os.path.exists(history_file):
        return cumulative_train_time, best_overall_val_mse, best_overall_info

    with open(history_file, "r", encoding="utf-8") as file_handle:
        content = file_handle.read()

    blocks = [block.strip() for block in content.split("-" * 80) if block.strip()]
    for block in blocks:
        time_match = re.search(r"Tempo Acumulado:\s*([0-9]+h\s+[0-9]+m\s+[0-9]+s)", block)
        if time_match:
            cumulative_train_time = parse_duration(time_match.group(1))

        iters_match = re.search(r"Iterações:\s*(\d+)", block)
        complexity_match = re.search(r"Complexity:\s*(\d+)", block)
        metrics_match = re.search(
            r"Train MSE:\s*([^\s|]+)\s*\|\s*Val MSE:\s*([^\s|]+)\s*\|\s*"
            r"Test MSE:\s*([^\s|]+)\s*\|\s*Test R2:\s*([^\s]+)",
            block,
        )
        equation_match = re.search(r"Equação:\s*(.+)", block)

        if not (iters_match and metrics_match and equation_match):
            continue

        train_mse = float(metrics_match.group(1))
        val_mse = float(metrics_match.group(2))
        test_mse = float(metrics_match.group(3))
        test_r2 = float(metrics_match.group(4))

        if val_mse < best_overall_val_mse:
            best_overall_val_mse = val_mse
            best_overall_info = {
                "checkpoint_iters": int(iters_match.group(1)),
                "equation": equation_match.group(1).strip(),
                "complexity": int(complexity_match.group(1)) if complexity_match else None,
                "metrics_train": {"mse": train_mse},
                "metrics_val": {"mse": val_mse},
                "metrics_test": {"mse": test_mse, "r2": test_r2},
            }

    return cumulative_train_time, best_overall_val_mse, best_overall_info


def find_incomplete_models(total_checkpoints, step_iterations):
    incomplete_models = []
    prefix = "simple_model_"

    for entry in sorted(os.listdir(".")):
        if not entry.startswith(prefix) or not os.path.isdir(entry):
            continue

        target_name = entry[len(prefix):]
        run_id = f"run_{target_name}"
        model_path = os.path.join(entry, run_id)
        checkpoint_file = os.path.join(model_path, "checkpoint.pkl")

        if not os.path.isfile(checkpoint_file):
            continue

        completed_checkpoints = get_completed_checkpoints(target_name, step_iterations)
        if completed_checkpoints < total_checkpoints:
            incomplete_models.append(
                {
                    "target_name": target_name,
                    "output_directory": entry,
                    "run_id": run_id,
                    "model_path": model_path,
                    "completed_checkpoints": completed_checkpoints,
                }
            )

    return incomplete_models


def resume_symbolic_regression(X, y, model_info, total_checkpoints, step_iterations):
    target_name = model_info["target_name"]
    output_directory = model_info["output_directory"]
    run_id = model_info["run_id"]
    model_path = model_info["model_path"]
    completed_checkpoints = model_info["completed_checkpoints"]

    section(f"RESUMING TARGET: {target_name}")
    log("Splitting data (70% train / 10% validation / 20% test)...")

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=28
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.125, random_state=28
    )

    log(f"Train: {len(y_train)} | Validation: {len(y_val)} | Test: {len(y_test)}")
    log(f"Variables: {', '.join(VARIABLE_NAMES)}")
    log(f"Loading checkpoint from '{model_path}'...")

    # Re-supply extra_sympy_mappings because lambda functions are not preserved in pickle files.
    model = PySRRegressor.from_file(
        run_directory=model_path,
        extra_sympy_mappings={"inv": lambda x: 1 / x},
        warm_start=True,
        niterations=step_iterations,
        output_directory=output_directory,
        run_id=run_id,
    )

    cumulative_train_time, best_overall_val_mse, best_overall_info = load_previous_history(
        target_name
    )

    total_iterations = total_checkpoints * step_iterations
    start_ckpt = completed_checkpoints + 1

    section(
        f"TRAINING RESUMED - {target_name} "
        f"(checkpoint {start_ckpt}/{total_checkpoints} to {total_iterations} iters)"
    )

    for ckpt in range(start_ckpt, total_checkpoints + 1):
        current_iters = ckpt * step_iterations
        section(
            f"CHECKPOINT {ckpt}/{total_checkpoints} "
            f"({current_iters}/{total_iterations} ITERATIONS) - {target_name}"
        )

        start_step = time.time()
        model.fit(X_train, y_train)
        step_time = time.time() - start_step
        cumulative_train_time += step_time

        log(
            f"Checkpoint {ckpt} finished in: {format_duration(step_time)} "
            f"(Cumulative: {format_duration(cumulative_train_time)})"
        )

        best_val_idx, best_row, hof_with_val = select_best_by_validation(
            model, X_val, y_val
        )

        print(
            f"\n--- Best Equation Selected on Validation Set at {current_iters} iters ({target_name}) ---"
        )
        print(
            f"Index: {best_val_idx} | Complexity: {best_row['complexity']} | "
            f"Val MSE: {best_row['val_mse']:.4e}"
        )
        print(f"Equation: {best_row['equation']}", flush=True)

        y_train_pred = model.predict(X_train, index=best_val_idx)
        y_val_pred = model.predict(X_val, index=best_val_idx)
        y_test_pred = model.predict(X_test, index=best_val_idx)

        metrics_train = print_metrics(y_train, y_train_pred, f"Train Set ({current_iters} iters)")
        metrics_val = print_metrics(y_val, y_val_pred, f"Validation Set ({current_iters} iters)")
        metrics_test = print_metrics(y_test, y_test_pred, f"Test Set ({current_iters} iters)")

        save_results(
            target_name,
            current_iters,
            metrics_train,
            metrics_val,
            metrics_test,
            best_row,
            hof_with_val,
            model_path,
            cumulative_train_time,
        )

        if metrics_val["mse"] < best_overall_val_mse:
            best_overall_val_mse = metrics_val["mse"]
            best_overall_info = {
                "checkpoint_iters": current_iters,
                "equation": str(best_row["equation"]),
                "complexity": best_row["complexity"],
                "metrics_train": metrics_train,
                "metrics_val": metrics_val,
                "metrics_test": metrics_test,
            }

    section(f"ALL CHECKPOINTS FINISHED - {target_name}")
    log(f"Total cumulative training time: {format_duration(cumulative_train_time)}")
    if best_overall_info is not None:
        log(
            f"Best overall Validation MSE occurred at "
            f"{best_overall_info['checkpoint_iters']} iterations:"
        )
        log(f"  Val MSE:  {best_overall_info['metrics_val']['mse']:.4e}")
        log(
            f"  Test MSE: {best_overall_info['metrics_test']['mse']:.4e} | "
            f"Test R2: {best_overall_info['metrics_test']['r2']:.4f}"
        )
        log(f"  Equation: {best_overall_info['equation']}")


if __name__ == "__main__":
    incomplete_models = find_incomplete_models(NUM_CHECKPOINTS, STEP_ITERATIONS)

    if not incomplete_models:
        log("No incomplete model checkpoints found.")
        sys.exit(0)

    if not os.path.exists(DATA_FILE):
        print(f"Error: File '{DATA_FILE}' was not found.")
        sys.exit(1)

    log(f"Loading data from '{DATA_FILE}'...")
    data = np.loadtxt(DATA_FILE, delimiter=",", dtype=float, skiprows=1)
    log(f"Data loaded: {data.shape[0]} samples, {data.shape[1]} columns")

    X = data[:, [0, 1, 2, 3, 4]]
    total_start = time.time()

    for model_info in incomplete_models:
        target_name = model_info["target_name"]
        if target_name not in TARGET_COLUMNS:
            log(f"Skipping '{target_name}': target column is not defined in TARGET_COLUMNS.")
            continue

        log(
            f"Found incomplete model '{target_name}' at checkpoint "
            f"{model_info['completed_checkpoints']}/{NUM_CHECKPOINTS}."
        )
        y = data[:, TARGET_COLUMNS[target_name]]
        resume_symbolic_regression(
            X,
            y,
            model_info,
            total_checkpoints=NUM_CHECKPOINTS,
            step_iterations=STEP_ITERATIONS,
        )

    section("FINISHED")
    log(f"Total resumed session time: {format_duration(time.time() - total_start)}")