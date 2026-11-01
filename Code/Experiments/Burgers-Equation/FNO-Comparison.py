import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    from tqdm import tqdm
    from neuralop.models import FNO

    import jax.numpy as jnp
    from pathlib import Path
    from utils.Training import load_dataset

    return (
        DataLoader,
        FNO,
        Path,
        TensorDataset,
        jnp,
        load_dataset,
        nn,
        torch,
        tqdm,
    )


@app.cell
def _(jnp, torch):
    # Config
    # jax.config.update("jax_enable_x64", True)  # Double precision
    prefix = "Experiments/Burgers-Equation/Data"  # for file storage

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    epochs = 10
    batch_size = 32
    learning_rate = 1e-3

    hidden_channels = 64
    n_modes = (16, 16)

    # S_max = 5.0
    # n_S = 80
    # S = ex.make_grid(1, S_max, n_S).squeeze()

    T_max = 5.0
    n_T = 70
    T, dT = jnp.linspace(0, T_max, n_T, retstep=True, endpoint=False)
    return (
        batch_size,
        device,
        epochs,
        hidden_channels,
        learning_rate,
        n_modes,
        prefix,
    )


@app.cell
def _(Path, device, load_dataset, prefix, torch):
    train_data_path = Path(f"{prefix}/Train-Data/5000-ic-values.npz")
    cond_data_path = Path(f"{prefix}/Conditioning-Data/512-ic-values.npz")
    val_data_path = Path(f"{prefix}/Validation-Data/128-ic-values.npz")
    test_data_path = Path(f"{prefix}/Test-Data/100-ic-values.npz")
    P_train, X_train, trajectories_train = load_dataset(train_data_path)
    P_val, X_val, trajectories_val = load_dataset(val_data_path)
    P_cond, X_cond, trajectories_cond = load_dataset(cond_data_path)
    P_test, X_test, trajectories_test = load_dataset(test_data_path)

    trajectories_train = trajectories_train.reshape(5000, -1)
    trajectories_cond = trajectories_cond.reshape(512, -1)
    trajectories_val = trajectories_val.reshape(128, -1)
    trajectories_test = trajectories_test.reshape(100, 70, 80)

    # P_train = torch.tensor(jnp.concatenate((P_train, P_cond)), dtype=torch.float32)
    P_train = torch.tensor(P_cond, dtype=torch.float32)
    X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
    # y_train = torch.tensor(jnp.concatenate((trajectories_train, trajectories_cond)), dtype=torch.float32)
    y_train = torch.tensor(trajectories_cond, dtype=torch.float32)

    P_val = torch.tensor(P_val, dtype=torch.float32)
    y_val = torch.tensor(trajectories_val, dtype=torch.float32)
    return P_train, P_val, X_train, y_train, y_val


@app.cell
def _(P_train):
    P_train.shape
    return


@app.cell
def _(FNO, device, hidden_channels, n_modes):
    model = FNO(
        n_modes=n_modes,
        hidden_channels=hidden_channels,
        in_channels=1,
        out_channels=1,
        n_layers=4,
        positional_embedding="grid",
    ).to(device)

    model.float()
    return (model,)


@app.cell
def _(DataLoader, P_train, P_val, TensorDataset, batch_size, y_train, y_val):
    train_loader = DataLoader(
        TensorDataset(P_train, y_train),
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        TensorDataset(P_val, y_val),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, val_loader


@app.cell
def _(epochs, learning_rate, model, nn, torch):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-5,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
    )

    criterion = nn.MSELoss()
    return criterion, optimizer, scheduler


@app.cell
def _(
    X_train,
    criterion,
    device,
    epochs,
    model,
    optimizer,
    scheduler,
    torch,
    tqdm,
    train_loader,
    val_loader,
):
    def construct_fno_input(P):
        # Input shape (P_batch, d_P)
        # Output shape (P_batch, n_T, n_X == d_P)
        return P.unsqueeze(1).expand(-1, 14, -1).unsqueeze(1)

    def evaluate_queries(pred, X):
        return pred[:, :, :, ::4].reshape(-1, 1, 280)

    best_val_loss = float("inf")

    for epoch in tqdm(range(epochs)):
        model.train()
        train_loss = 0.0
        for a, y in train_loader:
            a = a.to(device)
            y = y.to(device)
            optimizer.zero_grad()

            # Construct 2D space-time input
            inputs = construct_fno_input(a)
            # print(inputs.shape)
            # Predict solution on regular grid
            pred_grid = model(inputs)
            # Evaluate at actual query points
            pred = evaluate_queries(pred_grid, X_train)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * a.shape[0]

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for a, y in val_loader:
                a = a.to(device)
                y = y.to(device)
                inputs = construct_fno_input(a)
                pred_grid = model(inputs)
                pred = evaluate_queries(
                    pred_grid,
                    X_train,  # == X_val
                )
                loss = criterion(pred, y)
                val_loss += loss.item() * a.shape[0]
        val_loss /= len(val_loader.dataset)
        scheduler.step()

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model": model.state_dict(),
                },
                "best_fno.pt",
            )

        if epoch % 1 == 0:
            print(f"Epoch {epoch:4d} | Train: {train_loss:.6e} | Val: {val_loss:.6e}")
    return


if __name__ == "__main__":
    app.run()
