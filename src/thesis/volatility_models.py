"""Modelos y utilidades de entrenamiento para predicción de volatilidad.

Incluye el benchmark HAR-RV (Corsi, 2009), una red LSTM parsimoniosa,
una función de pérdida LINEX asimétrica y el bucle de entrenamiento.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
from torch import nn
from torch.utils.data import DataLoader


def set_volatility_seed(seed: int = 42) -> None:
    """Fija semillas de ``numpy`` y ``torch`` para reproducibilidad."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class HARRVModel:
    """Modelo HAR-RV (Corsi, 2009) estimado por MCO con covarianza HAC.

    Especificación por defecto:
        ``y_t = β₀ + β_d·RV_t^(d) + β_w·RV_t^(w) + β_m·RV_t^(m) + ε_t``

    Las columnas de features son configurables mediante ``feature_cols``,
    lo que permite reutilizar el modelo con otras escalas o horizontes
    (por ejemplo volatilidad realizada a 21, 63 y 189 días).

    El modelo se entrena y predice en espacio de log-volatilidad crudo,
    por lo que las predicciones son comparables con el target sin invertir
    ninguna estandarización.
    """

    HAR_COLS: ClassVar[list[str]] = ["rv_daily", "rv_weekly", "rv_monthly"]

    def __init__(self, feature_cols: list[str] | None = None) -> None:
        self.feature_cols: list[str] = feature_cols or self.HAR_COLS
        self.ols_res_: sm.regression.linear_model.RegressionResultsWrapper | None = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        maxlags: int = 10,
    ) -> HARRVModel:
        """Ajusta el modelo HAR-RV por MCO con errores HAC (Newey-West).

        Parameters
        ----------
        X_train : pd.DataFrame
            Features HAR-RV del conjunto de entrenamiento.
        y_train : np.ndarray
            Target en espacio de log-volatilidad crudo.
        maxlags : int
            Número de rezagos de la covarianza HAC.  Para datos intradía
            conviene pasarlo a la longitud del horizonte de predicción
            (p. ej. 130 barras para 5 sesiones de 15 minutos).

        Returns
        -------
        HARRVModel
            El propio modelo ajustado.
        """
        X_ols = np.column_stack(
            [np.ones(len(X_train)), X_train[self.feature_cols].to_numpy()]
        )
        self.ols_res_ = sm.OLS(y_train, X_ols).fit(
            cov_type="HAC", cov_kwds={"maxlags": maxlags}
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Genera predicciones en espacio de log-vol crudo."""
        if self.ols_res_ is None:
            raise RuntimeError("El modelo HAR-RV no ha sido entrenado.")
        X_arr = X[self.feature_cols].to_numpy()
        X_ols = np.column_stack([np.ones(len(X_arr)), X_arr])
        return self.ols_res_.predict(X_ols)

    def summary(self) -> str:
        """Resumen de la regresión ajustada."""
        if self.ols_res_ is None:
            return "HAR-RV no entrenado"
        return str(self.ols_res_.summary())


class LinearLagModel:
    """Regresión lineal sobre los mismos predictores y rezagos que la LSTM.

    Control de la comparación LSTM vs HAR-RV: usa la misma entrada que la red
    (``lookback`` rezagos de cada predictor, aplanados en un vector de
    ``lookback * n_features`` variables ya estandarizadas) y el mismo
    objetivo (log-volatilidad estandarizada), pero sin no linealidad ni
    pérdida asimétrica: MCO con constante.

    Con ``alpha > 0`` se estima por ridge (la constante no se penaliza), útil
    cuando ``lookback * n_features`` es grande frente al número de muestras
    (barras intradía finas).  ``alpha = 0`` es la MCO original.
    """

    def __init__(self, alpha: float = 0.0) -> None:
        self.alpha = float(alpha)
        self.coef_: np.ndarray | None = None

    @staticmethod
    def _design(X_seq: np.ndarray) -> np.ndarray:
        flat = np.asarray(X_seq, dtype=float).reshape(len(X_seq), -1)
        return np.column_stack([np.ones(len(flat)), flat])

    def fit(self, X_seq: np.ndarray, y: np.ndarray) -> LinearLagModel:
        """Ajusta por MCO/ridge. ``X_seq`` tiene forma ``(N, lookback, n_features)``."""
        Z = self._design(X_seq)
        y = np.asarray(y, dtype=float)
        if self.alpha == 0.0:
            self.coef_, *_ = np.linalg.lstsq(Z, y, rcond=None)
            return self
        return self.fit_gram(Z.T @ Z, Z.T @ y)

    def fit_gram(self, ztz: np.ndarray, zty: np.ndarray) -> LinearLagModel:
        """Ajusta a partir de ``Z'Z`` y ``Z'y`` (diseño con constante en la columna 0).

        Permite acumular las matrices por bloques (ver
        :func:`thesis.volatility_bars.sequence_gram`) y reutilizarlas para
        varios ``alpha`` sin rehacer el diseño.
        """
        penalty = self.alpha * np.eye(len(ztz))
        penalty[0, 0] = 0.0
        self.coef_, *_ = np.linalg.lstsq(ztz + penalty, zty, rcond=None)
        return self

    def predict(self, X_seq: np.ndarray) -> np.ndarray:
        """Predice el objetivo estandarizado para cada secuencia."""
        if self.coef_ is None:
            raise RuntimeError("El modelo no está ajustado.")
        return self._design(X_seq) @ self.coef_


class WindowBatchLoader:
    """Batches de secuencias tomadas al vuelo de una matriz de barras.

    Equivale a un ``DataLoader`` sobre ``make_bar_sequences(X, origins, L)``
    pero sin materializar todas las secuencias (con barras finas y un origen
    por barra serían cientos de MB).  Cada batch es una copia de las
    ventanas ``X[i - L + 1 : i + 1]`` de sus orígenes.

    El barajado usa el generador global de ``torch``, así que la semilla de
    :func:`set_volatility_seed` lo hace reproducible.

    Parameters
    ----------
    X : np.ndarray
        Features por barra, forma ``(n_bars, k)``.
    origins : np.ndarray
        Índice de la última barra de cada secuencia.
    y : np.ndarray
        Target de cada origen.
    lookback : int
        Barras por secuencia.
    batch_size : int
        Tamaño del batch.
    shuffle, drop_last : bool
        Como en ``torch.utils.data.DataLoader``.
    """

    def __init__(
        self,
        X: np.ndarray,
        origins: np.ndarray,
        y: np.ndarray,
        lookback: int,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = True,
    ) -> None:
        origins = np.asarray(origins, dtype=np.int64)
        if len(origins) and origins.min() < lookback - 1:
            raise ValueError("Hay orígenes sin historia suficiente para el lookback.")
        # Vista (n - L + 1, L, k) sin copia.
        self._windows = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).unfold(
            0, lookback, 1
        ).transpose(1, 2)
        self._starts = torch.from_numpy(origins - lookback + 1)
        self._y = torch.from_numpy(np.asarray(y, dtype=np.float32))
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __len__(self) -> int:
        n = len(self._starts)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self):
        n = len(self._starts)
        order = torch.randperm(n) if self.shuffle else torch.arange(n)
        for k in range(len(self)):
            sel = order[k * self.batch_size : (k + 1) * self.batch_size]
            yield self._windows[self._starts[sel]].contiguous(), self._y[sel]


class VolatilityLSTM(nn.Module):
    """Red LSTM de capacidad reducida para predicción de volatilidad.

    Arquitectura:
        ``Pre-LayerNorm → LSTM → Dropout → Residual → FC-ELU → Dropout → Escalar``

    Diseño conservador pensado para series financieras con baja relación
    señal/ruido.
    """

    def __init__(self, n_features: int, hidden: int = 16, dropout: float = 0.4):
        super().__init__()
        self.hidden = hidden

        self.lstm1 = nn.LSTM(n_features, hidden, batch_first=True)
        self.norm1 = nn.LayerNorm(n_features)
        self.project_input = (
            nn.Linear(n_features, hidden) if n_features != hidden else nn.Identity()
        )
        self.drop1 = nn.Dropout(p=dropout)
        self.drop_fc = nn.Dropout(p=dropout / 2)
        self.fc1 = nn.Linear(hidden, hidden // 2)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(hidden // 2, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Inicialización ortogonal y forget gate primeado a 1.0."""
        for name, param in self.named_parameters():
            if "weight_ih" in name or "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                nn.init.constant_(param.data, 0.0)
                if "bias_hh" in name:
                    n = param.size(0)
                    param.data[n // 4 : n // 2].fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Propagación hacia adelante.

        Parameters
        ----------
        x : torch.Tensor
            Tensor de forma ``(batch, lookback, n_features)``.

        Returns
        -------
        torch.Tensor
            Predicciones de forma ``(batch,)``.
        """
        identity = self.project_input(x)
        out_norm = self.norm1(x)
        out, _ = self.lstm1(out_norm)
        out = self.drop1(out)
        out = out + identity
        last = out[:, -1, :]
        dense = self.elu(self.fc1(last))
        dense = self.drop_fc(dense)
        return self.fc2(dense).squeeze(-1)


class ExponentialAsymmetricLoss(nn.Module):
    """Pérdida LINEX asimétrica para predicción de volatilidad.

    Formulación:
        ``L(e) = exp(b·e) - b·e - 1``,
        donde ``e = y - ŷ`` (error positivo = subestimación).

    Penaliza las subestimaciones exponencialmente y las sobreestimaciones
    de forma lineal.
    """

    def __init__(self, b: float = 1.5):
        super().__init__()
        self.b = b

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        e = y - y_hat
        return torch.mean(torch.exp(self.b * e) - (self.b * e) - 1.0)


#: Nitidez de la softplus que mantiene positiva la volatilidad predicha.
SIGMA_SOFTPLUS_BETA: float = 100.0


def sigma_from_standardized(pred_s: Any, mean: float, scale: float) -> Any:
    """Salida estandarizada de la red → volatilidad anualizada positiva.

    ``sigma_hat = softplus(mean + scale * pred_s)`` con ``beta =``
    :data:`SIGMA_SOFTPLUS_BETA`; para volatilidades de interés (>~0.05) es
    prácticamente la identidad y solo garantiza ``sigma_hat > 0``.
    Acepta ``torch.Tensor`` o ``numpy.ndarray``.
    """
    z = mean + scale * pred_s
    if isinstance(z, torch.Tensor):
        return torch.nn.functional.softplus(z, beta=SIGMA_SOFTPLUS_BETA)
    return np.logaddexp(0.0, SIGMA_SOFTPLUS_BETA * z) / SIGMA_SOFTPLUS_BETA


class QLIKELoss(nn.Module):
    """Pérdida QLIKE sobre la volatilidad (no su logaritmo).

    Con ``sigma`` la volatilidad realizada y ``sigma_hat`` el pronóstico,

        ``L = (sigma/sigma_hat)^2 - 2 ln(sigma/sigma_hat) - 1``,

    que es QLIKE sobre la varianza.  La red trabaja con ``sigma``
    estandarizado (media ``mean`` y desviación ``scale`` del train); aquí se
    de-estandariza el target y el pronóstico (:func:`sigma_from_standardized`)
    y la pérdida se evalúa en unidades de volatilidad anualizada.  Penaliza
    más la subestimación que la sobreestimación.
    """

    def __init__(self, mean: float, scale: float):
        super().__init__()
        self.mean = float(mean)
        self.scale = float(scale)

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        sigma = (self.mean + self.scale * y).clamp_min(1e-6)
        sigma_hat = sigma_from_standardized(y_hat, self.mean, self.scale)
        r = (sigma / sigma_hat) ** 2
        return torch.mean(r - torch.log(r) - 1.0)


def train_lstm(
    model: VolatilityLSTM,
    train_loader: DataLoader,
    X_val_t: torch.Tensor,
    y_val_t: torch.Tensor,
    config: dict[str, Any],
    device: torch.device,
    criterion: nn.Module | None = None,
    epoch_callback: Callable[[int, float], None] | None = None,
    verbose: bool = True,
) -> dict[str, list[float]]:
    """Entrena la LSTM con early stopping y checkpointing.

    Parameters
    ----------
    model : VolatilityLSTM
        Instancia del modelo a entrenar.
    train_loader : DataLoader
        Batches de entrenamiento.
    X_val_t, y_val_t : torch.Tensor
        Tensores de validación.
    config : dict
        Diccionario con al menos:
        ``lr, weight_decay, max_epochs, patience, min_epochs, grad_clip,
        linex_b, model_path``.
    device : torch.device
        Dispositivo de entrenamiento.
    criterion : nn.Module | None
        Función de pérdida.  Si es ``None`` se usa ``ExponentialAsymmetricLoss``.
    epoch_callback : Callable[[int, float], None] | None
        Se llama al final de cada época con ``(época, pérdida de validación)``,
        después de guardar el checkpoint.  Sirve para la poda de Optuna: si
        lanza una excepción, el entrenamiento se interrumpe y la excepción se
        propaga.
    verbose : bool
        Si es ``False`` no imprime el progreso.

    Returns
    -------
    dict
        Historial de ``train_loss`` y ``val_loss`` por época.
    """
    if criterion is None:
        criterion = ExponentialAsymmetricLoss(b=config["linex_b"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5, min_lr=1e-6
    )

    model.to(device)
    X_val_t = X_val_t.to(device)
    y_val_t = y_val_t.to(device)

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    patience_ctr = 0
    clip_count = 0
    total_batches = 0

    for epoch in range(config["max_epochs"]):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)

            if torch.isnan(Xb).any() or torch.isnan(yb).any():
                continue

            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(Xb), yb)
            loss.backward()

            norm = nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            if norm > config["grad_clip"]:
                clip_count += 1
            total_batches += 1

            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()

        avg_train = epoch_loss / max(n_batches, 1)
        history["train_loss"].append(avg_train)
        history["val_loss"].append(val_loss)
        scheduler.step(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            patience_ctr = 0
            torch.save(model.state_dict(), config["model_path"])
        else:
            patience_ctr += 1

        if epoch_callback is not None:
            epoch_callback(epoch, val_loss)

        if verbose and (epoch + 1) % 20 == 0:
            print(
                f"  Época {epoch + 1:3d} | "
                f"train: {avg_train:.6f} | val: {val_loss:.6f} (LINEX)"
            )

        if patience_ctr >= config["patience"] and epoch >= config["min_epochs"]:
            if verbose:
                print(
                    f"  Detención temprana en época {epoch + 1}. "
                    f"Mejor val LINEX loss: {best_val:.6f}"
                )
            break

    clip_pct = 100.0 * clip_count / max(total_batches, 1)
    if verbose:
        print(f"  Gradient clipping activado: {clip_pct:.1f}% de los batches.")
        if clip_pct > 5.0:
            print("  *** ALERTA: clipping > 5%. Considerar reducir lr. ***")

    model.load_state_dict(torch.load(config["model_path"], map_location=device))
    model.eval()
    return history
