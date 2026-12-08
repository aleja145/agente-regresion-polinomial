import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score


class EntornoSimulacion:
    def __init__(self, seed=42):
        np.random.seed(seed)
        self.f = lambda x: 0.5 * x**3 - 2.1 * x**2 + 1.5 * x + 3.0 + np.sin(2 * x)

    def generar_datos(self, n_muestras=100, rango=(-2, 4), ruido=1.5):
        x = np.random.uniform(rango[0], rango[1], n_muestras)
        y = self.f(x) + np.random.normal(0, ruido, n_muestras)
        return x, y

    def generar_puntos_prueba(self, rango=(-2, 4), n_puntos=200):
        x_eval = np.linspace(rango[0], rango[1], n_puntos)
        y_eval = self.f(x_eval)
        return x_eval, y_eval


class AgenteRegresionPolinomial:
    def __init__(self, grado_maximo=5):
        self.grado_maximo = grado_maximo
        self.grado_optimo = 1
        self.coeficientes = None
        self.historial_x = np.array([])
        self.historial_y = np.array([])

    def percibir_datos(self, x_obs, y_obs):
        self.historial_x = np.append(self.historial_x, x_obs)
        self.historial_y = np.append(self.historial_y, y_obs)

    def _transformar_caracteristicas(self, X, grado):
        return np.vstack([X**i for i in range(grado + 1)]).T

    def entrenar(self, validacion_split=0.2):
        if len(self.historial_x) < self.grado_maximo + 2:
            raise ValueError("Datos insuficientes para entrenar.")

        indices = np.arange(len(self.historial_x))
        np.random.shuffle(indices)
        split = int(len(indices) * (1 - validacion_split))

        train_idx, val_idx = indices[:split], indices[split:]
        X_train, y_train = self.historial_x[train_idx], self.historial_y[train_idx]
        X_val, y_val = self.historial_x[val_idx], self.historial_y[val_idx]

        mejor_mse = float('inf')
        mejor_grado = 1
        mejores_coefs = None

        for g in range(1, self.grado_maximo + 1):
            X_poly_train = self._transformar_caracteristicas(X_train, g)
            coefs, _, _, _ = np.linalg.lstsq(X_poly_train, y_train, rcond=None)

            X_poly_val = self._transformar_caracteristicas(X_val, g)
            pred_val = X_poly_val @ coefs
            mse_val = mean_squared_error(y_val, pred_val)

            if mse_val < mejor_mse:
                mejor_mse = mse_val
                mejor_grado = g
                mejores_coefs = coefs

        self.grado_optimo = mejor_grado
        self.coeficientes = mejores_coefs

    def predecir(self, X_nuevos):
        if self.coeficientes is None:
            raise ValueError("El agente no ha sido entrenado.")
        X_poly = self._transformar_caracteristicas(X_nuevos, self.grado_optimo)
        return X_poly @ self.coeficientes

    def evaluar_desempeno(self, X_test, y_test):
        predicciones = self.predecir(X_test)
        mse = mean_squared_error(y_test, predicciones)
        r2 = r2_score(y_test, predicciones)
        return mse, r2


if __name__ == "__main__":
    entorno = EntornoSimulacion(seed=42)
    agente = AgenteRegresionPolinomial(grado_maximo=5)

    x_percibido, y_percibido = entorno.generar_datos(n_muestras=120, ruido=1.4)
    agente.percibir_datos(x_percibido, y_percibido)
    agente.entrenar()

    x_test, y_test = entorno.generar_puntos_prueba()
    predicciones = agente.predecir(x_test)
    mse, r2 = agente.evaluar_desempeno(x_test, y_test)

    print(f"Grado optimo: {agente.grado_optimo}")
    print(f"MSE: {mse:.4f}")
    print(f"R2: {r2:.4f}")
    print(f"Coeficientes: {np.round(agente.coeficientes, 4)}")

    plt.figure(figsize=(10, 6))
    plt.scatter(agente.historial_x, agente.historial_y, color='gray', alpha=0.5, label='Datos percibidos')
    plt.plot(x_test, y_test, 'g--', label='Funcion real', linewidth=2)
    plt.plot(x_test, predicciones, 'r-', label=f'Prediccion (Grado {agente.grado_optimo})', linewidth=2.5)
    plt.title(f'Agente de Regresion Polinomial (Grado {agente.grado_optimo})')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()
