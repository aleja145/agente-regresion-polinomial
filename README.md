# Agente de Regresión Polinomial

Implementación de un agente basado en aprendizaje que modela y predice dinámicas no lineales dentro de un entorno de simulación utilizando regresión polinomial.

## Funcionamiento del Agente
- **Percepción:** Recibe pares de observaciones $(x, y)$ generadas por el entorno.
- **Aprendizaje:** Calcula los coeficientes óptimos mediante mínimos cuadrados y selecciona automáticamente el grado polinomial óptimo evaluando el error cuadrático medio ($MSE$) en validación.
- **Acción:** Genera predicciones sobre nuevos estados del entorno.

## Requisitos
- Python 3.8+
- `numpy`
- `matplotlib`
- `scikit-learn`

## Ejecución
```bash
python agente_regresion_polinomial.py
