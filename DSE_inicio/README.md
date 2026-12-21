# Inicio del módulo DSE

## Requisitos
- Python 3.10 o posterior
- NumPy

Instalación:
```bash
python -m pip install numpy
```

## Pruebas
Desde la carpeta que contiene `DSE/`:
```bash
python -m unittest discover -s DSE/tests -v
```

## Ejemplo mínimo
```python
from DSE.interaction import QinChang
from DSE.thermal_grid import ThermalGrid

qc = QinChang(
    D=1.0,          # GeV^2: valor provisional para probar el código
    omega=0.5,      # GeV
    mt=0.5,         # GeV
    lambda_qcd=0.234,
    nf=4,
)

print("G(k²)/k² en k²=0:", qc.G_over_k2(0.0))

grid = ThermalGrid(
    temperature=0.155,  # GeV
    p_max=5.0,          # GeV
    n_p=100,
    n_matsubara=12,
)

print("Primeras frecuencias fermiónicas:", grid.omega_fermion[:4])
```

**Importante:** los parámetros numéricos del ejemplo son provisionales y no constituyen todavía una calibración física de Qin–Chang para esta tesis. Antes de resolver la ecuación de brecha debemos fijar el esquema de renormalización, la convención de parámetros y el número de sabores activos.
