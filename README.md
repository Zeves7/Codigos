# Códigos de la tesis — Producción de tetraquarks pesados

Repositorio de desarrollo numérico para los cálculos de la tesis de maestría sobre la posible producción de tetraquarks pesados en colisiones de iones pesados.

El objetivo es construir una implementación modular de los modelos y métodos numéricos necesarios para estudiar las propiedades de estos estados y estimar sus probabilidades de producción.

## Objetivos del proyecto

El trabajo se organiza en tres etapas principales:

1. **Ecuaciones de Schwinger–Dyson (DSE):** estudiar la dependencia con la temperatura de las funciones de masa de los quarks.
2. **Modelo de potencial AL1:** utilizar las masas efectivas obtenidas para calcular las propiedades y funciones de onda de los tetraquarks.
3. **Modelo de coalescencia:** emplear las funciones de onda para estimar las probabilidades y tasas de producción de los estados estudiados.

Los estados de interés son:

- \(T_{cc}=cc\bar u\bar d\)
- \(T_{bc}=bc\bar u\bar d\)
- \(T_{bb}=bb\bar u\bar d\)

El desarrollo se realizará de forma progresiva, verificando cada módulo antes de incorporarlo a etapas posteriores.

## Estructura del repositorio

```text
Codigos/
│
├── DSE_inicio/
│   ├── DSE/
│   │   ├── __init__.py
│   │   ├── interaction.py
│   │   ├── thermal_grid.py
│   │   ├── projectors.py
│   │   ├── propagator.py
│   │   ├── self_energy.py
│   │   └── tests/
│   │
│   └── README.md
│
├── .gitignore
└── README.md
```

La estructura podrá modificarse a medida que se incorporen nuevos modelos y herramientas.

## Requisitos

- Python 3
- NumPy

Se recomienda utilizar un entorno virtual para mantener aisladas las dependencias del proyecto.

### Instalación de dependencias

Desde la carpeta del proyecto correspondiente:

```powershell
python -m pip install numpy
```

## Ejecución de pruebas

Los módulos incluyen pruebas automatizadas para comprobar su funcionamiento y detectar errores durante el desarrollo.

Para ejecutar todas las pruebas de `DSE_inicio`, desde esa carpeta:

```powershell
python -m unittest discover -s DSE/tests -v
```

Las pruebas deben ejecutarse después de modificar un módulo y antes de integrar cambios que dependan de él.

## Convenciones de desarrollo

- **Modularidad:** cada componente físico o numérico debe implementarse en un módulo independiente siempre que sea razonable.
- **Verificación:** las funciones nuevas deben acompañarse de pruebas.
- **Unidades:** se utilizarán unidades naturales, salvo que se indique explícitamente lo contrario. Las magnitudes de energía y masa se expresarán en GeV y las de momento en GeV.
- **Documentación:** las funciones y clases deben incluir descripciones de su propósito, argumentos y valores de retorno.
- **Reproducibilidad:** los parámetros físicos y numéricos utilizados en los cálculos deben quedar documentados.

## Estado actual

El primer proyecto, `DSE_inicio`, contiene los componentes iniciales para implementar las ecuaciones de Schwinger–Dyson a temperatura finita:

- Parametrización de la interacción efectiva de Qin–Chang.
- Construcción de las redes de momento y frecuencias de Matsubara.
- Proyectores térmicos.
- Propagador fermiónico euclídeo.
- Integración de la autoenergía.

**Estado:** desarrollo inicial. Los módulos cuentan con pruebas unitarias, pero la implementación todavía requiere validaciones numéricas y físicas antes de utilizar sus resultados en cálculos de investigación.

## Control de versiones

El repositorio utiliza Git para registrar los cambios realizados durante el desarrollo.

Se recomienda realizar commits pequeños y descriptivos, especialmente cuando se complete o valide una nueva funcionalidad.

