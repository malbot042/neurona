# Red Neuronal en JavaScript

Red neuronal sencilla que reconoce números del 0 al 9 dibujados a mano. Está
escrita desde cero, sin librerías, con toda la aplicación en un único archivo HTML y el código
comentado paso a paso. Es un proyecto de pruebas, pensado para aprender.

## Cómo usarla

Ábrela en **https://malbot042.github.io/neurona/**, sin instalar nada.

También funciona sin conexión: descarga el repositorio y abre `index.html` en el
navegador.

```bash
git clone https://github.com/malbot042/neurona.git
```

1. Pulsa **Cargar ejemplos base y entrenar**. Hasta entonces, la red responde al azar.
2. Dibuja un número en la pizarra. La predicción cambia mientras dibujas.
3. Si se equivoca, pulsa el botón del dígito correcto: aprenderá de tu dibujo.

El botón **Ayuda** de la página explica cómo interpretar todo lo que se ve. Desde
ahí se abre [`ayuda.html`](https://malbot042.github.io/neurona/ayuda.html), un
tutorial con capturas que recorre el código paso a paso.

## Qué muestra

- La probabilidad de cada dígito.
- El esquema de la red, con las neuronas activas y cuánto suma o resta cada
  conexión al resultado. Se puede tocar un dígito o una neurona para analizarlos.
- Los píxeles que activan o frenan a cada neurona oculta.

## Cómo funciona

```
dibujo → recorte y centrado → 16×16 píxeles → 32 neuronas ocultas → 10 salidas
```

| Elemento | Valor |
|---|---|
| Entradas | 256 (un valor de 0 a 1 por píxel) |
| Capa oculta | 32 neuronas, activación sigmoide |
| Salida | 10 neuronas, softmax |
| Aprendizaje | Backpropagation, ejemplo a ejemplo, con tasa 0,12 |
| Pesos y sesgos | 8.554 |
| Ejemplos base | 300 |

Los ejemplos base se generan en el momento: son dígitos escritos con varias
tipografías y deformados al azar (giro, inclinación, anchura y grosor).

Para experimentar, cambia en `index.html` las constantes `HIDDEN_SIZE`
(neuronas ocultas) o `VARIANTS` (cantidad de ejemplos base).

## Limitaciones

- Siempre elige un dígito, aunque dibujes otra cosa.
- Solo reconoce un dígito cada vez.
- Lo aprendido se pierde al recargar la página.
- La página se bloquea unos instantes mientras entrena.

## Privacidad

Todo ocurre en el navegador: los dibujos no se envían a ningún sitio.
