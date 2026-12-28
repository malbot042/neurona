# Redes neuronales en JavaScript, por dentro

Seis redes neuronales pequeñas que funcionan en el navegador y enseñan sus
capas mientras funcionan. El código está comentado paso a paso y cada ejemplo
tiene un tutorial con capturas. Es un proyecto de pruebas, pensado para aprender.

**Ábrelo en https://malbot042.github.io/neurona/**, sin instalar nada.

| Ejemplo | Qué hace | Red |
|---|---|---|
| Números | Reconoce una cifra dibujada a mano | 256 → 32 → 10 |
| Texto | Propone la palabra siguiente de una frase | 402 → 32 → 134 |
| Escribe como Cervantes | Continúa una frase tras haber leído el Quijote | 12000 → 96 → 3000 |
| Dibujos | Distingue cabezas de gato, de perro y caras | 576 → 32 → 16 → 3 |
| Fotos | Hace lo mismo con fotos, apoyándose en MobileNet | 256 → 32 → 3 |
| Escribe y dibuja | Dibuja un gato o un perro a partir de un texto | 12 → 48 → 1600 |

## Cómo usarlo

1. Elige un ejemplo en la portada. Si empiezas de cero, el de los números.
2. Pulsa el botón azul de entrenar. Hasta entonces, la red responde al azar. La de
   Cervantes ya viene entrenada.
3. Escribe, dibuja o elige una foto, y toca las neuronas para ver qué hacen.
4. El botón **?** abre el tutorial de ese ejemplo.

También funciona descargado: abre `index.html` en el navegador. El ejemplo de las
fotos necesita conexión, porque descarga una red ya entrenada.

```bash
git clone https://github.com/malbot042/neurona.git
```

## El ejemplo de los números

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

Para experimentar, cambia en `numeros.html` las constantes `HIDDEN_SIZE`
(neuronas ocultas) o `VARIANTS` (cantidad de ejemplos base).

## Volver a entrenar la red de Cervantes

Solo hace falta Node, sin instalar nada más. Tarda unos minutos.

```bash
curl -L https://www.gutenberg.org/cache/epub/2000/pg2000.txt -o quijote.txt
node entrenar-libro.js quijote.txt cervantes-datos.js
```

## Limitaciones

- Las redes siempre eligen una respuesta, aunque la entrada no tenga sentido.
- Lo aprendido se pierde al recargar la página.
- Son demostraciones: han estudiado muy pocos ejemplos y se equivocan.

## Privacidad

Lo que escribes, dibujas o subes no sale del navegador. El ejemplo de las fotos
descarga TensorFlow.js y MobileNet, y los tutoriales, highlight.js, pero no
envían tus datos.

## Créditos

- Texto del Quijote: [Proyecto Gutenberg](https://www.gutenberg.org/ebooks/2000), dominio público.
- Fotos de gatos y perros: [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/), CC BY-SA 4.0.
- Retratos: NASA y Wikimedia Commons, dominio público.
- MobileNet v1 y TensorFlow.js, de Google, con licencia Apache 2.0.
