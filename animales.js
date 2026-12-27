/* ============================================================================
 * DIBUJOS DE EJEMPLO: cabezas de gato, de perro y caras humanas.
 *
 * Los usan dos ejemplos: "Dibujos" aprende a reconocerlos y "Generador" aprende
 * a hacerlos. Cada dibujo sale de unas pocas medidas, así que cambiándolas al
 * azar se consiguen todos los ejemplos que hagan falta.
 * ============================================================================ */

/**
 * Número al azar entre dos valores.
 * @param {number} min
 * @param {number} max
 * @returns {number}
 */
function alAzar(min, max) {
  return min + Math.random() * (max - min);
}

/**
 * Dibuja una cabeza en blanco sobre negro, en un lienzo de 264×264.
 *
 * @param {CanvasRenderingContext2D} c
 * @param {string} tipo "gato", "perro" o "cara".
 * @param {object} m Medidas y rasgos; los que falten toman un valor normal:
 *   ancho y orejas = tamaño (1 = normal); boca = de -1 (triste) a 1 (feliz);
 *   ojos = separación (1 = normal); dormido, gafas, sombrero, bigotes = sí o no.
 * @param {number} grosor Grosor del trazo.
 */
function dibujarCabeza(c, tipo, m = {}, grosor = 9) {
  const { ancho = 1, orejas = 1, boca = 0.6, ojos = 1, dormido = false, gafas = false, sombrero = false, bigotes = true } = m;
  // x0, y0: centro de la cabeza. rx, ry: mitad de su ancho y de su alto.
  const x0 = 132, y0 = 156;
  const rx = (tipo === "cara" ? 60 : 68) * ancho, ry = tipo === "cara" ? 78 : 64;
  c.strokeStyle = c.fillStyle = "#fff";
  c.lineWidth = grosor;
  c.lineCap = c.lineJoin = "round";

  // linea: une varios puntos [x, y], medidos desde el centro de la cabeza.
  const linea = (...puntos) => {
    c.beginPath();
    puntos.forEach(([x, y], k) => (k ? c.lineTo(x0 + x, y0 + y) : c.moveTo(x0 + x, y0 + y)));
    c.stroke();
  };
  // ovalo: elipse, o parte de ella, con centro (x, y).
  const ovalo = (x, y, a, b, relleno = false, desde = 0, hasta = Math.PI * 2) => {
    c.beginPath();
    c.ellipse(x0 + x, y0 + y, a, b, 0, desde, hasta);
    relleno ? c.fill() : c.stroke();
  };

  ovalo(0, 0, rx, ry);

  // lado = -1 dibuja la mitad izquierda; 1, la derecha.
  for (const lado of [-1, 1]) {
    if (tipo === "gato") {
      // Orejas de punta.
      linea([lado * rx * 0.92, -ry * 0.42], [lado * rx * 0.86, -ry - 34 * orejas], [lado * rx * 0.3, -ry * 0.96]);
      if (bigotes) {
        linea([lado * rx * 0.55, 16], [lado * (rx + 26), 8]);
        linea([lado * rx * 0.55, 26], [lado * (rx + 26), 32]);
      }
    } else if (tipo === "perro") {
      // Orejas caídas.
      c.beginPath();
      c.moveTo(x0 + lado * rx * 0.6, y0 - ry * 0.82);
      c.bezierCurveTo(x0 + lado * (rx + 40), y0 - ry * 1.1, x0 + lado * (rx + 38), y0 + 44 * orejas, x0 + lado * (rx + 8), y0 + 34 * orejas);
      c.quadraticCurveTo(x0 + lado * (rx - 6), y0 + 4, x0 + lado * rx * 0.86, y0 - ry * 0.5);
      c.stroke();
    } else {
      // Orejas pequeñas y cejas.
      ovalo(lado * rx, 0, 10 * orejas, 15 * orejas, false, lado > 0 ? -Math.PI / 2 : Math.PI / 2, lado > 0 ? Math.PI / 2 : Math.PI * 1.5);
      linea([lado * rx * 0.62, -30], [lado * rx * 0.24, -32]);
    }

    // Ojos: un punto o, si duerme, una curva cerrada.
    const xo = lado * rx * 0.42 * ojos, yo = -12;
    if (dormido) ovalo(xo, yo - 4, 11, 8, false, 0.15, Math.PI - 0.15);
    else ovalo(xo, yo, 6.5, 7.5, true);
    if (gafas) ovalo(xo, yo, 20, 18);
  }
  if (gafas) linea([-rx * 0.42 * ojos + 20, -12], [rx * 0.42 * ojos - 20, -12]);

  // Nariz.
  if (tipo === "gato") { ovalo(0, 14, 7, 5, true); linea([0, 16], [0, 26]); }
  if (tipo === "perro") { ovalo(0, 14, 15, 10, true); linea([0, 18], [0, 30]); }
  if (tipo === "cara") {
    linea([0, -6], [-6, 16], [4, 17]);
    // Flequillo.
    c.beginPath();
    c.moveTo(x0 - rx * 0.96, y0 - ry * 0.35);
    c.quadraticCurveTo(x0 - rx * 0.3, y0 - ry * 0.55, x0 + rx * 0.1, y0 - ry * 0.95);
    c.quadraticCurveTo(x0 + rx * 0.5, y0 - ry * 0.6, x0 + rx * 0.96, y0 - ry * 0.35);
    c.stroke();
  }

  // Boca: una curva hacia arriba o hacia abajo.
  const yb = tipo === "cara" ? 40 : 34, xb = tipo === "perro" ? 30 : 22;
  c.beginPath();
  c.moveTo(x0 - xb, y0 + yb - boca * 8);
  c.quadraticCurveTo(x0, y0 + yb + boca * 20, x0 + xb, y0 + yb - boca * 8);
  c.stroke();

  if (sombrero) {
    c.fillRect(x0 - 62, y0 - ry - 16, 124, 13);
    c.fillRect(x0 - 36, y0 - ry - 62, 72, 50);
  }
}
